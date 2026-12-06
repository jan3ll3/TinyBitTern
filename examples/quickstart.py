"""Quick start: train a tiny ternary-weight, 4-bit-activation language model with packed low-bit training state.

    python examples/quickstart.py                       # CPU, about three minutes, no download
    python examples/quickstart.py --device cuda --fast  # CUDA: compiled lean layers + fused Triton optimizer step

The data is a synthetic task generated on the fly: reverse a random string of letters ("hello>olleh").
The model is trained with tbt.real.RealTrainer, the memory-lean path:
  * weights are ternary {-1, 0, +1} in the forward pass, with one absmean scale per matrix;
  * activations entering every linear layer are quantized to 4 bits per token;
  * between steps each weight is held as an 8-bit integer code on a per-matrix grid (the "shadow" or latent
    weight), Adam's first and second moments as 4-bit codes with one bf16 scale per 128 values;
  * the backward pass keeps 4-bit packed activation codes instead of float activations and applies each
    layer's update as soon as its gradient is ready.
The arithmetic itself is floating point (bf16 matmuls under autocast, fp32 quantizer); only storage is low-bit.

On a desktop CPU (12-core, 2026-12-05) the default 1,500 steps reach a validation loss of about 1.67 and reverse
"tiny", "bittern" and "ternary" correctly; 300 steps are not enough.

At the end the model is exported to the 2-bit inference format and reloaded, and a few answers are decoded.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from tbt import Config, TernaryLM
from tbt.real import RealTrainer, load_exported

LETTERS = "abcdefghijklmnopqrstuvwxyz"
SEP, END = 26, 27           # token ids for '>' and the newline that ends an example
VOCAB = 64                  # padded to a multiple of 64 as the trainers do


def encode(s):
    return [LETTERS.index(c) for c in s]


def example(gen, lo=4, hi=12):
    n = int(torch.randint(lo, hi + 1, (1,), generator=gen))
    word = "".join(LETTERS[int(i)] for i in torch.randint(0, 26, (n,), generator=gen))
    return encode(word) + [SEP] + encode(word[::-1]) + [END]


def batch(gen, b, t):
    rows = []
    for _ in range(b):
        toks = []
        while len(toks) < t + 1:
            toks += example(gen)
        rows.append(toks[: t + 1])
    x = torch.tensor(rows)
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def answer(model, word, device):
    toks = [END] + encode(word) + [SEP]
    for _ in range(len(word) + 1):
        x = torch.tensor([toks], device=device)
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        nxt = int(logits[0, -1].argmax())
        if nxt == END:
            break
        toks.append(nxt)
    gen = toks[len(word) + 2:]
    return "".join(LETTERS[i] if i < 26 else "?" for i in gen)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fast", action="store_true", help="CUDA only: compiled lean layers and the fused optimizer kernel")
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--out", default="runs/quickstart")
    a = ap.parse_args()
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    seq, bsz = 64, 32

    cfg = Config(vocab_size=VOCAB, seq_len=seq, d_model=128, n_layers=4, n_heads=4, ffn_dim=384,
                 quant="ternary", act_bits=4)
    tr = RealTrainer(TernaryLM(cfg), device=a.device, seed=0)
    if a.fast:
        import tbt.lean as lean
        lean.configure(fast=True)
        for e in tr.layers:
            e.state.fast = True
        tr.emb.fast = True
    stored = tr.stored_bytes()
    counts = tr.counts()
    n = sum(counts.values())
    print(f"model: {n / 1e6:.2f}M parameters; training state held between steps: {stored['total'] / 2**20:.2f} MiB "
          f"({stored['total'] / n:.2f} bytes per parameter)")

    warm = max(1, a.steps // 10)
    val = [batch(torch.Generator().manual_seed(1000 + i), bsz, seq) for i in range(4)]
    val = [(x.to(a.device), y.to(a.device)) for x, y in val]
    t0 = time.time()
    for step in range(a.steps):
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        x, y = batch(gen, bsz, seq)
        out = tr.step(x.to(a.device), y.to(a.device), lr=lr, wd=0.1)
        if step % max(1, a.steps // 6) == 0 or step == a.steps - 1:
            print(f"step {step:4d}  loss {out['loss']:.3f}  val {tr.evaluate(val):.3f}  {time.time() - t0:.0f}s")

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "packed.pt"
    tr.export(str(path), meta={"example": "quickstart"})
    print(f"exported {path} ({path.stat().st_size / 1024:.0f} KiB: 2-bit ternary weights, fp16 embedding)")
    model = load_exported(str(path), device=a.device)
    for word in ("tiny", "bittern", "ternary"):
        print(f"  {word} > {answer(model, word, a.device)}")


if __name__ == "__main__":
    main()
