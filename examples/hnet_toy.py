"""Train a tiny byte-level H-Net (tbt/hnet_packed.py) on toy documents generated here, then save, reload and export it.

    python examples/hnet_toy.py                 # CPU, under two minutes, no download, no tokenizer

The data: short documents of three kinds made from a few templates (sentences, `key=value;` records, counting
sequences), 12 to 200 bytes each, packed into rows of 256 bytes as pretraining packs them. A row holds several
documents with attention isolated between them (`Packed(bytes, docs)`); the last row is padded, and its padding has
targets of -100, so it changes neither the loss nor the router's ratio loss. The model reads raw bytes: the router
learns where chunks start, the ternary core runs on the chunks, and the decoder predicts the next byte.

The trainer is HNetTrainer, the packed trainer's engine: ternary matrices with packed low-bit state, gradient
accumulation into 8-bit sums, a looped core section. At the end the script checks the round trip: the saved
checkpoint reloads with the same logits, the next update after the reload is the same, and the export (2-bit codes,
fp32 router and projections) gives the same logits. It prints the held-out loss in bits per byte before and after
training and a greedy continuation of a prompt.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tbt import lean  # noqa: E402
from tbt.hnet_packed import HNetArch, HNetTrainer, Packed, build_model, chunk_bound, load_export  # noqa: E402

ARCH = dict(name="toy", d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, ffn_dim=384, loop_start=1, loop_end=3,
            loop_iters=2, core_window=0, d_enc=64, enc_layers=1, dec_layers=1, enc_heads=2, enc_window=64)
WORDS = "the a small large red blue cat dog bird model reads writes counts bytes and then with over".split()


def make_docs(rng, n):
    """n toy documents (bytes) of three kinds."""
    docs = []
    for _ in range(n):
        kind = rng.integers(3)
        if kind == 0:
            s = " ".join(rng.choice(WORDS, size=int(rng.integers(3, 30)))) + "."
        elif kind == 1:
            s = "".join(f"{k}={int(rng.integers(100))};" for k in rng.choice(list("xyzuvw"), size=int(rng.integers(2, 14))))
        else:
            a = int(rng.integers(50))
            s = " ".join(str(a + i) for i in range(int(rng.integers(3, 40))))
        docs.append(s.encode()[:200])
    return docs


def pack(docs, context):
    """Rows of `context` bytes: (x, y, doc ids), as pretraining packs them. x is the previous byte (0 at a document
    start), y the byte itself; after the last document, padding is its own segment with targets -100."""
    flat, ids = [], []
    for i, d in enumerate(docs):
        flat.extend(d)
        ids.extend([i] * len(d))
    rows = math.ceil(len(flat) / context)
    y = np.full(rows * context, -100, np.int64)
    y[:len(flat)] = flat
    docid = np.full(rows * context, len(docs), np.int64)
    docid[:len(ids)] = ids
    y, docid = y.reshape(rows, context), docid.reshape(rows, context)
    start = np.ones_like(docid, dtype=bool)
    start[:, 1:] = docid[:, 1:] != docid[:, :-1]
    x = np.zeros_like(y)
    x[:, 1:] = np.where(y[:, :-1] >= 0, y[:, :-1], 0)
    x[start] = 0
    seg = (np.cumsum(start, 1) - 1).astype(np.int32)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(seg)


def bits_per_byte(tr, x, y, d):
    with torch.no_grad():
        logits = tr.logits(Packed(x, d))
    ok = y != -100
    return (torch.nn.functional.cross_entropy(logits[ok], y[ok]) / math.log(2)).item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train = pack(make_docs(rng, 3000), a.context)
    val = pack(make_docs(rng, 60), a.context)
    print(f"toy data: {train[0].shape[0]} training rows and {val[0].shape[0]} held-out rows of {a.context} bytes")

    lean.configure(fast=False)
    arch = HNetArch(**ARCH)
    tr = HNetTrainer(build_model(arch, seed=a.seed), arch, device=a.device, amp=a.device != "cpu", accum=2,
                     accum_bits=8, seed=a.seed)
    print(f"model: {arch.param_counts()['total'] / 1e6:.2f}M parameters; at most "
          f"{chunk_bound(a.context, 8, tr.boundary_cap)} chunks per row of 8 documents")
    dev = lambda t: t.to(a.device)  # noqa: E731
    vx, vy, vd = (dev(t) for t in val)
    print(f"held-out loss before training: {bits_per_byte(tr, vx, vy, vd):.3f} bits/byte")

    g = torch.Generator().manual_seed(a.seed)

    def micro():
        for _ in range(2):
            i = torch.randint(0, train[0].shape[0], (4,), generator=g)
            yield Packed(dev(train[0][i]), dev(train[2][i])), dev(train[1][i])

    for step in range(a.steps):
        lr = 3e-3 * min(1.0, (step + 1) / 20)
        out = tr.step(micro(), None, lr, 0.1)
        if step % 20 == 0 or step == a.steps - 1:
            kept, rejected, _, nbytes = tr.route_stats.tolist()
            print(f"step {step:4d}  loss {out['loss']:.3f} nats/byte  bytes per chunk {nbytes / max(kept, 1):.2f}  "
                  f"rejected by the budget {rejected:.0f}")
    print(f"held-out loss after training: {bits_per_byte(tr, vx, vy, vd):.3f} bits/byte")

    probe = Packed(vx[:1], vd[:1])
    with tempfile.TemporaryDirectory() as tmp:
        tr.save(Path(tmp) / "hnet.pt")
        back = HNetTrainer.load(Path(tmp) / "hnet.pt", device=a.device)
        same = torch.equal(back.logits(probe), tr.logits(probe))
        state = g.get_state()
        la = tr.step(micro(), None, 1e-3, 0.1)["loss"]
        g.set_state(state)
        lb = back.step(micro(), None, 1e-3, 0.1)["loss"]
        tr.export(Path(tmp) / "hnet.export.pt")
        ex = load_export(Path(tmp) / "hnet.export.pt", device=a.device, amp=a.device != "cpu")
        exported = torch.equal(ex.logits(probe), tr.logits(probe))
    print(f"round trip: reloaded logits equal {same}, next update equal {la == lb}, exported logits equal {exported}")

    prompt = b"the small "
    seq = list(prompt)
    for _ in range(40):
        xb = torch.tensor([[0] + seq], device=a.device)
        nxt = int(ex.logits(Packed(xb, torch.zeros_like(xb, dtype=torch.int32)))[0, -1].argmax())
        seq.append(nxt)
    print("greedy continuation:", repr(bytes(seq).decode("utf-8", "replace")))
    print(f"done in {time.time() - t0:.0f} s")
    if not (same and la == lb and exported):
        raise SystemExit("the round trip did not reproduce the trained model")


if __name__ == "__main__":
    main()
