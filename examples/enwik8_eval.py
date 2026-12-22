"""U1: bits per byte on the enwik8 test split (the last 5 MB), against gzip, bz2 and xz on the same bytes.

  python examples/enwik8_eval.py runs/useful/enwik8_proxy_t4 runs/useful/enwik8_proxy_fp

A model that predicts the next byte is a compressor: an arithmetic coder driven by it spends -log2 p(byte)
bits per byte, so the summed loss over the test bytes is the compressed size (plus 2 or 3 bytes per file).

Protocol. The model was trained on the first 90 MB and its checkpoint (best.pt) chosen on the next 5 MB.
It is scored on the last 5 MB using only earlier test bytes as context: windows of seq_len bytes overlap by
half, so every byte after the first half window is predicted from at least seq_len/2 earlier bytes. The
first byte has no context and is charged 8 bits. Scored in fp32 with gradients off, which for a ternary
model is the integer arithmetic of the packed model. This is NOT the protocol of the compression
benchmarks that compress all 100 MB from nothing and count the decompressor: here the model is a fixed
cost, reported separately (export.py's packed size).

Writes runs/useful/enwik8_eval.json.
"""
from __future__ import annotations

import argparse
import bz2
import json
import lzma
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from algo_eval import load  # noqa: E402
from gpulock import ROOT, gpu_lock  # noqa: E402


def windows(n, seq_len, context):
    """Window starts and, per window, the first position whose target is scored there.
    Target j (1..n-1) is predicted from ids[lo..j-1]; a window at lo covers targets lo+1..lo+seq_len."""
    assert n - 1 >= seq_len
    stride = seq_len - context
    starts, first = [0], [0]
    done = seq_len                              # targets 1..done are scored
    lo = stride
    while lo + seq_len <= n - 1:
        starts.append(lo)
        first.append(done - lo)                 # == context
        done = lo + seq_len
        lo += stride
    if done < n - 1:                            # right-aligned last window for the tail
        lo = n - 1 - seq_len
        starts.append(lo)
        first.append(done - lo)                 # >= context
        done = n - 1
    return np.array(starts), np.array(first)


@torch.no_grad()
def model_bits(model, ids, seq_len, context, batch=64, device="cuda"):
    """Bits to code ids[1:] (the caller adds the first symbol). Returns (bits, symbols scored, seconds)."""
    n = len(ids)
    starts, first = windows(n, seq_len, context)
    data = torch.from_numpy(ids.astype(np.int64)).to(device)
    ar = torch.arange(seq_len, device=device)
    total = torch.zeros((), dtype=torch.float64, device=device)
    scored, t0 = 0, time.time()
    for i in range(0, len(starts), batch):
        s = torch.from_numpy(starts[i:i + batch]).to(device)
        f = torch.from_numpy(first[i:i + batch]).to(device)
        idx = s[:, None] + ar[None]
        logits = model(data[idx])[0].float()
        nll = F.cross_entropy(logits.transpose(1, 2), data[idx + 1], reduction="none")
        mask = ar[None] >= f[:, None]
        total += (nll.double() * mask).sum()
        scored += int(mask.sum())
    assert scored == n - 1, (scored, n)
    return total.item() / math.log(2), scored, time.time() - t0


def baselines(raw: bytes):
    out = {}
    for name, fn in (("gzip (zlib level 9)", lambda b: zlib.compress(b, 9)),
                     ("bz2 level 9", lambda b: bz2.compress(b, 9)),
                     ("xz (lzma preset 9 extreme)", lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))):
        c = len(fn(raw))
        out[name] = {"bytes": c, "bits_per_byte": 8 * c / len(raw)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data_enwik8")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="runs/useful/enwik8_eval.json")
    args = ap.parse_args()
    ids = np.fromfile(ROOT / args.data / f"{args.split}.bin", dtype=np.uint16)
    raw = ids.astype(np.uint8).tobytes()
    res = {"split": args.split, "bytes": len(raw), "baselines": baselines(raw), "models": {}}
    print(f"{args.split} split: {len(raw):,} bytes")
    print(f"{'compressor':<34}{'bytes':>11}{'bits/byte':>11}{'ratio':>7}")
    for name, b in res["baselines"].items():
        print(f"{name:<34}{b['bytes']:>11,}{b['bits_per_byte']:>11.3f}{len(raw) / b['bytes']:>7.2f}")
    with gpu_lock("enwik8_eval"):
        for run in args.runs:
            model, cfg, ck = load(Path(run) / args.ckpt)
            bits, scored, secs = model_bits(model, ids, cfg.seq_len, cfg.seq_len // 2)
            bits += 8.0                                         # the first byte, no context
            nbytes = bits / 8
            name = Path(run).name
            res["models"][name] = {"quant": cfg.quant, "act_bits": cfg.act_bits, "d_model": cfg.d_model,
                                   "seq_len": cfg.seq_len, "step": ck["step"], "val_loss_nats": ck["val_loss"],
                                   "bits_per_byte": bits / len(raw), "bytes": nbytes,
                                   "bytes_per_s_gpu_fp32": scored / secs}
            print(f"{name + f' ({cfg.quant}, A{cfg.act_bits})':<34}{nbytes:>11,.0f}{bits / len(raw):>11.3f}"
                  f"{len(raw) / nbytes:>7.2f}   step {ck['step']}, {scored / secs / 1e3:.0f} kB/s scoring on GPU",
                  flush=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():                                            # keep models scored in earlier calls
        old = json.load(open(out))
        if old.get("split") == args.split:
            res["models"] = {**old.get("models", {}), **res["models"]}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
