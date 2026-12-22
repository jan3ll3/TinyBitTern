"""Whole-model weight gradients under the experimental integer backward (tbt/lean.py grad_mm) against the bf16
backward, on one batch: per layer and by depth, so that errors compounding through the dX chain (and through a
looped core's repeated applications) show.

    python benchmarks/grad_mm_check.py --ckpt runs/bench20/m490/last.pt --data data_ts --batch 8
    python benchmarks/grad_mm_check.py ... --loop 8,12,3          # blocks 8-11 applied 3 times

Each mode takes the gradients of the same batch with RealTrainer.gradients (every parameter's fp32 gradient, a
looped layer's summed over its uses; the trainer does not change). A second bf16 run is the control: the bf16
backward is not deterministic run to run (the attention backward adds with atomics), and its difference is the
noise floor the other modes are read against. Metrics per layer against bf16:
relative error ||g - g_bf16|| / ||g_bf16||, 1 - cosine, norm ratio - 1, and the step's global gradient norm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tbt import lean as L                       # noqa: E402
from tbt import real as R                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bench20/m490/last.pt")
    ap.add_argument("--data", default="data_ts")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--modes", default="bf16,int8_dx,int8_dw,int8")
    ap.add_argument("--loop", default="", help="start,end,iters: apply blocks [start, end) iters times")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    L.configure(fast=True)

    def fresh():
        t = R.RealTrainer.load(a.ckpt, device="cuda")
        if a.loop:
            c = t.model.cfg
            c.loop_start, c.loop_end, c.loop_iters = (int(v) for v in a.loop.split(","))
        return t
    tr = fresh()
    seq = tr.model.cfg.seq_len
    data = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
    ix = np.random.default_rng(0).integers(0, len(data) - seq - 1, a.batch)
    x = torch.from_numpy(np.stack([data[i:i + seq] for i in ix]).astype(np.int64)).cuda()
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + seq] for i in ix]).astype(np.int64)).cuda()

    weights = [e.name for e in tr.layers]

    def run(mode):
        """RealTrainer.gradients: every parameter's fp32 gradient (a looped layer's summed over its uses), with no
        change to the trainer."""
        L.configure(grad_mm=mode)
        loss, held = tr.gradients(x, y)
        torch.cuda.synchronize()
        gn = sum((g.float() ** 2).sum() for g in held.values()) ** 0.5
        return {n: held[n].float() for n in weights}, [n for n in held if n in set(weights)], \
            dict(loss=loss, gnorm=gn.item())

    ref, names, out0 = run("bf16")
    print(f"{a.ckpt}: step {tr.steps_done}, batch {a.batch} x {seq}, loop {a.loop or 'none'}; "
          f"bf16 loss {out0['loss']:.4f} gnorm {out0['gnorm']:.4f}")
    res = {"args": vars(a), "bf16": dict(loss=out0["loss"], gnorm=out0["gnorm"]), "modes": {}}
    for mode in [m.strip() for m in a.modes.split(",") if m.strip()]:
        got, _, out = run(mode)
        rows = []
        for n in names:
            r, g = ref[n], got[n]
            rel = ((g - r).norm() / r.norm()).item()
            cos = (g.flatten() @ r.flatten() / (g.norm() * r.norm())).item()
            rows.append(dict(layer=n, rel=rel, one_minus_cos=1 - cos, norm_bias=(g.norm() / r.norm() - 1).item()))
        rel = np.array([r["rel"] for r in rows])
        bias = np.array([r["norm_bias"] for r in rows])
        tot = (sum(((got[n] - ref[n]) ** 2).sum() for n in names) ** 0.5 / sum((ref[n] ** 2).sum() for n in names) ** 0.5).item()
        print(f"\n{mode}: loss {out['loss']:.4f} gnorm {out['gnorm']:.4f} ({out['gnorm'] / out0['gnorm'] - 1:+.2e}); "
              f"all weights rel {tot:.2e}; per layer rel median {np.median(rel):.2e} max {rel.max():.2e} "
              f"({rows[int(rel.argmax())]['layer']}); norm bias median {np.median(bias):+.1e} "
              f"range [{bias.min():+.1e}, {bias.max():+.1e}]")
        k = max(1, len(rows) // 5)                     # by depth: names are in backward order (last block first)
        for i in range(0, len(rows), k):
            seg = rows[i:i + k]
            print(f"   layers {seg[0]['layer']} .. {seg[-1]['layer']}: rel median "
                  f"{np.median([r['rel'] for r in seg]):.2e} max {max(r['rel'] for r in seg):.2e}")
        res["modes"][mode] = dict(loss=out["loss"], gnorm=out["gnorm"], all_rel=tot, layers=rows)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
