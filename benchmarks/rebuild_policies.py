"""Rebuild policies of the packed trainer compared in one process, interleaved.

Each policy (tbt.lean.rebuild_sites: which activations are rebuilt from codes in backward instead of kept) is read
on every forward, so one trainer can switch between them from step to step. The policies run round-robin, a few
steps each, for several rounds; a policy's time is the median of its steps over all rounds, so slow drifts of the
GPU's clock or of other load on the desktop reach every policy alike. A policy's memory is its peak allocated
memory over its steps (reserved memory depends on what ran before in the process, so it is not compared here;
autotune.py measures that in fresh processes).

    python benchmarks/rebuild_policies.py --batch 16 --policies none,ffn,resid,attention,full --json out.json

A policy is written as sites joined by '+' (none, full, ffn, ffn+resid, attention+ffn ...), with an optional
'@blocks' suffix: 'full@0-9' rebuilds every site in blocks 0-9 and keeps everything in the others. A variant can
also set any switch tbt.lean.configure takes that is read on every forward, as key=value pairs joined by ';'
('rebuild=none;attn=cudnn'); the first variant's settings are the base the others start from.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from profile_step import batch, build          # noqa: E402  (the 490M trainer as train_real --fast builds it)
from tbt import lean                            # noqa: E402


def parse_policy(p):
    """A variant -> lean.configure keyword arguments."""
    if "=" in p:
        kw = {}
        for part in p.split(";"):
            k, _, v = part.strip().partition("=")
            low = v.strip().lower()
            kw[k] = (True if low in ("1", "true", "on", "yes") else False if low in ("0", "false", "off", "no")
                     else v) if k != "rebuild" else v
        if "rebuild" in kw:
            sites, _, blocks = kw["rebuild"].partition("@")
            kw["rebuild"], kw["rebuild_blocks"] = sites.replace("+", ","), (blocks or None)
        return kw
    sites, _, blocks = p.partition("@")
    return dict(rebuild=sites.replace("+", ","), rebuild_blocks=blocks or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=1280)
    ap.add_argument("--n_layers", type=int, default=20)
    ap.add_argument("--n_heads", type=int, default=20)
    ap.add_argument("--ffn_dim", type=int, default=3840)
    ap.add_argument("--vocab", type=int, default=49152)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--act_bits", type=int, default=4)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--loop_iters", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--policies", default="none,ffn,resid,attention,full")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3, help="timed steps per policy per round")
    ap.add_argument("--warmup", type=int, default=3, help="steps per policy before timing (compilation)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    # what profile_step.build reads
    a.accum, a.accum_bits, a.clip_passes, a.clip_patience, a.two_pass_clip = 1, 32, "auto", 100, False
    a.recompute, a.fast, a.rebuild, a.rebuild_blocks = False, True, None, None
    torch.backends.cuda.matmul.allow_tf32 = True
    tr, cfg = build(a, "cuda")
    gen = torch.Generator().manual_seed(0)
    pols = [p.strip() for p in a.policies.split(",") if p.strip()]
    base_cfg = dict(rebuild="full", rebuild_blocks=None, **{k: lean.configure()[k] for k in ("attn", "grad_mm", "fused_prep", "fused_ffn_bwd")})

    def use(p):
        lean.configure(**{**base_cfg, **parse_policy(p)})

    def step():
        x, y = batch(a, gen, "cuda")
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        tr.step(x, y, 1e-4, 0.1)
        e1.record()
        return e0, e1

    # warm-up: the exact-clip steps of the auto schedule first, then ordinary one-pass steps (what is timed)
    for p in pols:
        use(p)
        for _ in range(a.warmup):
            step()
    tr.clip.state = "one"
    for p in pols:
        use(p)
        step()
    torch.cuda.synchronize()

    times = {p: [] for p in pols}
    peak = {p: 0 for p in pols}
    for r in range(a.rounds):
        order = pols if r % 2 == 0 else pols[::-1]       # alternate the order: no policy always follows the same one
        for p in order:
            use(p)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ev = [step() for _ in range(a.steps)]
            torch.cuda.synchronize()
            times[p] += [e0.elapsed_time(e1) for e0, e1 in ev]
            peak[p] = max(peak[p], torch.cuda.max_memory_allocated())
    lean.configure(**base_cfg)

    tokens = a.batch * a.seq_len
    base = "none" if "none" in pols else pols[0]
    rows = []
    for p in pols:
        ms = statistics.median(times[p])
        rows.append(dict(policy=p, ms=ms, ms_p10=sorted(times[p])[len(times[p]) // 10],
                         ms_p90=sorted(times[p])[min(len(times[p]) - 1, (9 * len(times[p])) // 10)],
                         tok_per_s=tokens / ms * 1e3, peak_allocated=peak[p], n=len(times[p])))
    b = next(r for r in rows if r["policy"] == base)
    print(f"batch {a.batch}, {a.rounds} rounds x {a.steps} steps per policy, interleaved; base '{base}'")
    print(f"{'policy':26s} {'tok/s':>8s} {'ms p50':>8s} {'p10':>7s} {'p90':>7s} {'alloc GiB':>9s} "
          f"{'+ms':>7s} {'-GiB':>6s} {'ms/GiB':>7s} {'% of base':>9s}")
    for r in rows:
        dms, dg = r["ms"] - b["ms"], (b["peak_allocated"] - r["peak_allocated"]) / 2 ** 30
        r.update(d_ms=dms, saved_gib=dg, ms_per_gib=(dms / dg if dg > 0.05 else None),
                 rel_throughput=r["tok_per_s"] / b["tok_per_s"])
        print(f"{r['policy']:26s} {r['tok_per_s']:8,.0f} {r['ms']:8.1f} {r['ms_p10']:7.1f} {r['ms_p90']:7.1f} "
              f"{r['peak_allocated'] / 2 ** 30:9.2f} {dms:+7.1f} {dg:6.2f} "
              f"{(f'{dms / dg:7.1f}' if dg > 0.05 else '      -')} {100 * r['rel_throughput']:8.1f}%")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"args": vars(a), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
