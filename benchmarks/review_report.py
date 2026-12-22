"""Markdown tables from review_bench.py's JSON (benchmarks/out/0.1.2-review/<group>.json).

    python benchmarks/review_report.py [--dir benchmarks/out/0.1.2-review] [group ...]
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def f(v, fmt):
    return "-" if v is None else format(v, fmt)


def runs_table(res):
    lines = ["| run | rc | tok/s | step ms p10 / p50 / p90 | peak alloc GiB | peak reserved GiB | final val | "
             "train s | time to target s | integer fwd | rebuild | clip |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["runs"]:
        if not r.get("compared", r["returncode"] == 0):
            lines.append(f"| {r['name']} | {r['returncode']} | failed or stale: not compared |" + " |" * 9)
            continue
        s, e = r["summary"], r["summary"].get("effective") or {}
        lines.append(
            f"| {r['name']} | {r['returncode']} | {f(s['tok_per_s_median'], ',.0f')} | "
            f"{f(s['step_ms_p10'], '.0f')} / {f(s['step_ms_p50'], '.0f')} / {f(s['step_ms_p90'], '.0f')} | "
            f"{f(s['peak_alloc_gib'], '.2f')} | {f(s['peak_reserved_gib'], '.2f')} | {f(s['final_val'], '.4f')} | "
            f"{f(s['train_s'], '.0f')} | {f(s.get('time_to_target_s'), '.0f')} | {e.get('integer_forward', '-')} | "
            f"{e.get('rebuild_from_codes', '-')} | {e.get('clip', '-')} |")
    if "target_val" in res:
        lines.append(f"\nTarget validation loss (the group's worst final): {res['target_val']:.4f}.")
    return "\n".join(lines)


def loop_infer_table(li):
    lines = [f"Trained with the core run {li['trained_iters']} times.\n",
             "| core runs | val loss | core output norm per pass | relative change per pass |", "|---|---|---|---|"]
    for k, v in li["by_iters"].items():
        lines.append(f"| {k} | {v['val_loss']:.4f} | {', '.join(f'{x:.1f}' for x in v['core_out_norm'])} | "
                     f"{', '.join(f'{x:.3f}' for x in v['rel_change']) or '-'} |")
    return "\n".join(lines)


def sum_noise_table(sn):
    ks = sorted({int(k.split("_K")[1]) for k in sn})
    bits = sorted({int(k.split("bit")[0]) for k in sn}, reverse=True)
    lines = ["| bits | " + " | ".join(f"K={k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for b in bits:
        lines.append(f"| {b} | " + " | ".join(f"{sn[f'{b}bit_K{k}']['rel_err']:.3f} "
                                              f"(norm {sn[f'{b}bit_K{k}']['norm_rel_err']:+.4f})" for k in ks) + " |")
    return "Relative error of the sum (and of its norm) against the fp64 sum.\n\n" + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "out", "0.1.2-review"))
    ap.add_argument("groups", nargs="*", default=["ablation", "batch", "loops", "loop-infer", "sum-noise"])
    a = ap.parse_args()
    for g in a.groups:
        path = os.path.join(a.dir, f"{g}.json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            res = json.load(fh)
        print(f"## {g}\n")
        if res.get("runs"):
            print(runs_table(res) + "\n")
        for key in ("loop_infer", "loop_infer_C"):
            if key in res:
                print(loop_infer_table(res[key]) + "\n")
        if "sum_noise" in res:
            print(sum_noise_table(res["sum_noise"]) + "\n")


if __name__ == "__main__":
    main()
