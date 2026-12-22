"""0.1.2 review measurements (CUDA): ablations, batch scaling, looped-model experiments, sum noise under recurrence.

Groups (each runs train_real.py once per configuration, in a fresh process, and writes one JSON):

  ablation    490M (d1280 x 20, FFN 3840), batch 8 x 512, the same data order and seed in every run, one switch at
              a time from the default: the bf16 forward; the integer forward without and with the rebuild; the
              exact clip in one pass, in two passes, and lagged; accumulation (2 x 4 sequences) with 32-, 8- and
              4-bit sums, fused and PyTorch path; a looped model of the same physical size.
  batch       490M, batches 8 / 16 / 32 / 48 against batch 8 with 2 / 4 / 6 micro-batches (the same tokens per
              update), speed and memory only.
  loops       d1280 / FFN 3840, the same tokens for each: A 20 layers; B 12 layers, blocks 2-9 run twice;
              C 20 layers, blocks 5-14 run three times; D as C, five times; and C with 8- and 4-bit sums for its
              looped layers (each of their gradients is the sum of 3 uses). Then loop-infer on C.
  loop-infer  a looped checkpoint (default: the loops group's C) evaluated with its core run 1, 2, 3, 4, 6, 8
              times, with the recurrence statistics of each: the residual stream's norm after every executed core
              pass and the relative change between successive passes. There is no KV cache in this repository:
              every executed block computes its keys and values from its own input on every forward, so the
              looped passes cannot share or overwrite one another's.
  sum-noise   GradAccumulator alone: K gradients summed at 16, 8 and 4 bits against the fp64 sum, K = 1..8, the
              relative error of the sum and of its norm.

What each run records (from train_real.py's log and args.json): the effective execution config, median and 10/90th
percentile step times, tokens per second over training steps only (compile, evaluation and checkpoint time are
outside it: the first logging window, which holds the compile, is left out of the medians), peak allocated
(per window, steady state) and peak reserved memory, validation losses, tokens, and the training time to reach a
target validation loss (the group's worst final loss).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accum_loop_bench as B                                    # noqa: E402  train(), read_log(), the GPU lock

ROOT = B.ROOT
OUT = os.path.join(ROOT, "benchmarks", "out", "0.1.2-review")
B.RUNS = os.path.join(ROOT, "runs", "review-0.1.2")

M490 = ["--d_model", "1280", "--n_layers", "20", "--n_heads", "20", "--ffn_dim", "3840", "--seq_len", "512",
        "--act_bits", "4", "--fast", "--lr", "1e-3", "--seed", "0"]
D1280 = ["--d_model", "1280", "--n_heads", "20", "--ffn_dim", "3840", "--seq_len", "512", "--act_bits", "4",
         "--fast", "--lr", "1e-3", "--seed", "0"]

# (name, extra args, environment)
ABLATION = [
    ("bf16_forward", ["--batch", "8"], {"TBT_LEAN_INT_MM": "0"}),
    ("int_forward_no_rebuild", ["--batch", "8"], {"TBT_LEAN_REBUILD": "0"}),
    ("int_forward_rebuild", ["--batch", "8"], {}),
    # every step exact (the auto schedule never leaves it: patience past the run); --clip_passes two would ask for
    # literal two backward passes whatever the one-pass setting
    ("clip_one_pass_exact", ["--batch", "8", "--clip_patience", "1000000"], {}),
    ("clip_two_pass", ["--batch", "8", "--clip_patience", "1000000", "--two_pass_clip"], {}),
    ("clip_lagged", ["--batch", "8", "--clip_passes", "lagged", "--clip_exact_steps", "3"], {}),
    ("accum2x4_32bit", ["--batch", "4", "--accum", "2", "--accum_bits", "32"], {}),
    ("accum2x4_8bit", ["--batch", "4", "--accum", "2", "--accum_bits", "8"], {}),
    ("accum2x4_4bit", ["--batch", "4", "--accum", "2", "--accum_bits", "4"], {}),
    ("accum2x4_8bit_unfused", ["--batch", "4", "--accum", "2", "--accum_bits", "8"], {"TBT_ACCUM_KERNELS": "0"}),
    ("looped_20_core5-15x2", ["--batch", "8", "--loop_start", "5", "--loop_end", "15", "--loop_iters", "2"], {}),
]
BATCH = [(f"b{b}", ["--batch", str(b)], {}) for b in (8, 16, 32, 48)] + \
        [(f"b8x{k}", ["--batch", "8", "--accum", str(k), "--accum_bits", "8"], {}) for k in (2, 4, 6)]
LOOPS = [
    ("A_20", ["--n_layers", "20"], {}),
    ("B_12_core2-10x2", ["--n_layers", "12", "--loop_start", "2", "--loop_end", "10", "--loop_iters", "2"], {}),
    ("C_20_core5-15x3", ["--n_layers", "20", "--loop_start", "5", "--loop_end", "15", "--loop_iters", "3"], {}),
    ("D_20_core5-15x5", ["--n_layers", "20", "--loop_start", "5", "--loop_end", "15", "--loop_iters", "5"], {}),
    ("C_sums8", ["--n_layers", "20", "--loop_start", "5", "--loop_end", "15", "--loop_iters", "3",
                 "--accum_bits", "8"], {}),
    ("C_sums4", ["--n_layers", "20", "--loop_start", "5", "--loop_end", "15", "--loop_iters", "3",
                 "--accum_bits", "4"], {}),
]


@contextlib.contextmanager
def env(extra):
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q / 100 * len(xs)))] if xs else None


def summarize(rec, log_every, tok_per_update):
    log = rec["log"]
    trains = [r for r in log if "tok_per_s" in r and r["step"] > 0]
    steady = trains[1:] or trains                     # the first window holds the compile and first-call checks
    evals = [r for r in log if "val_loss" in r]
    # training time up to each logged step: each window's tokens over its rate (training steps only). The first
    # window's rate includes compilation and first-call checks, so it is costed at the steady-state median rate.
    steady_rate = pct([r["tok_per_s"] for r in steady], 50)
    # every training record (step 0's one-step window included, and the final partial window, which train_real.py
    # logs since 0.1.2) carries its window's steps and time; older logs: the step gap and the window's rate
    allt = [r for r in log if "tok_per_s" in r]
    t, clock, prev = 0.0, {}, -1
    compile_s = 0.0
    for n, r in enumerate(allt):
        steps_in = r.get("window_steps", r["step"] - prev)
        took = r.get("train_s", steps_in * tok_per_update / r["tok_per_s"])
        if n == 0 and steady_rate:                 # the compile window: counted at the steady rate, its excess apart
            compile_s = max(0.0, took - steps_in * tok_per_update / steady_rate)
            took = steps_in * tok_per_update / steady_rate
        t += took
        prev = r["step"]
        clock[r["step"]] = t
    cold = trains[0] if trains else None
    gib = lambda b: None if b is None else b / 2 ** 30   # noqa: E731
    args = {}
    run_args = os.path.join(B.RUNS, rec["name"], "args.json")
    if os.path.exists(run_args):
        with open(run_args) as f:
            args = json.load(f)
    return {
        "tok_per_s_median": pct([r["tok_per_s"] for r in steady], 50),
        "step_ms_p10": pct([r["step_ms_p10"] for r in steady if "step_ms_p10" in r], 50),
        "step_ms_p50": pct([r["step_ms_p50"] for r in steady if "step_ms_p50" in r], 50),
        "step_ms_p90": pct([r["step_ms_p90"] for r in steady if "step_ms_p90" in r], 50),
        "peak_alloc_gib": gib(max((r["step_peak_mem"] for r in steady if "step_peak_mem" in r), default=None)),
        "peak_reserved_gib": gib(max((r["peak_reserved"] for r in trains if "peak_reserved" in r), default=None)),
        "evals": [(r["step"], r["val_loss"], clock.get(r["step"])) for r in evals],
        "final_val": evals[-1]["val_loss"] if evals else None,
        "tokens": evals[-1].get("tokens") if evals else None,
        "train_s": t,
        "compile_and_first_call_s": compile_s,
        "first_window_tok_per_s": cold["tok_per_s"] if cold else None,   # with compilation, not compared
        "effective": args.get("effective"),
    }


def time_to(summary, target):
    for step, v, t in summary["evals"]:
        if t is not None and v <= target:
            return t
    return None


def run_group(configs, base, data, steps, extra, res, dump, log_every, tok_per_update):
    for name, args, e in configs:
        with env(e):
            rec = B.train(name, base + args, data, steps, extra)
        rec["env"] = e
        rec["summary"] = summarize(rec, log_every, tok_per_update)
        rec.pop("log")                                     # the run's own log.jsonl keeps it
        res["runs"].append(rec)
        dump()
    # comparisons use only runs that finished (exit code 0) and wrote their own log; a failed or stale run is kept
    # in the JSON with "compared": False and enters no target or table row's comparison
    for r in res["runs"]:
        r["compared"] = r["returncode"] == 0 and r["summary"]["tok_per_s_median"] is not None
    finals = [r["summary"]["final_val"] for r in res["runs"] if r["compared"] and r["summary"]["final_val"] is not None]
    if finals:
        target = max(finals)
        res["target_val"] = target
        for r in res["runs"]:
            r["summary"]["time_to_target_s"] = time_to(r["summary"], target) if r["compared"] else None
        dump()


def loop_infer(ckpt, data, ks=(1, 2, 3, 4, 6, 8), n_batches=20, batch=8):
    """Validation loss and recurrence statistics of a looped checkpoint with its core run k times."""
    import numpy as np
    import torch
    sys.path.insert(0, ROOT)
    from tbt.real import RealTrainer, load_exported
    from train import Batches
    tr = RealTrainer.load(ckpt, device="cuda")
    cfg = tr.cfg
    trained = cfg.loop_iters
    path = os.path.join(os.path.dirname(ckpt), "loop_infer_packed.pt")
    tr.export(path)
    del tr
    torch.cuda.empty_cache()
    m = load_exported(path, device="cuda")
    val = Batches(os.path.join(data, "val.bin"), cfg.seq_len, batch, "cuda")
    rng = np.random.default_rng(0)
    batches = [val.get(rng) for _ in range(n_batches)]
    s, e = cfg.loop_start, cfg.loop_end
    out = {"trained_iters": trained, "by_iters": {}}
    trace = []
    hook = m.blocks[e - 1].register_forward_hook(lambda mod, inp, o: trace.append(o.detach().float()))
    try:
        for k in ks:
            m.cfg.loop_iters = k
            losses, norms, deltas = [], [], []
            with torch.no_grad():
                for x, y in batches:
                    trace.clear()
                    _, loss = m(x, y)
                    losses.append(loss.item())
                    h = [t.norm(dim=-1).mean().item() for t in trace]
                    d = [((trace[i] - trace[i - 1]).norm(dim=-1) / trace[i - 1].norm(dim=-1).clamp_min(1e-6)).mean().item()
                         for i in range(1, len(trace))]
                    norms.append(h)
                    deltas.append(d)
            out["by_iters"][k] = {
                "val_loss": float(np.mean(losses)),
                "finite": bool(np.isfinite(losses).all()),
                "core_out_norm": np.mean(norms, axis=0).tolist(),        # after each executed pass of the core
                "rel_change": np.mean(deltas, axis=0).tolist() if k > 1 else [],
            }
            print(f"{ckpt}: core x{k}{' (trained)' if k == trained else ''}: val {out['by_iters'][k]['val_loss']:.4f} "
                  f"norms {[round(v, 1) for v in out['by_iters'][k]['core_out_norm']]} "
                  f"change {[round(v, 3) for v in out['by_iters'][k]['rel_change']]}", flush=True)
    finally:
        hook.remove()
        m.cfg.loop_iters = trained
    return out


def sum_noise(shape=(1280, 3840), ks=(1, 2, 3, 4, 6, 8), bits=(16, 8, 4), seed=0):
    """Relative error of K gradients summed in GradAccumulator at each precision, against the fp64 sum."""
    import torch
    sys.path.insert(0, ROOT)
    from tbt.accum import GradAccumulator
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for b in bits:
        for k in ks:
            grads = [torch.randn(shape, generator=g, device="cuda") * (1 + 0.5 * i) for i in range(k)]
            exact = torch.stack([x.double() for x in grads]).sum(0)
            acc = GradAccumulator(shape, bits=b, device="cuda", seed=seed + k)
            for x in grads:
                acc.add(x)
            v = acc.value().double()
            out[f"{b}bit_K{k}"] = {"rel_err": ((v - exact).norm() / exact.norm()).item(),
                                   "norm_rel_err": (v.norm().item() - exact.norm().item()) / exact.norm().item(),
                                   "bias": ((v - exact).mean() / exact.abs().mean()).item()}
            print(f"{b}-bit K={k}: {out[f'{b}bit_K{k}']}", flush=True)
            acc.free()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_ts")
    ap.add_argument("--group", required=True, choices=["ablation", "batch", "loops", "loop-infer", "sum-noise"])
    ap.add_argument("--steps", type=int, default=0, help="training steps per run (default: per group)")
    ap.add_argument("--ckpt", default="", help="loop-infer: the checkpoint (default: the loops group's C)")
    ap.add_argument("--only", default="", help="comma-separated run names to run from the group")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--idle_mib", type=float, default=1536.0)
    a = ap.parse_args()
    from memprof import busy_exit, gpu_lock, gpu_state, quiet
    before = gpu_state()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.group}.json")
    if not quiet(before, max_mib=a.idle_mib) and not a.force:
        reason = f"GPU is not quiet ({before}); not running. --force runs anyway and marks the output."
        with open(path + ".skipped", "w") as f:              # next to, not over, an earlier complete result
            json.dump({"group": a.group, "status": "skipped", "reason": reason,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        busy_exit(reason)
    res = {"group": a.group, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu_before": before,
           "forced": bool(a.force and not quiet(before, max_mib=a.idle_mib)), "status": "running", "runs": []}
    if a.only and os.path.exists(path):          # a subset: keep the group's other runs, replace these
        with open(path) as f:
            old = json.load(f)
        names = set(a.only.split(","))
        res["runs"] = [r for r in old.get("runs", []) if r["name"] not in names]
        res["earlier"] = {k: v for k, v in old.items() if k not in ("runs",)}

    def dump():
        with open(path, "w") as f:
            json.dump(res, f, indent=1)

    def pick(cfgs):
        names = {n for n in a.only.split(",") if n}
        return [c for c in cfgs if not names or c[0] in names]

    with gpu_lock(f"review_bench {a.group}", "cuda"):
        if a.group == "ablation":
            # speed and memory: they settle within the first windows; a 490M model's quality differences between
            # these switches are below one run's noise at any length this group can afford, so none is claimed here
            steps = a.steps or 120
            extra = ["--warmup", "20", "--eval_every", "100000", "--eval_iters", "10", "--log_every", "20"]
            res["steps"] = steps
            run_group(pick(ABLATION), M490, a.data, steps, extra, res, dump, 20, 8 * 512)
        elif a.group == "batch":
            steps = a.steps or 60
            extra = ["--warmup", "5", "--eval_every", "100000", "--eval_iters", "2", "--log_every", "10"]
            for name, args, e in pick(BATCH):
                tok = int(args[1]) * 512 * (int(args[args.index("--accum") + 1]) if "--accum" in args else 1)
                run_group([(name, args, e)], M490, a.data, steps, extra, res, dump, 10, tok)
        elif a.group == "loops":
            steps = a.steps or 600
            extra = ["--batch", "8", "--warmup", "60", "--eval_every", "200", "--eval_iters", "20",
                     "--log_every", "50", "--clip_passes", "lagged", "--clip_exact_steps", "3"]
            res["steps"] = steps
            run_group(pick(LOOPS), D1280, a.data, steps, extra, res, dump, 50, 8 * 512)
            # only a checkpoint this group's own C run wrote and finished (train() checks it changed); never a stale one
            c = next((r for r in res["runs"] if r["name"] == "C_20_core5-15x3"), None)
            if c and c["compared"] and c.get("checkpoint"):
                res["loop_infer_C"] = loop_infer(c["checkpoint"], a.data)
            else:
                res["loop_infer_C"] = {"skipped": "no checkpoint from this group's C run"}
            dump()
        elif a.group == "loop-infer":
            res["loop_infer"] = loop_infer(a.ckpt or os.path.join(B.RUNS, "C_20_core5-15x3", "last.pt"), a.data)
        else:
            res["sum_noise"] = sum_noise()
        res["status"] = "complete"                               # "running" in a file means it was interrupted
        dump()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
