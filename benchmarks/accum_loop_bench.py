"""0.1.2 measurements: looped blocks and gradient accumulation on the packed path (CUDA).

Runs train_real.py once per configuration (one fresh process each) and collects its log into JSON:

  quality-loop   plain 8 blocks / 8 blocks with blocks 2-5 looped 2x (12 block passes) / plain 12 blocks (the looped
                 model's compute) / 8 blocks with blocks 2-5 looped 3x (16 passes); 53M-class blocks (d512, FFN
                 1536), TinyStories, 16,384 tokens per update, lagged clip. Then the looped models' validation loss
                 with the core run 1 to 6 times at inference.
  quality-accum  the plain 8-block model with 4 micro-batches of 8 sequences per update (16,384 tokens, as above),
                 gradient sums in 32, 16, 8 and 4 bits. With accumulation the clip is always exact (the sums are
                 held), so the group starts with plain8_exact_clip: the plain model without accumulation and with
                 the exact two-pass clip, the baseline that differs from the accumulating runs in accumulation only
                 (quality-loop's plain8 uses the lagged clip).
  memory         490M (d1280 x 20) and 1.09B (d1664 x 28): tokens per second and peak allocated memory without
                 accumulation and with it, at each precision, with and without block recomputation.

Peak memory: train_real.py logs the allocator's peak of each phase on its own, step_peak_mem for the training
steps since the previous log line and eval_peak_mem for each evaluation (peak_mem is the running maximum, which
the first step's compilation and first-call verification set). peak_alloc_gib is the largest training-step peak
after the first training window (the steady state), peak_alloc_cold_gib the largest up to and including it, and
peak_alloc_eval_gib the largest evaluation peak, kept apart: an evaluation builds int8 codes of every layer at once
(1 byte per ternary weight) and an fp32 copy of each matrix, which no training step holds.

Each run starts its run directory afresh (train_real.py --overwrite: the earlier run's log and checkpoints are
removed when the run starts), so a log or checkpoint left unchanged by the run is not its own and is not read; the
looped models are evaluated only from a checkpoint their own run wrote and finished, and the group's JSON is
rewritten after every run, so a failure late in a group keeps the earlier results. Like the other scripts it refuses a busy GPU (exit code 3)
unless --force is given and holds <repository root>/.gpu.lock while it runs. Results go to benchmarks/out/0.1.2/
(ignored by Git) unless --out names another folder.

  python benchmarks/accum_loop_bench.py --data data_ts --group quality-loop
"""
import argparse
import json
import os
import subprocess
import sys
import time

UNFUSED = os.environ.get("TBT_ACCUM_KERNELS", "1") == "0"     # the PyTorch path of the sums, for "before" numbers
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "benchmarks", "out", "0.1.2")           # --out: e.g. benchmarks/results/<date>-0.1.2 to curate
RUNS = os.path.join(ROOT, "runs", "bench-0.1.2")               # checkpoints and per-run logs (not tracked)
TRAIN_REAL = os.path.join(ROOT, "train_real.py")

BASE53 = ["--d_model", "512", "--n_heads", "8", "--ffn_dim", "1536", "--seq_len", "512", "--act_bits", "4",
          "--lr", "3e-3", "--fast"]
LOOP = {
    "plain8": ["--n_layers", "8"],
    "loop8_core4x2": ["--n_layers", "8", "--loop_start", "2", "--loop_end", "6", "--loop_iters", "2"],
    "plain12": ["--n_layers", "12"],
    "loop8_core4x3": ["--n_layers", "8", "--loop_start", "2", "--loop_end", "6", "--loop_iters", "3"],
}
ACCUM = {"plain8_exact_clip": ["--n_layers", "8", "--clip_passes", "two"],
         **{f"accum4_{b}bit": ["--n_layers", "8", "--batch", "8", "--accum", "4", "--accum_bits", str(b)]
            for b in (32, 16, 8, 4)}}
M490 = ["--d_model", "1280", "--n_layers", "20", "--n_heads", "20", "--ffn_dim", "3840", "--seq_len", "512",
        "--act_bits", "4", "--fast", "--clip_passes", "lagged", "--clip_exact_steps", "3"]
M1B = ["--d_model", "1664", "--n_layers", "28", "--n_heads", "26", "--ffn_dim", "4992", "--seq_len", "512",
       "--act_bits", "4", "--fast", "--clip_passes", "lagged", "--clip_exact_steps", "3"]
MEMORY = {
    "490M_b8": M490 + ["--batch", "8"],
    "490M_b2x4_32bit": M490 + ["--batch", "2", "--accum", "4", "--accum_bits", "32"],
    "490M_b2x4_16bit": M490 + ["--batch", "2", "--accum", "4", "--accum_bits", "16"],
    "490M_b2x4_8bit": M490 + ["--batch", "2", "--accum", "4", "--accum_bits", "8"],
    "490M_b2x4_4bit": M490 + ["--batch", "2", "--accum", "4", "--accum_bits", "4"],
    "490M_b2": M490 + ["--batch", "2"],
    "490M_b8x8_8bit": M490 + ["--batch", "8", "--accum", "8", "--accum_bits", "8"],
    "490M_b8x8_8bit_recompute": M490 + ["--batch", "8", "--accum", "8", "--accum_bits", "8", "--recompute"],
    "1.09B_b8_recompute": M1B + ["--batch", "8", "--recompute"],
    "1.09B_b8x8_8bit_recompute": M1B + ["--batch", "8", "--accum", "8", "--accum_bits", "8", "--recompute"],
    "1.09B_b8x8_4bit_recompute": M1B + ["--batch", "8", "--accum", "8", "--accum_bits", "4", "--recompute"],
}


def summarize(log):
    """Final and best validation loss, median tokens per second and peak memory of one run's log records.
    Training and evaluation peaks are kept apart (train_real.py's step_peak_mem and eval_peak_mem); a log without
    them (no GPU) gives None rather than the running maximum, which would be the cold start's."""
    evals = [r for r in log if "val_loss" in r]
    trains = [r for r in log if "tok_per_s" in r and r["step"] > 0]
    warm = trains[0]["step"] if trains else float("inf")      # the first training window holds the cold start
    steps = [r for r in log if "tok_per_s" in r and "step_peak_mem" in r]
    peak = lambda rs, k: max((r[k] for r in rs), default=None)      # noqa: E731
    steady = peak((r for r in steps if r["step"] > warm), "step_peak_mem")
    cold = peak((r for r in steps if r["step"] <= warm), "step_peak_mem")
    ev = peak((r for r in evals if "eval_peak_mem" in r), "eval_peak_mem")
    gib = lambda b: b / 2 ** 30 if b is not None else None      # noqa: E731
    return {
        "final_val": evals[-1]["val_loss"] if evals else None,
        "best_val": min(r["val_loss"] for r in evals) if evals else None,
        "tok_per_s_median": sorted(r["tok_per_s"] for r in trains)[len(trains) // 2] if trains else None,
        "peak_alloc_gib": gib(steady),
        "peak_alloc_cold_gib": gib(cold),
        "peak_alloc_eval_gib": gib(ev),
        "tokens": evals[-1]["tokens"] if evals else None,
    }


def _ident(path):
    """What tells a file this run wrote from the one it found: None if there is none."""
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    return st.st_ino, st.st_size, st.st_mtime_ns


def read_log(path):
    """The records of a log.jsonl; a line cut off by an interrupted run is skipped."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def train(name, args, data, steps, extra):
    run_dir = RUNS
    name = name + ("-unfused" if UNFUSED else "")
    log_path = os.path.join(run_dir, name, "log.jsonl")
    ckpt = os.path.join(run_dir, name, "last.pt")
    # --overwrite: train_real.py removes an earlier run's files and opens a new log once it is set up, so a log or
    # checkpoint that is unchanged afterwards is the earlier run's (this one failed before it wrote anything)
    log_before, ckpt_before = _ident(log_path), _ident(ckpt)
    cmd = [sys.executable, TRAIN_REAL, "--data", data, "--out_dir", run_dir, "--run", name, "--overwrite",
           "--device", "cuda", "--steps", str(steps), *extra, *args]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": ROOT})
    wall = time.time() - t0
    log_now = _ident(log_path)
    log = read_log(log_path) if log_now is not None and log_now != log_before else []
    ckpt_now = _ident(ckpt)
    fresh = ckpt_now is not None and ckpt_now != ckpt_before
    rec = {"name": name, "args": args, "steps": steps, "returncode": p.returncode, "wall_s": round(wall, 1),
           "stdout_tail": p.stdout[-3000:], "stderr_tail": p.stderr[-3000:] if p.returncode else "", "log": log,
           "checkpoint": ckpt if fresh else None}
    rec["summary"] = summarize(log)
    print(f"{name}: rc {p.returncode}, {wall:.0f} s, {rec['summary']}", flush=True)
    if p.returncode:
        print(p.stdout[-1500:], p.stderr[-1500:], flush=True)
    return rec


def iters_eval(ckpt, data, ks=(1, 2, 3, 4, 5, 6)):
    """Validation loss of a looped checkpoint with its core run k times (same 40 validation batches)."""
    import numpy as np
    import torch
    sys.path.insert(0, ROOT)
    from tbt.real import RealTrainer
    from train import Batches
    tr = RealTrainer.load(ckpt, device="cuda")
    val = Batches(os.path.join(data, "val.bin"), tr.cfg.seq_len, 32, "cuda")
    rng = np.random.default_rng(0)
    batches = [val.get(rng) for _ in range(40)]
    trained = tr.cfg.loop_iters
    out = {}
    try:
        for k in ks:
            tr.cfg.loop_iters = k
            out[k] = tr.evaluate(batches)
            print(f"{ckpt}: core x{k}{' (trained)' if k == trained else ''}: val {out[k]:.4f}", flush=True)
    finally:
        tr.cfg.loop_iters = trained          # the trainer's use counts were fixed from the trained value
    del tr
    torch.cuda.empty_cache()
    return {"trained_iters": trained, "val_by_iters": out}


def loop_eval(rec, data):
    """iters_eval of a run's own checkpoint; a run that failed, or wrote none, is recorded as skipped."""
    if rec["returncode"]:
        return {"skipped": f"training exited with code {rec['returncode']}"}
    if not rec.get("checkpoint"):
        return {"skipped": "this run wrote no checkpoint"}
    try:
        return iters_eval(rec["checkpoint"], data)
    except Exception as e:                   # keep the group's other results
        print(f"{rec['name']}: evaluation failed: {e!r}", flush=True)
        return {"error": repr(e)[:500]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_ts")
    ap.add_argument("--group", required=True, choices=["quality-loop", "quality-accum", "memory"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", default=OUT, help="folder for the group's JSON (default benchmarks/out/0.1.2)")
    ap.add_argument("--force", action="store_true", help="run although the GPU is not quiet (marked in the output)")
    ap.add_argument("--idle_mib", type=float, default=1024.0,
                    help="GPU memory in use by other processes that still counts as quiet; recorded in the output")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from memprof import busy_exit, gpu_lock, gpu_state, quiet
    before = gpu_state()
    if not quiet(before, max_mib=a.idle_mib) and not a.force:
        busy_exit(f"GPU is not quiet ({before}); not running. --force runs anyway and marks the output.")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.group}{'-unfused' if UNFUSED else ''}.json")
    res = {"group": a.group, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "accum_kernels": not UNFUSED,
           "gpu_before": before, "idle_mib": a.idle_mib, "quiet_before": quiet(before, max_mib=a.idle_mib),
           "runs": []}

    def dump():                              # after every run: a failure later in the group keeps these
        with open(path, "w") as f:
            json.dump(res, f, indent=1)

    with gpu_lock(f"accum_loop_bench {a.group}", "cuda"):
        if a.group in ("quality-loop", "quality-accum"):
            q = ["--batch", "32", "--warmup", "100", "--eval_every", "250", "--eval_iters", "20", "--log_every", "50"]
            configs = LOOP if a.group == "quality-loop" else ACCUM
            for name, args in configs.items():
                extra = q + (["--clip_passes", "lagged"] if a.group == "quality-loop" else [])
                res["runs"].append(train(name, BASE53 + args, a.data, a.steps, extra))
                dump()
            if a.group == "quality-loop":
                res["iters"] = {}
                for n, rec in zip(configs, res["runs"]):
                    if n.startswith("loop"):
                        res["iters"][n] = loop_eval(rec, a.data)       # the checkpoint of the run just trained
                        dump()
        else:
            m = ["--warmup", "5", "--eval_every", "100000", "--eval_iters", "2", "--log_every", "5", "--lr", "1e-3"]
            for name, args in MEMORY.items():
                res["runs"].append(train(name, args, a.data, 30, m))
                dump()
        dump()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
