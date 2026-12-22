"""python run_quality.py <repo> <out_dir> (DATA=<path to data_ts8k>, default data_ts8k): the 0.1.1 6.8M quality recipe (TinyStories 8k, 2,000 steps of 64 x 256
tokens) for 0.1.2's options, three seeds, each run in segments under 110 s (--stop_after, then --resume). Skips runs
that already reached step 2,000. Appends one line per segment to <out_dir>/progress.txt."""
import json, os, subprocess, sys, time

repo, out = sys.argv[1], sys.argv[2]
PY = sys.executable
BASE = ["--data", os.environ.get("DATA", "data_ts8k"), "--out_dir", out, "--d_model", "256", "--n_layers", "8",
        "--n_heads", "4", "--ffn_dim", "768", "--seq_len", "256", "--batch", "64", "--steps", "2000", "--warmup", "200",
        "--lr", "3e-3", "--act_bits", "4", "--eval_every", "500", "--eval_iters", "40", "--log_every", "100",
        "--device", "cuda", "--fast"]
CONFIGS = {
    "base": [],
    "acc32": ["--batch", "16", "--accum", "4", "--accum_bits", "32"],
    "acc16": ["--batch", "16", "--accum", "4", "--accum_bits", "16"],
    "acc8": ["--batch", "16", "--accum", "4", "--accum_bits", "8"],
    "acc4": ["--batch", "16", "--accum", "4", "--accum_bits", "4"],
    "loop": ["--loop_start", "2", "--loop_end", "6", "--loop_iters", "2"],
    "plain12": ["--n_layers", "12"],
    "gqa2": ["--n_kv_heads", "2"],
    "win64": ["--window", "64", "--global_blocks", "0,7"],
    "exact": ["--clip_passes", "two"],
}
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1337,1338,1339").split(",")]
ONLY = os.environ.get("ONLY")


def log(msg):
    with open(os.path.join(out, "progress.txt"), "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def last_step(run):
    p = os.path.join(out, run, "log.jsonl")
    if not os.path.exists(p):
        return 0
    steps = [json.loads(l).get("step", 0) for l in open(p, encoding="utf-8") if l.strip()]
    return max(steps, default=0)


def done(run):
    p = os.path.join(out, run, "log.jsonl")
    return os.path.exists(p) and any(json.loads(l).get("step") == 2000 and "val_loss" in json.loads(l)
                                     for l in open(p, encoding="utf-8") if l.strip())


for seed in SEEDS:
    for name, extra in CONFIGS.items():
        if ONLY and name not in ONLY.split(","):
            continue
        run = f"{name}_s{seed}"
        if done(run):
            log(f"{run} already done")
            continue
        ckpt = os.path.join(out, run, "last.pt")
        at = 0
        if os.path.exists(ckpt):                                 # resume from the checkpoint's step, not the log's
            import torch
            at = int(torch.load(ckpt, map_location="cpu", weights_only=False)["step"])
        rate = None                                              # steps per second of training, measured
        while at < 2000:
            seg = 500 if rate is None else max(200, min(2000 - at, int(rate * float(os.environ.get('TARGET_S', '55'))) // 100 * 100))
            stop = min(2000, at + seg)
            cmd = [PY, "-u", "-W", "ignore", os.path.join(repo, "train_real.py"), *BASE, *extra, "--run", run,
                   "--seed", str(seed), "--stop_after", str(stop)]
            cmd += ["--resume", ckpt] if at > 0 else ["--overwrite"]
            t0 = time.time()
            try:
                p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=110, env={**os.environ, "PYTHONPATH": repo, "PYTHONIOENCODING": "utf-8"})
                rc, tail = p.returncode, (p.stdout + p.stderr)[-600:]
            except subprocess.TimeoutExpired:
                rc, tail = "timeout", ""
            wall = time.time() - t0
            new = last_step(run)
            log(f"{run} {at}->{stop} rc={rc} {wall:.0f}s reached {new}")
            if rc == "timeout":                                   # the last checkpoint stands; resume from it
                at = int(__import__("torch").load(ckpt, map_location="cpu", weights_only=False)["step"]) if os.path.exists(ckpt) else 0
            if rc != 0 or new < stop:
                log(f"{run} FAILED: {tail.strip()[-400:]}")
                break
            train_s = max(wall - 35.0, 10.0)                     # setup, compile and evaluations take about 35 s
            rate = (stop - at) / train_s
            at = new
        if done(run):
            vals = [(json.loads(l)["step"], round(json.loads(l)["val_loss"], 4)) for l in open(os.path.join(out, run, "log.jsonl"))
                    if "val_loss" in json.loads(l)]
            log(f"{run} DONE {vals}")
log("ALL FINISHED")
