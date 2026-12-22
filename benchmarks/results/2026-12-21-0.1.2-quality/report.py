"""python report.py <out_dir>: validation loss of every finished run at steps 500..2000, paired against the
0.1.2 baseline of the same seed (mean difference and its standard error), plus speed and memory.

The accumulation runs (acc*) logged their evaluations on 40 x 16 validation sequences, a quarter of the 40 x 64 the
other runs use (train_real.py drew validation batches of --batch then); their final loss here is the re-scored one on
the 40 x 64 set (val_rescored.json, val_rescore.py), and their earlier evaluations are left out."""
import json, math, os, sys

out = sys.argv[1]
SEEDS = [1337, 1338, 1339]
NAMES = ["base", "acc32", "acc16", "acc8", "acc4", "loop", "plain12", "gqa2", "win64", "exact"]
RESCORED = json.load(open(os.path.join(out, "val_rescored.json"))) if os.path.exists(os.path.join(out, "val_rescored.json")) else {}
V011 = {1337: 1.934, 1338: 1.939, 1339: 1.914}            # 0.1.1 packed, docs/results.md
F32 = {1337: 1.933, 1338: 1.912, 1339: 1.906}             # train.py fp32 state, same recipe


def runlog(name, seed):
    p = os.path.join(out, f"{name}_s{seed}", "log.jsonl")
    if not os.path.exists(p):
        return None
    L = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    ev = {r["step"]: r["val_loss"] for r in L if "val_loss" in r}
    if 2000 not in ev:
        return None
    if name.startswith("acc"):                              # logged on the quarter set: only the re-scored final
        ev = {2000: RESCORED[f"{name}_s{seed}"]["val_loss_64x40"]}
    tr = [r for r in L if "tok_per_s" in r and r["step"] > 100]
    tok = sorted(r["tok_per_s"] for r in tr)[len(tr) // 2] if tr else None
    pk = max((r["step_peak_mem"] for r in tr if "step_peak_mem" in r), default=None)
    return ev, tok, pk


def stats(d):
    n = len(d)
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
    return m, se, n


R = {(n, s): runlog(n, s) for n in NAMES for s in SEEDS}
print("final validation loss (nats) at step 2000 per seed; difference against base, paired by seed")
for n in NAMES:
    finals = {s: R[n, s][0][2000] for s in SEEDS if R[n, s]}
    diffs = [R[n, s][0][2000] - R["base", s][0][2000] for s in SEEDS if R[n, s] and R["base", s]]
    toks = [R[n, s][1] for s in SEEDS if R[n, s] and R[n, s][1]]
    pks = [R[n, s][2] for s in SEEDS if R[n, s] and R[n, s][2]]
    line = f"{n:8s} " + " ".join(f"{finals.get(s, float('nan')):.4f}" for s in SEEDS)
    if finals:
        line += f"  mean {sum(finals.values()) / len(finals):.4f}"
    if n != "base" and diffs:
        m, se, k = stats(diffs)
        line += f"  vs base {m:+.4f} (se {se:.4f}, n {k})  per seed " + " ".join(f"{x:+.4f}" for x in diffs)
    if toks:
        line += f"  tok/s {sum(toks) / len(toks) / 1e3:.0f}k"
    if pks:
        line += f"  step peak {max(pks) / 2**20:.0f} MiB"
    print(line)
    for st in (500, 1000, 1500):
        dd = [R[n, s][0][st] - R["base", s][0][st] for s in SEEDS if R[n, s] and R["base", s] and n != "base"
              and st in R[n, s][0]]
        if dd:
            m, se, k = stats(dd)
            print(f"           step {st}: {m:+.4f} (se {se:.4f})")
b = [R["base", s][0][2000] for s in SEEDS if R["base", s]]
if b:
    d11 = [R["base", s][0][2000] - V011[s] for s in SEEDS if R["base", s]]
    df = [R["base", s][0][2000] - F32[s] for s in SEEDS if R["base", s]]
    print("base against 0.1.1 packed: %+.4f (se %.4f, n %d)" % stats(d11))
    print("base against fp32 state (train.py, 0.1.1 runs): %+.4f (se %.4f, n %d)" % stats(df))
