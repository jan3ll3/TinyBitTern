"""PYTHONPATH=. python benchmarks/results/2026-12-21-0.1.2-quality/val_rescore.py (from the repository root) <run_dir>...: the final checkpoint (last.pt, step 2000) of each run evaluated
on train_real.py's validation set for --batch 64 (40 x 64 sequences) and for --batch 16 (40 x 16: the first quarter
of the same draws), both with batches of 16 so that only the sequences differ."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.getcwd())
from train_real import load_checkpoint, val_batches
from train import Batches
from tbt.real import RealTrainer
import tbt.lean as L
DATA = os.environ.get("DATA", "data_ts8k")
L.configure(fast=True)
for run in sys.argv[1:]:
    ck = load_checkpoint(os.path.join(run, "last.pt"))
    step = ck["step"]
    tr = RealTrainer.load(ck, device="cuda"); tr.set_fast(True)
    v16 = Batches(os.path.join(DATA, "val.bin"), 256, 16, "cuda")
    v64 = Batches(os.path.join(DATA, "val.bin"), 256, 64, "cuda")
    a = tr.evaluate(val_batches(v64, 40))          # what a --batch 64 run logs
    b = tr.evaluate(val_batches(v16, 40))          # what a --batch 16 run logs
    c = tr.evaluate(val_batches(v16, 160))         # the 2,560 sequences of the 64-set, in batches of 16
    print(f"{os.path.basename(run)} step {step}: 64-set {a:.6f}  16-set {b:.6f}  64-set in 16s {c:.6f}  16-set minus 64-set {b - a:+.6f}")
