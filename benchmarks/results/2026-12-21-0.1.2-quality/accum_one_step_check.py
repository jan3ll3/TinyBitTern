"""PYTHONPATH=. python <this file> eager|fast, from the repository root (DATA=<path to data_ts8k>). One step from the same weights and the same 64 sequences: batch 64 against 4 micro-batches of 16 (32-bit sums).
Prints the relative difference of every state's gradient, and the same against an fp32 eager reference."""
import copy, json, os, sys, numpy as np, torch
DATA = os.environ.get("DATA", "data_ts8k")
sys.path.insert(0, "tests")
from test_accum_loop import capture_steps
import tbt.lean as L
from tbt.model import Config, TernaryLM
from tbt.real import RealTrainer
fast = sys.argv[1] == "fast"
meta = json.load(open(DATA + "/meta.json"))
V = meta.get("vocab_size", 8192)
cfg = Config(vocab_size=V, seq_len=256, d_model=256, n_layers=8, n_heads=4, ffn_dim=768, act_bits=4)
d = np.memmap(DATA + "/train.bin", dtype=np.uint16, mode="r")
ix = np.random.default_rng(1337).integers(0, len(d) - 257, 64)
x = torch.from_numpy(np.stack([d[i:i + 256] for i in ix]).astype(np.int64)).cuda()
y = torch.from_numpy(np.stack([d[i + 1:i + 257] for i in ix]).astype(np.int64)).cuda()
torch.manual_seed(0); base = TernaryLM(cfg)
def run(accum, amp, fst):
    L.configure(fast=fst)
    tr = RealTrainer(copy.deepcopy(base), "cuda", seed=5, amp=amp, grad_clip=1e9, clip_passes="two", accum=accum, accum_bits=32)
    seen = capture_steps(tr)
    out = tr.step(list(x.chunk(accum)) if accum > 1 else x, list(y.chunk(accum)) if accum > 1 else y, 1e-3, 0.1)
    return out, {k: v.cpu() for k, v in seen.items()}
def rel(a, b): return max(((a[n] - b[n]).norm() / b[n].norm()).item() for n in b), {n: round(((a[n] - b[n]).norm() / b[n].norm()).item(), 4) for n in list(b)[:3]}
ref = run(1, False, False)
o1, g1 = run(1, True, fast); o4, g4 = run(4, True, fast)
print("fast" if fast else "eager", "loss", ref[0]["loss"], o1["loss"], o4["loss"], "gnorm", ref[0]["gnorm"], o1["gnorm"], o4["gnorm"])
print("batch64 vs fp32 ref:", rel(g1, ref[1])); print("accum4 vs fp32 ref:", rel(g4, ref[1])); print("accum4 vs batch64:", rel(g4, g1))
