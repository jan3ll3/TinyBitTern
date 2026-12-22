"""Tests for the real training path (tbt/real.py, train_real.py). CPU by default.

  python test_real.py                 # everything that defines done, about 5 minutes on CPU
  python test_real.py --skip_compare  # without the multi-seed real-vs-simulated comparison (about 1 minute)
  python test_real.py --bench         # only: time per step and process peak per token, real vs simulated (CPU)

Sections 7 and 8 read data_ts8k from the repository root (docs/datasets.md; --data to point elsewhere).

Sections
  1  no float copy of a ternary matrix is alive between steps; stored bytes per ternary weight
  2  the real path's gradients against plain autograd on a float mirror of the same weights
  3  the two-pass clip against torch.nn.utils.clip_grad_norm_; gradients are the same bits every time
  4  the automatic switch between two backward passes and one, and back
  5  save, load, continue == uninterrupted; loading with map_location; a checkpoint from the other device
  6  export to the packed inference format reproduces the eval logits
  7  train_real.py end to end on a tiny configuration, including --resume and --export
  8  several seeds of the real path against several seeds of the simulated candidate, on a slice of data_ts8k

The GPU is never touched unless --device cuda is passed.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
sys.path.insert(0, ROOT)                                                                # tbt, train.py, train_real.py
from tbt.lowbit_opt import LowBitAdamW  # noqa: E402
from tbt.model import Config, TernaryLM  # noqa: E402
from tbt.quant import BitLinear, act_quant, apply_hadamard, ternary_quant  # noqa: E402
from tbt.real import ClipSchedule, RealTrainer, _add_rows, float_tensor_scan, load_exported, process_memory  # noqa: E402
from train import Batches, lr_wd_at  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", help="cpu by default; pass cuda only when the GPU is free")
ap.add_argument("--skip_compare", action="store_true", help="skip section 8 (the multi-seed comparison)")
ap.add_argument("--skip_cli", action="store_true", help="skip section 7 (train_real.py in a subprocess)")
ap.add_argument("--seeds", type=int, default=6, help="seeds per arm in section 8")
ap.add_argument("--steps", type=int, default=400, help="steps per run in section 8")
ap.add_argument("--jobs", type=int, default=6, help="runs of section 8 in parallel")
ap.add_argument("--threads", type=int, default=4, help="threads per run of section 8")
ap.add_argument("--data", default=os.path.join(ROOT, "data_ts8k"))
ap.add_argument("--json", default=None, help="write section 8's (or --bench's) numbers to this file")
ap.add_argument("--bench", action="store_true", help="time per step and process peak per token, then exit")
ap.add_argument("--bench_tokens", default="8x256,24x256")
ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)        # section 8: arm name
ap.add_argument("--worker_seed", type=int, default=0, help=argparse.SUPPRESS)
ap.add_argument("--bench_worker", default=None, help=argparse.SUPPRESS)  # "path,shape,vocab,BxT"
args = ap.parse_args()
dev = args.device
PY = sys.executable

COMPARE = dict(vocab=8192, seq=64, d=96, layers=3, heads=4, ffn=288, batch=16, lr=2e-3, wd=0.1, eval_batches=8)


# ----------------------------------------------------------------------------------------------
# The simulated candidate, as train.py runs it (plain autograd, clip_grad_norm_, LowBitAdamW)
# ----------------------------------------------------------------------------------------------

class SimTrainer:
    """train.py's step for the candidate layout: ternary weights on LowBitAdamW(lat_bits=8, m_bits=4,
    m_round="sr", v_bits=4), everything else on fp32 AdamW. emb4=True puts the embedding's moments on the
    same 4-bit quantizers (its weights stay fp32), which is the whole-model candidate of review_s4_round3."""

    def __init__(self, model, lr=2e-3, grad_clip=1.0, emb4=False, amp=True):
        self.model, self.clip, self.amp = model, grad_clip, amp
        tern = [m.weight for m in model.modules() if isinstance(m, BitLinear)]
        skip = {id(p) for p in tern} | ({id(model.embed.weight)} if emb4 else set())
        rest = [p for p in model.parameters() if id(p) not in skip]
        self.fp = torch.optim.AdamW([{"params": rest, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
        self.lb = LowBitAdamW(tern, lr=lr, betas=(0.9, 0.95), eps=1e-8, lat_bits=8, m_bits=4, m_round="sr", v_bits=4)
        self.opts = [self.fp, self.lb]
        if emb4:
            self.opts.append(LowBitAdamW([model.embed.weight], lr=lr, betas=(0.9, 0.95), eps=1e-8, m_bits=4,
                                         m_round="sr", v_bits=4))

    def step(self, x, y, lr, wd):
        for opt in self.opts:
            for g in opt.param_groups:
                g["lr"] = lr
        self.lb.param_groups[0]["weight_decay"] = wd        # only the ternary matrices decay
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.amp):
            loss = self.model(x, y)[1]
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        for opt in self.opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        return {"loss": loss.item(), "gnorm": gn.item()}

    @torch.no_grad()
    def evaluate(self, batches):
        self.model.eval()
        out = []
        for x, y in batches:
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.amp):
                out.append(self.model(x, y)[1].item())
        self.model.train()
        return sum(out) / len(out)


# ----------------------------------------------------------------------------------------------
# Workers (fresh processes): one run of section 8, or one memory / time measurement
# ----------------------------------------------------------------------------------------------

def compare_worker(arm, seed):
    c = COMPARE
    torch.set_num_threads(args.threads)
    steps = args.steps
    sched = SimpleNamespace(warmup=max(1, steps // 10), steps=steps, schedule="two_stage", wd=c["wd"], min_lr_frac=0.1)
    cfg = Config(vocab_size=c["vocab"], seq_len=c["seq"], d_model=c["d"], n_layers=c["layers"], n_heads=c["heads"],
                 ffn_dim=c["ffn"], act_bits=4)
    train = Batches(os.path.join(args.data, "train.bin"), c["seq"], c["batch"], "cpu")
    val = Batches(os.path.join(args.data, "val.bin"), c["seq"], c["batch"], "cpu")
    vrng = np.random.default_rng(0)
    vbatches = [val.get(vrng) for _ in range(c["eval_batches"])]         # the same for every run
    rng = np.random.default_rng(seed)                                     # data order
    torch.manual_seed(seed)
    model = TernaryLM(cfg)                                                # same init for every arm of this seed
    if arm == "real":
        tr = RealTrainer(model, "cpu", seed=seed, clip_patience=max(10, steps // 20))
    else:
        tr = SimTrainer(model, lr=c["lr"], emb4=arm == "sim_e4")
        if arm == "sim_b":                                                # same init and data, other rounding noise
            torch.manual_seed(seed + 100_000)
    evals, losses, gnorms, passes = {}, [], [], []
    t0 = time.time()
    for step in range(steps + 1):
        if step % (steps // 4) == 0:
            evals[step] = tr.evaluate(vbatches)
        if step == steps:
            break
        lr, wd = lr_wd_at(step, sched, c["lr"])
        o = tr.step(*train.get(rng), lr, wd)
        losses.append(o["loss"]); gnorms.append(o["gnorm"]); passes.append(o.get("passes", 1))
    out = {"arm": arm, "seed": seed, "evals": evals, "loss": losses, "gnorm": gnorms, "seconds": time.time() - t0,
           "two_pass_steps": sum(p == 2 for p in passes)}
    if arm == "real":
        out.update(switches=tr.clip.switches, missed=tr.clip.missed, clipped=tr.clip.clipped_steps,
                   bytes_per_ternary_weight=tr.stored_bytes()["per_ternary_weight"], regrids=tr.regrids)
    else:
        out.update(clipped=sum(g > 1.0 for g in gnorms), regrids=tr.lb.regrids)
    print("RESULT " + json.dumps(out))


def bench_worker(spec):
    """One process: build one path at one shape, run a few steps at one batch size, report memory and time."""
    path, shape, vocab, bt = spec.split(",")
    bsz, seq = (int(v) for v in bt.split("x"))
    d, layers, heads, ffn = {"full": (512, 8, 8, 1536), "proxy": (256, 8, 8, 768)}[shape]
    cfg = Config(vocab_size=int(vocab), seq_len=max(seq, 256), d_model=d, n_layers=layers, n_heads=heads, ffn_dim=ffn, act_bits=4)
    torch.manual_seed(0)
    start = process_memory()["current"]
    if path == "sim":
        tr = SimTrainer(TernaryLM(cfg).to(dev))
    else:
        tr = RealTrainer(TernaryLM(cfg), dev, seed=0, clip_passes={"real2": "two", "real1": "one"}[path])
    g = torch.Generator().manual_seed(1)
    rnd = lambda b, t: torch.randint(0, cfg.vocab_size, (b, t), generator=g).to(dev)  # noqa: E731
    tr.step(rnd(1, 8), rnd(1, 8), 1e-3, 0.1)              # warm-up: the simulation allocates its m and v here
    gc.collect()
    rest = process_memory()
    times = []
    for _ in range(4):
        x, y = rnd(bsz, seq), rnd(bsz, seq)
        t0 = time.perf_counter()
        tr.step(x, y, 1e-3, 0.1)
        times.append(time.perf_counter() - t0)
    after = process_memory()
    if path == "sim":                                     # what the simulation really holds: fp32 weights and fp32 states
        held = [p for p in tr.model.parameters()]
        held += [v for opt in tr.opts for st in opt.state.values() for v in st.values() if torch.is_tensor(v)]
        stored = sum(t.numel() * t.element_size() for t in held)
    else:
        stored = tr.stored_bytes()["total"]
    # Live tensor bytes during one more step, from the CPU allocator's own events: the CPU counterpart of
    # torch.cuda.max_memory_allocated. (Process memory cannot show this on Windows: freed blocks stay committed.)
    from torch.profiler import ProfilerActivity, profile
    x, y = rnd(bsz, seq), rnd(bsz, seq)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        tr.step(x, y, 1e-3, 0.1)
    cur = alloc_peak = 0
    for _, nbytes in sorted((e.start_ns(), e.nbytes()) for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"):
        cur += nbytes
        alloc_peak = max(alloc_peak, cur)
    print("RESULT " + json.dumps({"path": path, "shape": shape, "vocab": int(vocab), "tokens": bsz * seq, "start": start,
                                  "rest": rest["current"], "peak_before": rest["peak"], "peak": after["peak"],
                                  "times": times, "stored": stored, "alloc_peak": alloc_peak, "alloc_left": cur,
                                  "n_tern": sum(m.in_features * m.out_features for m in tr.model.bitlinears()),
                                  "n_emb": cfg.vocab_size * cfg.d_model}))


def run_workers(cmds, jobs):
    """Run command lines in parallel, return the parsed RESULT line of each, in order."""
    out, running, todo = [None] * len(cmds), [], list(enumerate(cmds))
    # CPU runs hide the GPU from the worker altogether (the profiler would otherwise try to attach to it)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1") if dev == "cpu" else None   # an empty value is not enough everywhere
    while todo or running:
        while todo and len(running) < jobs:
            i, cmd = todo.pop(0)
            running.append((i, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT, env=env)))
        i, p = running.pop(0)
        so, se = p.communicate()
        line = [ln for ln in so.splitlines() if ln.startswith("RESULT ")]
        assert p.returncode == 0 and line, f"worker failed: {' '.join(cmds[i][2:])}\n{se[-2000:]}"
        out[i] = json.loads(line[0][7:])
    return out


if args.worker:
    compare_worker(args.worker, args.worker_seed)
    raise SystemExit(0)
if args.bench_worker:
    bench_worker(args.bench_worker)
    raise SystemExit(0)


def bench():
    sizes = args.bench_tokens.split(",")
    assert len(sizes) == 2
    res = {}
    gib = lambda v: f"{v / 2 ** 30:.2f} GiB"  # noqa: E731
    print("Memory and time of one training step on CPU, one fresh process per measurement, bf16 autocast, random tokens.")
    print("  sim   = train.py's step: autograd, clip_grad_norm_, LowBitAdamW(lat8, m4 sr, v4) + fp32 AdamW")
    print("  real2 = real path, two backward passes (exact clip);  real1 = real path, one backward pass")
    print("  stored      bytes of the tensors held between steps (weights and optimizer state), from their sizes")
    print("  step peak   peak of live tensor bytes during one step above the level before it, from the CPU allocator's")
    print("              allocation events (torch.profiler). It includes gradients and every temporary; `left` is what the")
    print("              step leaves allocated")
    print("  process     the process's peak private bytes minus its private bytes before the timed steps. On Windows freed")
    print("              blocks stay committed, so this is an upper bound that also counts memory already free")
    print("  s/step      median of 3 steps after one discarded")
    for shape, vocab in (("full", 8192), ("full", 50304), ("proxy", 8192)):
        cmds = [[PY, os.path.abspath(__file__), "--device", dev, "--bench_worker", f"{path},{shape},{vocab},{bt}"]
                for path in ("sim", "real2", "real1") for bt in sizes]
        rows = run_workers(cmds, 1)                     # one at a time: these are timings
        ta, tb = rows[0]["tokens"], rows[1]["tokens"]
        print(f"\n  shape {shape}, vocabulary {vocab}: {rows[0]['n_tern'] / 1e6:.2f}M ternary + {rows[0]['n_emb'] / 1e6:.2f}M embedding weights")
        print(f"  {'path':<6}{'stored':>11}{f'step peak {ta}':>16}{f'step peak {tb}':>16}{'per token':>12}{'left':>9}"
              f"{f'process {ta}':>14}{f'process {tb}':>14}{'per token':>12}{f's/step {ta}':>13}{f's/step {tb}':>13}{'tok/s':>8}")
        for k, path in enumerate(("sim", "real2", "real1")):
            a, b = rows[2 * k], rows[2 * k + 1]
            for r in (a, b):
                assert r["peak"] > r["peak_before"], "the timed steps did not set the process peak; use a larger batch"
            pa, pb = a["peak"] - a["rest"], b["peak"] - b["rest"]
            slope_p = (pb - pa) / (tb - ta)
            slope_a = (b["alloc_peak"] - a["alloc_peak"]) / (tb - ta)
            sa, sb_ = float(np.median(a["times"][1:])), float(np.median(b["times"][1:]))
            res[f"{shape},{vocab},{path}"] = dict(stored=a["stored"], alloc_peak=(a["alloc_peak"], b["alloc_peak"]), alloc_per_token=slope_a,
                                                  alloc_left=(a["alloc_left"], b["alloc_left"]), process_peak=(pa, pb),
                                                  process_per_token=slope_p, seconds=(sa, sb_), tokens=(ta, tb))
            print(f"  {path:<6}{a['stored'] / 2 ** 20:>7.1f} MiB{gib(a['alloc_peak']):>16}{gib(b['alloc_peak']):>16}{slope_a:>12,.0f}"
                  f"{b['alloc_left'] / 2 ** 20:>5.1f} MiB{gib(pa):>14}{gib(pb):>14}{slope_p:>12,.0f}{sa:>13.2f}{sb_:>13.2f}{tb / sb_:>8.0f}")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if args.bench:
    bench()
    raise SystemExit(0)


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
TMP = tempfile.mkdtemp(prefix="test_real_")
T0 = time.time()


def tiny_cfg(**kw):
    base = dict(vocab_size=768, seq_len=64, d_model=64, n_layers=2, n_heads=4, ffn_dim=192, act_bits=4)
    return Config(**{**base, **kw})


def odd_cfg():
    return Config(vocab_size=1003, seq_len=40, d_model=60, n_layers=3, n_heads=3, ffn_dim=76, act_bits=4,
                  hadamard=True, hadamard_layers="all", bias=True)


def float_model(cfg, seed):
    torch.manual_seed(seed)
    m = TernaryLM(cfg)
    for _, p in m.named_parameters():                     # gains and biases away from 1 and 0
        if p.dim() == 1:
            p.data.add_(0.1 * torch.randn_like(p))
    return m


def make(cfg, seed=0, **kw):
    return RealTrainer(float_model(cfg, seed), dev, seed=seed + 1000, **kw)


def batch(cfg, gen, b=6, t=48):
    x = torch.randint(0, cfg.vocab_size, (b, t), generator=gen)
    return x.to(dev), ((x * 7 + 3) % cfg.vocab_size).to(dev)          # a fixed function of the token: learnable


def flat_state(tr):
    """Every stored tensor and scalar of a trainer, by name."""
    out = {}
    for e in tr.layers:
        for k, v in e.state.state_dict().items():
            out[f"{e.name}/{k}"] = v
    for k, v in tr.emb.state_dict().items():
        out[f"embed/{k}"] = v
    for n, p, _ in tr.small:
        out[n] = p.detach()
    for i, p in enumerate(tr.opt.param_groups[0]["params"]):
        for k, v in tr.opt.state.get(p, {}).items():
            out[f"adamw/{i}/{k}"] = v
    out["generator"] = tr.gen.get_state()
    return out


def state_diff(a, b):
    """(number of differing elements, number of elements, names that differ) between two trainers."""
    fa, fb = flat_state(a), flat_state(b)
    assert fa.keys() == fb.keys()
    bad = tot = 0
    names = []
    for k in fa:
        x, y = fa[k], fb[k]
        if torch.is_tensor(x):
            n = int((x != y).sum())
            tot += x.numel()
        else:
            n = int(x != y)
            tot += 1
        bad += n
        if n:
            names.append(k)
    return bad, tot, names


def live_big_tensors(min_numel):
    """Every live tensor of any dtype with at least min_numel elements: {dtype: bytes}, storages counted once."""
    gc.collect()
    seen, out = set(), {}
    for o in gc.get_objects():
        if issubclass(type(o), torch.Tensor) and o.numel() >= min_numel:
            ptr = o.untyped_storage().data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                k = str(o.dtype).replace("torch.", "")
                out[k] = out.get(k, 0) + o.numel() * o.element_size()
    return out


def section(title):
    print(f"\n[{time.time() - T0:5.0f}s] {title}")


# ----------------------------------------------------------------------------------------------
# 1. No float copy of a ternary matrix between steps; stored bytes
# ----------------------------------------------------------------------------------------------
section("1. live-tensor scan and stored bytes")
cfg = tiny_cfg()
gen = torch.Generator().manual_seed(1)

# The scan has teeth: on the simulated path it finds the fp32 weight, m and v of every ternary matrix.
sim = SimTrainer(float_model(cfg, 0).to(dev), amp=False)
sizes = [m.weight.numel() for m in sim.model.modules() if isinstance(m, BitLinear)]
min_numel, n_mats = min(sizes), len(sizes)
sim.step(*batch(cfg, gen), 1e-3, 0.1)
found = float_tensor_scan(min_numel, allowed=[sim.model.embed.weight])
found = [f for f in found if f[0][0] != cfg.vocab_size]              # leave the embedding's own AdamW state aside
print(f"   simulated path, between steps: {len(found)} float tensors of ternary-matrix size "
      f"({sum(f[2] for f in found):,} bytes; {n_mats} matrices x fp32 weight, m, v = {3 * n_mats})")
assert len(found) == 3 * n_mats and all(f[1] == "float32" for f in found)
del sim, found

tr = make(cfg, clip_patience=3, clip_margin=10.0,         # margin 10: goes to one pass after 3 steps, whatever the norm
          one_pass_clip=False)                            # the schedule's two-pass steps, not the one-pass exact clip
allowed = [tr.emb.w]
assert all(e.module.weight is None for e in tr.layers), "a float latent survived conversion"
assert float_tensor_scan(min_numel, allowed) == [], "float copy alive right after conversion"
seen_passes = set()
for i in range(10):
    o = tr.step(*batch(cfg, gen), 2e-3, 0.1)
    seen_passes.add(o["passes"])
    leak = float_tensor_scan(min_numel, allowed)
    assert leak == [], f"float tensor of ternary-matrix size alive after step {i}: {leak}"
assert seen_passes == {1, 2}
vb = [batch(cfg, gen) for _ in range(2)]
tr.evaluate(vb), tr.dead_units(vb), tr.weight_stats()
tr.save(os.path.join(TMP, "scan.pt")), tr.export(os.path.join(TMP, "scan_packed.pt"))
tr.verify_export(os.path.join(TMP, "scan_packed.pt"), vb[0][0])
assert float_tensor_scan(min_numel, allowed) == [], "float copy alive after eval / save / export"
leak = tr.layers[0].state.latent()                       # positive control: one deliberate fp32 copy is found
assert len(float_tensor_scan(min_numel, allowed)) == 1
del leak
inv = live_big_tensors(min_numel)
held = sum(t.numel() * t.element_size() for e in tr.layers for t in (e.state.codes, e.state.m_q, e.state.v_q) if t.numel() >= min_numel)
held += sum(t.numel() * t.element_size() for t in (tr.emb.w, tr.emb.m_q, tr.emb.v_q) if t.numel() >= min_numel)
print(f"   real path, after conversion, after each of 10 steps (two-pass and one-pass), after eval, save and export:")
print(f"   0 float tensors of ternary-matrix size or larger other than the fp16 embedding weight")
print(f"   every live tensor with >= {min_numel} elements, by dtype: {inv}; the packed states account for {held:,} bytes")
assert set(inv) <= {"int8", "uint8", "float16"} and sum(inv.values()) == held, (inv, held)
sb = tr.stored_bytes()
print(f"   stored: {sb['per_ternary_weight']:.4f} bytes per ternary weight, {sb['per_embedding_weight']:.4f} per embedding weight")
assert 2.03 <= sb["per_ternary_weight"] < 2.04 and 3.03 <= sb["per_embedding_weight"] < 3.04
del tr, allowed, vb                                      # `allowed` holds that trainer's fp16 embedding

# parameter groups as in train.py: every ternary matrix decays, early-layer gate_up gets the lower LR,
# the embedding gets the base LR and no decay
tr = make(cfg, gate_lr_mult=0.5, gate_layers=(1,), clip_mode="none")
calls = {}


def spy(name, st):
    orig = st.step
    st.step = lambda g, lr, wd=0.0, consume_grad=False, **kw: (calls.__setitem__(name, (lr, wd)),
                                                                orig(g, lr, wd, consume_grad=consume_grad, **kw))[1]


for e in tr.layers:
    spy(e.name, e.state)
spy("embed.weight", tr.emb)
tr.step(*batch(cfg, gen), 3e-3, 0.07)
want = {e.name: (3e-3 * (0.5 if e.name == "blocks.1.ffn.gate_up.weight" else 1.0), 0.07) for e in tr.layers}
want["embed.weight"] = (3e-3, 0.0)
assert calls == want, calls
assert [g["lr"] for g in tr.opt.param_groups] == [3e-3] and tr.opt.param_groups[0]["weight_decay"] == 0.0
print("   parameter groups: ternary matrices get the schedule's weight decay, blocks.1.ffn.gate_up the LR multiplier, "
      "the embedding and the gains/biases no decay: ok")
del tr

tr = make(cfg, lat_bits=10)                               # the 10-bit arm the simulation's constructor rejects
for _ in range(3):
    tr.step(*batch(cfg, gen), 2e-3, 0.1)
tr.export(os.path.join(TMP, "lat10.pt"))
d10 = tr.verify_export(os.path.join(TMP, "lat10.pt"), batch(cfg, gen)[0])
print(f"   10-bit latent (int16 codes): {tr.stored_bytes()['per_ternary_weight']:.4f} bytes per ternary weight; trains, exports "
      f"(max logit diff {d10[0]:.1e}); float copies found: {len(float_tensor_scan(min_numel, [tr.emb.w]))}")
assert d10[0] == 0.0 and 3.03 <= tr.stored_bytes()["per_ternary_weight"] < 3.04 and float_tensor_scan(min_numel, [tr.emb.w]) == []
del tr

for vocab in (8192, 50304):                              # the full-scale shape: conversion only, no step
    big = RealTrainer(TernaryLM(Config(vocab_size=vocab, seq_len=512, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, act_bits=4)), dev)
    sb, cnt = big.stored_bytes(), big.counts()
    leak = float_tensor_scan(512 * 512, [big.emb.w])
    fp32 = 12 * sum(cnt.values())
    print(f"   full-scale shape, vocabulary {vocab}: {cnt['ternary'] / 1e6:.2f}M ternary at {sb['per_ternary_weight']:.4f} bytes/weight "
          f"= {sb['ternary'] / 2 ** 20:.1f} MiB, embedding {sb['embedding'] / 2 ** 20:.1f} MiB, total {sb['total'] / 2 ** 20:.1f} MiB "
          f"(fp32 AdamW {fp32 / 2 ** 20:.1f} MiB, {fp32 / sb['total']:.2f}x); float copies found: {len(leak)}")
    assert leak == [] and abs(sb["per_ternary_weight"] - 2.03125) < 1e-4
    del big


# ----------------------------------------------------------------------------------------------
# 2. Gradients of the real path against plain autograd on a float mirror
# ----------------------------------------------------------------------------------------------
section("2. gradients against plain autograd (fp32, no autocast)")


class CleanBitLinear(BitLinear):
    """Plain autograd, matmul operands exactly codes * scale (test_lean.py's reference for the codes-only path)."""

    def forward(self, x):
        x = self.norm(x)
        if self.use_hadamard:
            x = apply_hadamard(x, self.h)
        dtype = x.dtype
        xf = x.float()
        if self.act_bits < 16:
            xq, xs = act_quant(xf, self.act_bits)
            xf = (xq * xs).detach() + (xf - xf.detach())
        wf = self.weight.float()
        wq, ws = ternary_quant(wf)
        wf = (wq * ws).detach() + (wf - wf.detach())
        b = None if self.bias is None else self.bias.to(dtype)
        y = F.linear(xf.to(dtype), wf.to(dtype), b)
        if self.act_bits <= 8 and xq.is_cuda:
            import tbt.lean as lean_mod
            if lean_mod._CFG["int_mm"] and lean_mod._TK.available(xq.device):
                # the trainer's integer matmul (tbt/tern_kernels.py): exact integer sum, one fp32 scaling, + bias
                exact = (xq.double() @ wq.double().t()).float() * (xs * ws)
                if self.bias is not None:
                    exact = exact + self.bias.float()
                y = exact.to(y.dtype).detach() + (y - y.detach())
        return y


def float_mirror(tr):
    """A float TernaryLM holding exactly the weights the packed states represent."""
    m = TernaryLM(Config.from_dict(tr.cfg.to_dict())).to(dev)
    with torch.no_grad():
        for e in tr.layers:
            layer = m.get_submodule(e.prefix)
            layer.__class__ = CleanBitLinear
            layer.weight.copy_(e.state.latent())
            q, s = ternary_quant(layer.weight)
            assert torch.equal(q.to(torch.int8), e.state.ternary()) and s.item() == e.state.scale().item()
            layer.norm.weight.copy_(e.module.norm.weight)
            if layer.bias is not None:
                layer.bias.copy_(e.module.bias)
        m.embed.weight.copy_(tr.emb.w.float())
        m.norm.weight.copy_(tr.model.norm.weight)
    return m.train()


worst = 0.0
for name, c in (("tiny", tiny_cfg()), ("odd shape, Hadamard on every layer, bias", odd_cfg()),
                ("8-bit activations", tiny_cfg(act_bits=8)), ("SwiGLU arm", tiny_cfg(ffn_act="silu"))):
    for seed in (0, 1):
        tr = make(c, seed, amp=False, chunk=37)
        for _ in range(2):                                # a couple of steps so the moments and codes are not fresh
            tr.step(*batch(c, gen, t=40), 2e-3, 0.1)
        x, y = batch(c, gen, t=40)
        ref = float_mirror(tr)
        loss_ref = ref(x, y)[1]
        loss_ref.backward()
        loss, grads = tr.gradients(x, y)
        assert set(grads) == {n for n, _ in ref.named_parameters()}
        errs = {n: ((grads[n] - p.grad).abs().max() / p.grad.abs().max().clamp_min(1e-30)).item() for n, p in ref.named_parameters()}
        w = max(errs, key=errs.get)
        worst = max(worst, errs[w])
        print(f"   {name}, seed {seed}: loss diff {abs(loss - loss_ref.item()):.1e}; worst gradient error {errs[w]:.1e} ({w}); "
              f"embedding (head + lookup combined) {errs['embed.weight']:.1e}")
        assert abs(loss - loss_ref.item()) < 1e-5 and errs[w] < 2e-5
        del tr, ref, grads
print(f"   worst over all: {worst:.1e} of the tensor's largest entry (tolerance 2e-5)")


# ----------------------------------------------------------------------------------------------
# 3. The two-pass clip against clip_grad_norm_
# ----------------------------------------------------------------------------------------------
section("3. two-pass clip against torch.nn.utils.clip_grad_norm_")


NORM_INFO = {}


def reference_step(tr, x, y, lr, wd, clip):
    """Hold every gradient, clip with torch's own function, then step: the unfused way.

    clip_grad_norm_ has two ways to take the per-tensor norms: torch.linalg.vector_norm on each tensor
    (foreach=False), or one batched call (torch._foreach_norm, the default wherever it is supported). On
    the CPU the two give the same bits here; on CUDA the batched call is another kernel that adds the squares
    in another order, so the two give norms that can differ in the last bit. The trainer takes its norms
    with vector_norm, one tensor at a time as the gradients stream past, so the exact reference is
    foreach=False. The default call's norm is recorded in NORM_INFO for a tolerance check."""
    loss, grads = tr.gradients(x, y)
    params = []
    for n in tr.order:
        p = torch.nn.Parameter(torch.empty_like(grads[n]))
        p.grad = grads[n]
        params.append(p)
    held = [p.grad for p in params]
    NORM_INFO["default"] = torch.nn.utils.get_total_norm(held).item()
    NORM_INFO["per_tensor_differ"] = sum(int(a != b) for a, b in zip(torch._foreach_norm(held, 2.0),
                                                                    [torch.linalg.vector_norm(g) for g in held]))
    total = torch.nn.utils.clip_grad_norm_(params, clip, foreach=False)   # scales the held gradients in place
    tr.apply_gradients(grads, lr, wd)
    return loss, total.item()


for amp in (False, True):
    for name, c, thr in (("tiny", tiny_cfg(), 1.0), ("odd shape, Hadamard, bias", odd_cfg(), 0.3)):
        a = make(c, 3, amp=amp, clip_passes="two", grad_clip=thr)
        b = make(c, 3, amp=amp, clip_passes="two", grad_clip=thr)
        assert state_diff(a, b)[0] == 0
        rows = []
        for k in range(3):
            x, y = batch(c, gen, t=40)
            oa = a.step(x, y, 2e-3, 0.1)
            lb, nb = reference_step(b, x, y, 2e-3, 0.1, thr)
            bad, tot, names = state_diff(a, b)
            nd = NORM_INFO["default"]
            rows.append((oa["gnorm"], abs(oa["gnorm"] - nb) / nb, bad, tot, abs(oa["gnorm"] - nd) / nd, NORM_INFO["per_tensor_differ"]))
            assert oa["clipped"] and oa["passes"] == 2 and nb > thr, f"the clip was meant to bind here (norm {nb})"
            assert oa["loss"] == lb and oa["gnorm"] == nb, (oa["gnorm"], nb, nd)
            assert bad == 0, (bad, tot, names[:5])
            # against the default (batched) norm: the same gradients, squares added in another order. fp32
            # resolves 6e-8; 1e-6 leaves room for a few last-bit steps and is far below anything that
            # matters to a clip threshold.
            assert rows[-1][4] <= 1e-6, (oa["gnorm"], nd)
            b.load_state_dict(copy.deepcopy(a.state_dict()))       # next step starts from identical states again
        print(f"   {name}, {'bf16 autocast' if amp else 'fp32'}: norms {[round(r[0], 3) for r in rows]} (threshold {thr}, all clipped); "
              f"norm vs clip_grad_norm_(foreach=False) rel. diff {max(r[1] for r in rows):.1e}; "
              f"differing stored elements after the step {[r[2] for r in rows]} of {rows[0][3]:,}; "
              f"vs the default batched norm: rel. diff {max(r[4] for r in rows):.1e}, per-tensor norms that differ "
              f"between the two kernels {[r[5] for r in rows]} of {len(a.order)}")
        del a, b

# when the clip does not bind, two passes, one pass and no clipping at all are the same update
c = tiny_cfg()
variants = {"two": make(c, 4, clip_passes="two", grad_clip=1e3), "one": make(c, 4, clip_passes="one", grad_clip=1e3),
            "none": make(c, 4, clip_mode="none"), "ref": make(c, 4, clip_passes="two", grad_clip=1e3)}
for k in range(3):
    x, y = batch(c, gen)
    for nm, t in variants.items():
        reference_step(t, x, y, 2e-3, 0.1, 1e3) if nm == "ref" else t.step(x, y, 2e-3, 0.1)
bad = [state_diff(variants["two"], variants[nm])[0] for nm in ("one", "none", "ref")]
print(f"   clip not binding, 3 steps: two-pass vs one-pass, vs clip_mode none, vs held-gradient reference: differing elements {bad}")
assert bad == [0, 0, 0]
del variants

# The exact comparisons above need the embedding's gradient to be the same bits every time it is computed:
# the two-pass step computes it twice (measure, then apply) and the reference once more. On CUDA a plain
# index_add_ adds repeated tokens in no fixed order, so the trainer sums through tbt.real._add_rows.
g3 = torch.Generator().manual_seed(3)
for V, N, d, hi in ((1003, 240, 60, 1003), (768, 4096, 64, 23), (8192, 16384, 128, 300)):
    idx, rows, base = torch.randint(0, hi, (N,), generator=g3), torch.randn(N, d, generator=g3), torch.randn(V, d, generator=g3)
    cpu_sum = base.clone().index_add_(0, idx, rows)                    # the CPU's sequential sum
    i_, r_, b_ = idx.to(dev), rows.to(dev), base.to(dev)
    outs = [_add_rows(b_.clone(), i_, r_) for _ in range(20)]
    plain = [b_.clone().index_add_(0, i_, r_) for _ in range(20)]
    same = all(torch.equal(o, outs[0]) for o in outs)
    print(f"   row sums, {N} rows over {min(hi, V)} of {V} indices, 20 repeats on {dev}: _add_rows identical {same} "
          f"(plain index_add_ identical: {all(torch.equal(o, plain[0]) for o in plain)}); "
          f"same bits as the CPU's sequential sum: {torch.equal(outs[0].cpu(), cpu_sum)}")
    assert same, "the embedding gradient's row sum is not reproducible on this device"
    del outs, plain

for amp in (False, True):
    for name, c in (("tiny", tiny_cfg()), ("odd shape, Hadamard, bias", odd_cfg())):
        tr = make(c, 8, amp=amp)
        for _ in range(2):
            tr.step(*batch(c, gen, t=40), 2e-3, 0.1)
        x = torch.randint(0, c.vocab_size, (6, 40), generator=gen)
        x[:3] %= 19                                                    # half the batch: 120 tokens over 19 ids
        x, y = x.to(dev), ((x * 7 + 3) % c.vocab_size).to(dev)
        l0, g0 = tr.gradients(x, y)
        bad = {}
        for _ in range(8):
            l1, g1 = tr.gradients(x, y)
            assert l1 == l0
            for n in g0:
                k = int((g0[n] != g1[n]).sum())
                if k:
                    bad[n] = bad.get(n, 0) + k
        print(f"   {name}, {'bf16 autocast' if amp else 'fp32'}: every gradient computed 9 times from one batch with heavy "
              f"token repeats: differing elements {sum(bad.values())} of {sum(g.numel() for g in g0.values()):,} {sorted(bad) or ''}")
        assert not bad, f"gradients are not reproducible on {dev}: {bad}"
        del tr, g0, g1


# ----------------------------------------------------------------------------------------------
# 4. The automatic switch
# ----------------------------------------------------------------------------------------------
section("4. automatic switch between two passes and one")
s = ClipSchedule(clip=1.0, patience=4, margin=0.8)
trace = []
norms = [2.0, 1.5, 0.7, 0.7, 0.9, 0.7, 0.7, 0.7, 0.7,    # calm streak broken once by 0.9 (> margin), then 4 calm steps
         0.5, 0.5, 1.3,                                  # one-pass; 1.3 exceeds the threshold
         0.6] * 1 + [0.6] * 8 + [0.4, 0.4]               # two-pass again; patience is now 8
for n in norms:
    two = s.two_pass()
    trace.append((2 if two else 1, s.update(n, two)))
assert [t[0] for t in trace] == [2] * 9 + [1] * 3 + [2] * 8 + [1] * 3, trace
assert [t[1] for t in trace if t[1]] == ["to_one", "to_two", "to_one"]
assert s.missed == [(11, 1.3)] and s.patience == 8 and s.switches == [(8, "one"), (11, "two"), (19, "one")]
assert not ClipSchedule(mode="none").two_pass() and ClipSchedule(passes="two").two_pass() and not ClipSchedule(passes="one").two_pass()
print("   schedule alone: two passes -> one after 4 calm steps -> back to two at the first step over the threshold "
      "(recorded as missed) -> one again after 8 calm steps: ok")

c = tiny_cfg()
tr = make(c, 5, clip_patience=5, clip_margin=0.8, grad_clip=1.0, one_pass_clip=False)   # the schedule's two passes
log, forced = [], None
for i in range(400):
    if forced is None and tr.clip.state == "one" and len(log) >= 3 and all(r[1] == 1 for r in log[-3:]):
        forced = i                                       # three one-pass steps done: now make the threshold bind
        tr.clip.clip = 0.5 * log[-1][2]
    o = tr.step(*batch(c, gen), 2e-3, 0.1)
    log.append((i, o["passes"], o["gnorm"], o["clipped"], o["missed"], o["event"]))
    if forced is not None and i == forced + 3:
        tr.clip.clip = 1.0                               # threshold back to normal: the schedule should calm down again
    if forced is not None and i > forced + 3 and o["event"] == "to_one":
        break
first_one = next(r[0] for r in log if r[5] == "to_one")
assert all(r[1] == 2 for r in log[:first_one + 1]) and any(r[3] for r in log[:first_one]), "starts in two passes, and clips"
assert all(g <= 0.8 for _, _, g, *_ in log[first_one - 4:first_one + 1]), "switched only after 5 calm steps"
assert log[forced][1] == 1 and log[forced][4] and log[forced][5] == "to_two", log[forced]
assert all(r[1] == 2 and r[3] for r in log[forced + 1:forced + 4]), "after the miss: two passes, clipping exactly"
assert log[-1][5] == "to_one" and tr.clip.patience == 10 and len(tr.clip.missed) == 1
back = log[-1][0]
assert all(r[1] == 2 for r in log[forced + 1:back + 1]) and back - (forced + 3) >= 10
o = tr.step(*batch(c, gen), 2e-3, 0.1)
assert o["passes"] == 1
print(f"   in training: two passes for steps 0-{first_one} ({sum(r[3] for r in log[:first_one + 1])} of them clipped), one pass from step "
      f"{first_one + 1}; threshold forced below the norm at step {forced}: that step ran unclipped and was recorded "
      f"(norm {log[forced][2]:.3f}), steps {forced + 1}-{back} ran two passes, one pass again from step {back + 1}")
del tr


# ----------------------------------------------------------------------------------------------
# 5. Save, load, continue
# ----------------------------------------------------------------------------------------------
section("5. save, load and continue against an uninterrupted run")
for amp, c in ((True, tiny_cfg()), (False, odd_cfg())):
    data = torch.Generator().manual_seed(77)
    batches = [batch(c, data, t=40) for _ in range(14)]
    lrs = [2e-3 * min(1.0, (i + 1) / 4) * (1 - i / 30) for i in range(14)]
    kw = dict(amp=amp, clip_patience=4, clip_margin=10.0)             # crosses the two-pass -> one-pass switch at step 4
    full = make(c, 6, **kw)
    la = [full.step(*batches[i], lrs[i], 0.1 if i < 10 else 0.0)["loss"] for i in range(14)]
    part = make(c, 6, **kw)
    lb = [part.step(*batches[i], lrs[i], 0.1)["loss"] for i in range(7)]
    path = os.path.join(TMP, "resume.pt")
    part.save(path, note="step 7")
    del part
    cont = RealTrainer.load(path, device=dev)
    lb += [cont.step(*batches[i], lrs[i], 0.1 if i < 10 else 0.0)["loss"] for i in range(7, 14)]
    bad, tot, names = state_diff(full, cont)
    same_clip = full.clip.state_dict() == cont.clip.state_dict()
    print(f"   {'bf16 autocast' if amp else 'fp32, odd shape'}: 14 steps vs 7 + save + load + 7: losses equal {la == lb}, "
          f"differing stored elements {bad} of {tot:,}, clip schedule equal {same_clip}, "
          f"checkpoint {os.path.getsize(path) / 1024:.0f} kB for {full.stored_bytes()['total'] / 1024:.0f} kB of state")
    assert la == lb and bad == 0 and same_clip and full.cb_order == cont.cb_order
    del full, cont

# The checkpoint loaded the way train_real.py --resume loads it: torch.load moves every tensor to the device,
# the generator's state included (which on CUDA has to go back to the CPU before it can be set).
def loaded(**change):
    """The checkpoint read anew each time: a trainer takes over the tensors of the dict it loads."""
    return {**torch.load(path, map_location=dev, weights_only=False), **change}


ck = loaded()
assert ck["gen_device"] == torch.device(dev).type
gen_saved = ck["gen"].cpu().clone()
t1 = RealTrainer.load(ck, device=dev)
assert t1.gen_restored and torch.equal(t1.gen.get_state(), gen_saved)
# A checkpoint from the other kind of device: its generator state does not fit this device's generator.
other = dict(gen_device="cuda" if torch.device(dev).type == "cpu" else "cpu",
             gen=torch.zeros(gen_saved.numel() + 8, dtype=torch.uint8))
t2, t3 = RealTrainer.load(loaded(**other), device=dev), RealTrainer.load(loaded(**other), device=dev)
assert not t2.gen_restored and state_diff(t1, t2)[2] == ["generator"] and state_diff(t2, t3)[0] == 0
x, y = batch(c, data, t=40)
t2.step(x, y, 1e-3, 0.1), t3.step(x, y, 1e-3, 0.1)
assert state_diff(t2, t3)[0] == 0
print(f"   checkpoint loaded with map_location={dev}: generator restored; a checkpoint from the other kind of device: "
      "weights and moments loaded exactly, generator seeded anew (the same way each time), flagged, and it steps")
if torch.device(dev).type == "cuda":                                   # the real thing: written on the GPU, loaded on the CPU
    tc = RealTrainer.load(path, device="cpu")
    fa, fb = flat_state(t1), flat_state(tc)
    diff = sum(int((fa[k].cpu() != fb[k]).sum()) for k in fa if k != "generator" and torch.is_tensor(fa[k]))
    lg, lc = t1.eval_forward(x, y).item(), tc.eval_forward(x.cpu(), y.cpu()).item()
    tc.step(x.cpu(), y.cpu(), 1e-3, 0.1)
    print(f"   written on cuda, loaded on cpu: generator restored {tc.gen_restored}, differing stored elements {diff}, "
          f"eval loss cuda {lg:.6f} cpu {lc:.6f}; it steps")
    assert not tc.gen_restored and diff == 0 and abs(lg - lc) < 1e-3 * abs(lg)
    del tc
del t1, t2, t3, ck, other


# ----------------------------------------------------------------------------------------------
# 6. Export
# ----------------------------------------------------------------------------------------------
section("6. export to the packed inference format")
for amp, c in ((False, tiny_cfg()), (True, tiny_cfg()), (False, odd_cfg()), (True, odd_cfg())):
    tr = make(c, 7, amp=amp)
    for _ in range(5):
        tr.step(*batch(c, gen, t=40), 2e-3, 0.1)
    path = os.path.join(TMP, "packed.pt")
    tr.export(path)
    x, y = batch(c, gen, b=4, t=40)
    diff, agree = tr.verify_export(path, x)
    packed = load_exported(path, dev)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
        loss_packed = packed(x, y)[1].item()
    loss_eval = tr.eval_forward(x, y).item()
    # the training-mode forward (the arithmetic the gradients belong to) on the same batch, for reference
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
        from tbt.lean import lean_forward
        loss_train = lean_forward(tr.model, x, y, ternary_source=tr._ternary_source).item()
    n_codes = sum(e.state.numel for e in tr.layers)
    packed_bytes = sum(v.numel() for k, v in packed.state_dict().items() if k.endswith(".packed"))
    print(f"   {'odd shape, Hadamard, bias' if c.hadamard else 'tiny'}, {'bf16 autocast' if amp else 'fp32'}: "
          f"max |logit diff| exported vs eval {diff:.1e}, top-1 agreement {agree * 100:.1f}%; loss exported {loss_packed:.6f}, "
          f"eval {loss_eval:.6f}, training-mode forward {loss_train:.6f}; {packed_bytes * 8 / n_codes:.3f} bits per ternary weight on disk")
    assert diff == 0.0 and agree == 1.0, "the exported model does not reproduce the eval logits"
    assert abs(loss_packed - loss_eval) < 1e-4 and abs(loss_train - loss_eval) < 0.05 * loss_eval
    del tr, packed


# ----------------------------------------------------------------------------------------------
# 7. train_real.py end to end
# ----------------------------------------------------------------------------------------------
if not args.skip_cli:
    section("7. train_real.py on a tiny configuration (subprocess), with --resume and --export")
    common = [PY, os.path.join(ROOT, "train_real.py"), "--device", dev, "--data", args.data, "--out_dir", TMP,
              "--d_model", "64", "--n_layers", "2", "--n_heads", "4", "--ffn_dim", "192", "--seq_len", "64", "--batch", "16",
              "--steps", "40", "--warmup", "8", "--eval_every", "20", "--eval_iters", "4", "--log_every", "10",
              "--act_bits", "4", "--clip_patience", "6", "--hadamard", "--bias", "--a8_frac", "0.25", "--gate_lr_mult", "0.5"]

    def cli(*extra):
        r = subprocess.run(common + list(extra), capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
        return r.stdout

    def read_log(run):
        return [json.loads(ln) for ln in open(os.path.join(TMP, run, "log.jsonl"))]

    out = cli("--run", "cli_full")
    full = read_log("cli_full")
    evals = [r for r in full if "val_loss" in r]
    steps = [r for r in full if "loss" in r and "val_loss" not in r]
    assert [r["step"] for r in evals] == [0, 20, 40] and evals[-1]["val_loss"] < evals[0]["val_loss"] - 1.0
    assert [r["act_bits"] for r in evals] == [8, 4, 4], "the A8 -> A4 switch at step 10 did not happen"
    for k in ("state_bytes", "peak_mem", "peak_mem_kind"):
        assert k in evals[-1]
    for k in ("tok_per_s", "peak_mem", "gnorm", "two_pass_frac"):
        assert k in steps[-1]
    for f in ("last.pt", "best.pt", "packed.pt", "args.json"):
        assert os.path.exists(os.path.join(TMP, "cli_full", f)), f
    exp = [r for r in full if "export_max_logit_diff" in r][0]
    assert exp["export_max_logit_diff"] == 0.0
    cli("--run", "cli_part", "--stop_after", "20")
    cli("--run", "cli_part", "--resume", os.path.join(TMP, "cli_part", "last.pt"))
    part = [r for r in read_log("cli_part") if "val_loss" in r]
    assert [r["step"] for r in part] == [0, 20, 40]
    print(f"   val loss {evals[0]['val_loss']:.4f} -> {evals[-1]['val_loss']:.4f} in 40 steps; {steps[-1]['tok_per_s']:,.0f} tokens/s on {dev}; "
          f"state {evals[-1]['state_bytes'] / 2 ** 20:.2f} MiB; {evals[-1]['peak_mem_kind']} {evals[-1]['peak_mem'] / 2 ** 20:.0f} MiB")
    print(f"   stopped at step 20 and resumed: final val loss {part[-1]['val_loss']!r} vs uninterrupted {evals[-1]['val_loss']!r}")
    assert part[-1]["val_loss"] == evals[-1]["val_loss"], "resume does not reproduce the uninterrupted run"
    out = cli("--export", os.path.join(TMP, "cli_full", "best.pt"), "--export_out", os.path.join(TMP, "cli_export.pt"))
    line = [ln for ln in out.splitlines() if ln.startswith("verify")][0]
    print(f"   --export best.pt: {line}")
    assert "0.00e+00" in line and "100.00%" in line


# ----------------------------------------------------------------------------------------------
# 8. Real path against the simulated candidate, several seeds each
# ----------------------------------------------------------------------------------------------
if not args.skip_compare:
    c = COMPARE
    # the comparison model's vocabulary is fixed (data_ts8k's); another tokenizer's ids would index past its embedding
    with open(os.path.join(args.data, "meta.json")) as f:
        data_vocab = json.load(f)["vocab_size"]
    if data_vocab != c["vocab"]:
        raise SystemExit(f"section 8 needs a dataset with a {c['vocab']}-token vocabulary (data_ts8k, docs/datasets.md); "
                         f"{args.data} has {data_vocab}. Point --data at data_ts8k, or pass --skip_compare.")
    arms = ["real", "sim", "sim_e4", "sim_b"]
    seeds = [1337 + i for i in range(args.seeds)]
    section(f"8. real path against the simulated candidate: {len(seeds)} seeds x {len(arms)} arms x {args.steps} steps")
    print(f"   model d{c['d']}, {c['layers']} layers, FFN {c['ffn']}, vocabulary {c['vocab']}, A4; data_ts8k, {c['batch']} x {c['seq']} tokens per step;")
    print(f"   train.py's recipe: lr {c['lr']}, two-stage schedule, warmup {max(1, args.steps // 10)}, wd {c['wd']}, clip 1.0, bf16 autocast")
    print("   real    this path: packed states, fp16 embedding with 4-bit moments, lean backward, automatic two-pass clip")
    print("   sim     LowBitAdamW(lat8, m4 sr, v4) on autograd for the ternary weights; embedding on fp32 AdamW (train.py default)")
    print("   sim_e4  sim, with the embedding's moments on the same 4-bit quantizers (its weights fp32)")
    print("   sim_b   sim again with the same initial weights and data order but other rounding noise (how far rounding noise alone moves a run)")
    print("   A seed fixes the initial weights and the data order in every arm.")
    cmds = [[PY, os.path.abspath(__file__), "--worker", arm, "--worker_seed", str(sd), "--steps", str(args.steps), "--threads", str(args.threads),
             "--data", args.data] for arm in arms for sd in seeds]
    res = run_workers(cmds, args.jobs)
    by = {arm: [r for r in res if r["arm"] == arm] for arm in arms}
    last = str(args.steps)
    fin = {arm: np.array([r["evals"][last] for r in by[arm]]) for arm in arms}
    tail = {arm: np.array([np.mean(r["loss"][-50:]) for r in by[arm]]) for arm in arms}
    area = {arm: np.array([np.mean(r["loss"]) for r in by[arm]]) for arm in arms}
    print(f"\n   val loss by step, mean over seeds (seed standard deviation):")
    marks = sorted(int(k) for k in by["real"][0]["evals"])
    print("   " + f"{'arm':<8}" + "".join(f"{f'step {m}':>18}" for m in marks) + f"{'train, last 50':>18}{'train, all steps':>18}")
    for arm in arms:
        cells = [np.array([r["evals"][str(m)] for r in by[arm]]) for m in marks] + [tail[arm], area[arm]]
        print("   " + f"{arm:<8}" + "".join(f"{v.mean():>10.4f} ({v.std(ddof=1):.4f})" for v in cells))
    print(f"\n   final val loss per seed ({', '.join(str(s) for s in seeds)}):")
    for arm in arms:
        print(f"   {arm:<8}" + "  ".join(f"{v:.4f}" for v in fin[arm]))

    def versus(a, b, what, v):
        d = v[a] - v[b]
        spread = v[b].std(ddof=1)
        se = d.std(ddof=1) / math.sqrt(len(d))
        print(f"   {what}: {a} - {b} = {d.mean():+.4f}   seed sd of {b} {spread:.4f}, of {a} {v[a].std(ddof=1):.4f}   "
              f"paired: sd of differences {d.std(ddof=1):.4f}, standard error {se:.4f}, t = {d.mean() / se:+.2f}")
        return abs(d.mean()), spread

    print()
    gaps = {}
    for other in ("sim", "sim_e4"):
        gaps[other] = versus("real", other, "final val loss", fin)
    versus("sim_b", "sim", "final val loss", fin)
    versus("sim_e4", "sim", "final val loss", fin)
    versus("real", "sim", "mean train loss over all steps", area)
    versus("real", "sim_e4", "mean train loss over all steps", area)
    versus("sim_b", "sim", "mean train loss over all steps", area)
    r0 = by["real"]
    print(f"\n   real path: clip switched to one pass at steps {[r['switches'][0][0] if r['switches'] else None for r in r0]}, "
          f"steps over the threshold in one-pass mode {[len(r['missed']) for r in r0]}, clipped steps {[r['clipped'] for r in r0]} "
          f"(simulated: {[r['clipped'] for r in by['sim']]}); grid rebuilds real {[r['regrids'] for r in r0]}, sim {[r['regrids'] for r in by['sim']]}")
    print(f"   seconds per run ({args.jobs} runs at a time, {args.threads} threads each): real {np.mean([r['seconds'] for r in r0]):.0f}, "
          f"sim {np.mean([r['seconds'] for r in by['sim']]):.0f}")
    if args.json:
        json.dump({"config": c, "steps": args.steps, "seeds": seeds, "runs": res}, open(args.json, "w"))
    first = np.mean([r["evals"]["0"] for r in res])
    for arm in arms:
        assert fin[arm].max() < first - 1.0, f"{arm} did not learn"
    for other, (gap, spread) in gaps.items():
        assert gap <= spread, (f"real vs {other}: final val loss differs by {gap:.4f}, more than the seed "
                               f"standard deviation {spread:.4f}")
    print(f"   real vs sim: |difference| {gaps['sim'][0]:.4f} <= seed sd {gaps['sim'][1]:.4f};  "
          f"real vs sim_e4: {gaps['sim_e4'][0]:.4f} <= {gaps['sim_e4'][1]:.4f}")

print(f"\n[{time.time() - T0:5.0f}s] all tests passed")
