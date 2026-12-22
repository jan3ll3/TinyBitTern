"""Tokens per second and where the time of one training step goes, compiled and uncompiled.

For each mode (eager, and torch.compile in the modes train.py offers) a fresh process measures:

  step        20 warmup steps, then the median of --steps whole steps (data, forward, backward, clip,
              optimizer), torch.cuda.synchronize() around each step. Tokens per second = tokens / median.
  phases      the same step with a synchronize at every phase boundary: data loading, forward, backward,
              gradient clip, optimizer step. Median per phase.
  head        forward + backward of the model without its output head and loss (loss = mean of the final
              norm output). Head and loss time = full forward + backward minus that.
  gemm floor  the three bf16 matrix multiplies of every BitLinear, and of the head, timed alone at this
              batch. A lower bound for the time the step spends in matrix multiplies, valid for compiled too.
  ops         eager only (--profile): torch.profiler over forward + backward in a child process with
              CUDA_LAUNCH_BLOCKING=1, so each operator's CPU time includes its kernel. Operators are
              grouped into matrix multiplies, attention, head and loss, and the rest (norm and quantizer
              arithmetic, casts, residual adds).

Modes real2 and real1 time tbt/real.py's RealTrainer (two or one backward passes per step; never compiled).
For them the phase split comes from timing wrappers put around the trainer's own pieces at run time, each
with a synchronize before and after: the forward pass, state.ternary(), the float weight rebuilt from the
codes (tbt.lean._eff_weight, in forward and in every backward), unpacking the saved codes, the packed update
of each ternary matrix, the embedding update, AdamW on the gains. Host synchronizations are counted by
wrapping Tensor.item, tolist, __bool__, __float__ and __int__. No file of the project is edited.

Further real-path modes: real1_fopt (fused optimizer kernel only); real1_fast / real2_fast (fused kernel and
compiled lean layers: train_real.py --fast, one or two passes); real_lagged (real1_fast with the lagged clip:
train_real.py --fast --clip_passes lagged); real1_lean / real2_lean (compiled layers, no fused kernel: what
train_real.py runs with TBT_LEAN_FAST=1 and without --fast). The synchronize-wrapper split runs for real2 and
real1 only: the fast-path modes get the CUDA-event split, which leaves the functions the compiled layers call
alone. Reference mode default_chunked: the compiled reference with the head and cross-entropy computed in chunks
of --chunk tokens (tbt.lean.chunked_ce), to separate that saving from the low-bit state's. Stronger references
default_chunked_<options>, options joined by "_": 8bit (bitsandbytes AdamW8bit moments), oib (optimizer step inside
backward, no clip), ckpt (activation checkpointing per block); for example default_chunked_8bit_oib_ckpt. See
build_strong_reference.

  python benchmarks/stepprof.py --shape full --opt fp32 --modes eager,default --profile
  python benchmarks/stepprof.py --shape full --modes "default,real2,real1" --profile --chunk 1024
  python benchmarks/stepprof.py --device cpu --shape tiny --modes eager --steps 5 --warmup 2 --profile   # dry run
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memprof import (GIB, OUT, ROOT, SHAPES, BodyOnly, build_model, build_opts, compile_info,  # noqa: E402
                     forward_loss, busy_exit, gpu_lock, gpu_state, quiet)
from tbt.model import Config, TernaryLM  # noqa: E402  (memprof has put the project root on sys.path)


class RandomBatches:
    """Stand-in for train.Batches when a shape has no data set (the tiny CPU shape)."""

    def __init__(self, vocab, seq, batch, device):
        self.vocab, self.seq, self.batch, self.device = vocab, seq, batch, device

    def get(self, rng):
        x = torch.from_numpy(rng.integers(0, self.vocab, (self.batch, self.seq)).astype(np.int64))
        y = torch.from_numpy(rng.integers(0, self.vocab, (self.batch, self.seq)).astype(np.int64))
        return x.to(self.device), y.to(self.device)


def make_batches(shape, seq, batch, device):
    s = SHAPES[shape]
    path = None if s["data"] is None else ROOT / s["data"] / "train.bin"
    if path is None or not path.exists():
        return RandomBatches(s["vocab"], seq, batch, device), "random tokens"
    from train import Batches   # the training loop's own loader (memmap + pin_memory + non_blocking copy)
    return Batches(str(path), seq, batch, device), str(path.relative_to(ROOT))


def event_split(tr, step, n):
    """GPU time of the parts of a packed-path step from CUDA events, with NO extra synchronize: the events are queued
    with the work and read after the last step. head_forward is the chunked_ce call, which computes the head's
    forward AND both of its gradients (input and embedding: two of the head's three matrix multiplies) during the
    forward pass, so forward includes them too; the two update entries are the callbacks that run inside backward
    (norm bookkeeping + the packed update of one tensor); backward_rest is the step minus everything else (layer
    backward arithmetic, the head backward's scaling of the stashed gradients, clip, AdamW on the gains, host reads)."""
    import tbt.lean as lean_mod          # lean_forward looks chunked_ce up in its own module
    rec, ev = [], lambda: torch.cuda.Event(enable_timing=True)   # noqa: E731
    cpu = defaultdict(float)

    def wrap(obj, name, label):
        fn = getattr(obj, name)

        def w(*args, **kw):
            e0, e1 = ev(), ev()
            e0.record()
            t0 = time.perf_counter()
            out = fn(*args, **kw)
            cpu[label] += time.perf_counter() - t0      # host time to queue the work (no synchronize inside)
            e1.record()
            rec.append((label, e0, e1))
            return out
        setattr(obj, name, w)
        return fn

    old = [(tr, "_forward", wrap(tr, "_forward", "forward")), (tr, "_on_weight_grad", wrap(tr, "_on_weight_grad", "update_ternary")),
           (tr, "_on_embed_grad", wrap(tr, "_on_embed_grad", "update_embedding")), (lean_mod, "chunked_ce", wrap(lean_mod, "chunked_ce", "head_forward"))]
    host = []
    for _ in range(n):
        e0, e1 = ev(), ev()
        e0.record()
        t0 = time.perf_counter()
        step()
        host.append(time.perf_counter() - t0)
        e1.record()
        rec.append(("step", e0, e1))
    torch.cuda.synchronize()
    tot = defaultdict(float)
    cnt = defaultdict(int)
    for label, e0, e1 in rec:
        tot[label] += e0.elapsed_time(e1) / 1e3
        cnt[label] += 1
    for obj, name, fn in old:
        if obj is tr:
            delattr(tr, name)                 # back to the class's method
        else:
            setattr(obj, name, fn)
    per = {k: v / n for k, v in tot.items()}
    per["forward_without_head"] = per.get("forward", 0) - per.get("head_forward", 0)
    per["backward_rest"] = per["step"] - per.get("forward", 0) - per.get("update_ternary", 0) - per.get("update_embedding", 0)
    return {"per_step_s": per, "calls_per_step": {k: v / n for k, v in cnt.items()}, "host_step_s": statistics.median(host), "steps": n,
            "host_queue_s": {k: v / n for k, v in cpu.items()},
            "note": "head_forward = the head's forward and both of its gradients (chunked_ce computes them in forward); "
                    "backward_rest holds no head matrix multiply"}


def med(xs):
    xs = sorted(xs)
    return {"median": statistics.median(xs), "min": xs[0], "p10": xs[len(xs) // 10], "p90": xs[(9 * len(xs)) // 10],
            "n": len(xs)}


def gemm_floor(model, tokens, device, reps=15):
    """bf16 forward, input-gradient and weight-gradient products of every BitLinear, and of the head, alone."""
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    dt = torch.bfloat16
    shapes = defaultdict(int)
    for m in model.bitlinears():
        shapes[(m.in_features, m.out_features)] += 1

    def t3(n_in, n_out):
        x = torch.randn(tokens, n_in, device=device, dtype=dt)
        w = torch.randn(n_out, n_in, device=device, dtype=dt)
        dy = torch.randn(tokens, n_out, device=device, dtype=dt)
        out = []
        for fn in (lambda: F.linear(x, w), lambda: dy @ w, lambda: dy.t() @ x):
            ts = []
            for i in range(reps + 3):
                sync()
                t0 = time.perf_counter()
                fn()
                sync()
                if i >= 3:
                    ts.append(time.perf_counter() - t0)
            out.append(statistics.median(ts))
        return out

    body = [0.0, 0.0, 0.0]
    per = {}
    for (i, o), cnt in shapes.items():
        t = t3(i, o)
        per[f"{i}->{o} x{cnt}"] = [round(v * 1e3, 4) for v in t]
        body = [b + cnt * v for b, v in zip(body, t)]
    head = t3(model.cfg.d_model, model.cfg.vocab_size)
    return {"body_ms": [round(v * 1e3, 3) for v in body], "head_ms": [round(v * 1e3, 3) for v in head],
            "per_layer_ms": per, "order": ["forward", "input gradient", "weight gradient"]}


_HEAD_OPS = {"log_softmax", "_log_softmax", "nll_loss", "nll_loss_nd", "nll_loss_forward", "cross_entropy_loss",
             "_log_softmax_backward_data", "nll_loss_backward"}
_MM_OPS = {"mm", "addmm", "matmul", "bmm", "baddbmm", "linear"}


def weight_numels(shape):
    """numel of every ternary matrix (also padded to blocks of 128), and of the embedding."""
    s = SHAPES[shape]
    d, f = s["d_model"], s["ffn_dim"]
    w = {3 * d * d, d * d, 2 * f * d, f * d}
    w |= {-(-n // 128) * 128 for n in w}
    e = s["vocab"] * d
    return w, {e, -(-e // 128) * 128}


def categorize(name, shapes, vocab, wsizes=(), esizes=()):
    n = name.replace("aten::", "")
    shapes = [s for s in (shapes or []) if s]
    numels = set()
    for sh in shapes:
        k = 1
        for v in sh:
            k *= v
        numels.add(k)
    if n in _MM_OPS:
        return "head and loss" if any(vocab in s for s in shapes) else "matrix multiplies (body)"
    if n in _HEAD_OPS:
        return "head and loss"
    if numels & set(esizes):
        return "embedding-sized arithmetic"
    if any(vocab in s for s in shapes):
        return "head and loss"
    if numels & set(wsizes):
        return "weight-sized arithmetic"
    if "scaled_dot_product" in n or any(len(s) >= 4 for s in shapes):
        return "attention (kernel, rotary, head split)"
    if n.startswith("embedding"):
        return "embedding"
    return "norm, quantizer, casts, residual"


def op_profile(one, device, vocab, steps, wsizes=(), esizes=()):
    """Self time per operator over `one()` (forward + backward for train.py's path, a whole step for the real
    path). With CUDA_LAUNCH_BLOCKING=1 the CPU self time of an operator includes its kernel."""
    from torch.profiler import ProfilerActivity, profile
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)

    for _ in range(3):
        one()
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        one()
    sync()
    plain = (time.perf_counter() - t0) / steps
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        t0 = time.perf_counter()
        for _ in range(steps):
            one()
        sync()
        profiled = (time.perf_counter() - t0) / steps
    cat, ops = defaultdict(float), defaultdict(float)
    for e in prof.events():
        t = e.self_cpu_time_total / 1e6 / steps
        if t <= 0 or not e.name.startswith("aten::"):
            continue
        c = categorize(e.name, e.input_shapes, vocab, wsizes, esizes)
        cat[c] += t
        ops[f"{c} | {e.name}"] += t
    tot = sum(cat.values())
    return {"blocking": os.environ.get("CUDA_LAUNCH_BLOCKING") == "1", "steps": steps,
            "fwd_bwd_s_unprofiled_here": plain, "fwd_bwd_s_profiled": profiled, "aten_self_s": tot,
            "share": {k: v / tot for k, v in sorted(cat.items(), key=lambda kv: -kv[1])},
            "seconds": dict(cat),
            "top_ops": [{"op": k, "s": v, "share": v / tot} for k, v in sorted(ops.items(), key=lambda kv: -kv[1])[:25]]}


def run_real(a, res):
    """Modes real2 / real1 / profile_real2 / profile_real1."""
    import tbt.lean as lean
    from tbt.packed_opt import PackedFP16State, PackedTernaryState
    from tbt.real import RealTrainer
    device = a.device
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    s = SHAPES[a.shape]
    batch, seq = a.batch or s["batch"], a.seq or s["seq"]
    tokens = batch * seq
    # Fast-path modes (added 2026-12-05): real1_fopt = fused optimizer kernel; real1_fast / real2_fast = that plus the
    # compiled lean layers, one or two backward passes; real_lagged = real1_fast with the lagged clip.
    # Audit modes (added 2026-12-09): real1_lean / real2_lean = compiled layers without the fused optimizer kernel,
    # which is what train_real.py runs with TBT_LEAN_FAST=1 and without --fast.
    fast_layers = "fast" in a.mode or "lagged" in a.mode or "lean" in a.mode
    fast_opt = "fast" in a.mode or "lagged" in a.mode or "fopt" in a.mode
    passes = "two" if a.mode.replace("profile_", "").startswith("real2") else "one"
    res.update(chunk=a.chunk, clip_passes=passes, fast_layers=fast_layers, fast_opt=fast_opt, lagged_clip="lagged" in a.mode,
               block_recompute=bool(lean._CFG["recompute"]))   # TBT_LEAN_RECOMPUTE=1: blocks keep only their input
    if fast_layers:
        lean.configure(fast=True)
    if "lagged" in a.mode:
        from tbt.real import LaggedClipTrainer as RealTrainer  # noqa: F811  (train_real.py --clip_passes lagged)
    cfg = Config(vocab_size=s["vocab"], seq_len=seq, d_model=s["d_model"], n_layers=s["n_layers"],
                 n_heads=s["n_heads"], ffn_dim=s["ffn_dim"], quant="ternary", act_bits=a.act_bits)
    tr = RealTrainer(TernaryLM(cfg), device=device, seed=0, clip_passes=passes, chunk=a.chunk)
    if fast_opt:
        for e in tr.layers:
            e.state.fast = True
        tr.emb.fast = True
    res["stored_bytes"] = int(tr.stored_bytes()["total"])
    data, res["data"] = make_batches(a.shape, seq, batch, device)
    rng = np.random.default_rng(0)
    lr, wd = 1e-3, 0.1

    if a.mode.startswith("profile"):
        x, y = data.get(rng)
        w, e = weight_numels(a.shape)
        res["ops"] = op_profile(lambda: tr.step(x, y, lr, wd), device, s["vocab"], a.profile_steps, w, e)
        res["ok"] = True
        return res

    def step():
        x, y = data.get(rng)
        return tr.step(x, y, lr, wd)

    sync()
    first = []
    for _ in range(2):
        t0 = time.perf_counter()
        out = step()
        sync()
        first.append(time.perf_counter() - t0)
    res["first_steps_s"] = [round(v, 2) for v in first]
    res["loss_after_2_steps"] = float(out["loss"])
    res["passes"] = out["passes"]
    for _ in range(max(0, a.warmup - 2)):
        step()
    sync()
    if cuda:
        # cold start = process start through compilation, first-call verification and warm-up (nothing reset before here)
        res["cold_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
        res["cold_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        res["rest_alloc_before_gc_gib"] = torch.cuda.memory_allocated() / GIB
        import gc
        gc.collect()                      # compile-time and first-call verification garbage sits in reference cycles
        res["rest_alloc_gib"] = torch.cuda.memory_allocated() / GIB
        torch.cuda.reset_peak_memory_stats()
    whole = []
    for _ in range(a.steps):
        sync()
        t0 = time.perf_counter()
        step()
        sync()
        whole.append(time.perf_counter() - t0)
    res["step_s"] = med(whole)
    res["tok_per_s"] = tokens / res["step_s"]["median"]
    res["tok_per_s_p10_p90"] = [tokens / res["step_s"]["p90"], tokens / res["step_s"]["p10"]]
    if cuda:
        res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
        res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
    res["regrids"] = int(tr.regrids)
    res["steps_done"] = int(tr.steps_done)
    res["loss_last"] = float(step()["loss"])
    if fast_layers:
        info = lean.fast_info()
        res["fast_compiled"] = len(info["compiled"])
        res["fast_failed"] = {str(k): str(v)[:200] for k, v in info["failed"].items()}
        res["fast_checks_worst"] = max((float(v[1]) for v in info["checks"].values()), default=0.0)
    if cuda and not a.mode.startswith("profile"):
        res["events"] = event_split(tr, step, a.event_steps)
    if fast_opt or fast_layers or a.no_instr:
        # the synchronize wrappers below are written for the plain path: swapping the module globals that the compiled
        # lean layers read (_eff_weight, unpack_nibbles, pack_nibbles) would recompile them with the wrappers inside
        res["instr_skipped"] = "no_instr" if a.no_instr else "fast path (compiled layers or fused kernel): see events"
        res["ok"] = True
        return res

    # ---- instrumented pass: timing wrappers with a synchronize on both sides ----
    acc, cnt, in_fwd = defaultdict(float), defaultdict(int), [False]

    def timed(key, fn, flag=False):
        def w(*args, **kw):
            k = key if isinstance(key, str) else key()
            sync()
            t0 = time.perf_counter()
            if flag:
                in_fwd[0] = True
            try:
                return fn(*args, **kw)
            finally:
                sync()
                if flag:
                    in_fwd[0] = False
                acc[k] += time.perf_counter() - t0
                cnt[k] += 1
        return w

    def counted(key, fn):
        def w(*args, **kw):
            cnt[key] += 1
            return fn(*args, **kw)
        return w

    saved = [(tr, "_forward", tr._forward), (PackedTernaryState, "ternary", PackedTernaryState.ternary),
             (PackedTernaryState, "step", PackedTernaryState.step), (PackedFP16State, "step", PackedFP16State.step),
             (lean, "_eff_weight", lean._eff_weight), (lean, "unpack_nibbles", lean.unpack_nibbles),
             (lean, "pack_nibbles", lean.pack_nibbles), (tr.opt, "step", tr.opt.step)]
    sync_names = ["item", "tolist", "__bool__", "__float__", "__int__"]
    saved += [(torch.Tensor, n, getattr(torch.Tensor, n)) for n in sync_names]
    tr._forward = timed("forward (whole)", tr._forward, flag=True)
    PackedTernaryState.ternary = timed("state.ternary()", PackedTernaryState.ternary)
    PackedTernaryState.step = timed("packed update, ternary matrices", PackedTernaryState.step)
    PackedFP16State.step = timed("embedding update", PackedFP16State.step)
    lean._eff_weight = timed(lambda: "float weight from codes, forward" if in_fwd[0] else "float weight from codes, backward",
                             lean._eff_weight)
    lean.unpack_nibbles = timed("unpack saved codes", lean.unpack_nibbles)
    lean.pack_nibbles = timed("pack codes", lean.pack_nibbles)
    tr.opt.step = timed("AdamW on gains", tr.opt.step)
    for n in sync_names:
        setattr(torch.Tensor, n, counted("host reads: " + n, getattr(torch.Tensor, n)))
    try:
        n_instr = max(3, min(20, a.steps))
        tot, dat = [], []
        for _ in range(n_instr):
            sync()
            t0 = time.perf_counter()
            x, y = data.get(rng)
            sync()
            t1 = time.perf_counter()
            tr.step(x, y, lr, wd)
            sync()
            tot.append(time.perf_counter() - t0)
            dat.append(t1 - t0)
    finally:
        for obj, name, orig in saved:
            setattr(obj, name, orig)
    res["instr"] = {"steps": n_instr, "step_s": statistics.median(tot), "data_s": statistics.median(dat),
                    "per_step_s": {k: v / n_instr for k, v in sorted(acc.items(), key=lambda kv: -kv[1])},
                    "calls_per_step": {k: v / n_instr for k, v in sorted(cnt.items())}}

    # the bf16 cast of the float weight happens inline next to _eff_weight; time it alone, per layer
    cast = 0.0
    for e in tr.layers:
        w32 = e.state.ternary().float() * e.state.scale()
        ts = []
        for i in range(8):
            sync()
            t0 = time.perf_counter()
            w32.to(torch.bfloat16)
            sync()
            if i >= 3:
                ts.append(time.perf_counter() - t0)
        cast += statistics.median(ts)
        del w32
    res["instr"]["weight_bf16_cast_alone_s_per_use"] = cast
    res["instr"]["weight_uses_per_step"] = 1 + (2 if passes == "two" else 1)
    res["ok"] = True
    return res


def run_mode(a):
    device = a.device
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    s = SHAPES[a.shape]
    batch, seq = a.batch or s["batch"], a.seq or s["seq"]
    tokens = batch * seq
    res = {"shape": a.shape, "opt": a.opt, "mode": a.mode, "batch": batch, "seq": seq, "tokens": tokens,
           "device": device, "torch": torch.__version__}
    torch.manual_seed(0)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        if "real" in a.mode:
            res["opt"] = "packed"
            return run_real(a, res)
        model = build_model(a.shape, device, a.act_bits, seq)
        opts = build_opts(model, a.opt, device, lr=1e-3)
        data, res["data"] = make_batches(a.shape, seq, batch, device)
        rng = np.random.default_rng(0)
        params = list(model.parameters())

        if a.mode == "profile":
            x, y = data.get(rng)

            def one():
                loss = forward_loss(model, x, y, device)
                loss.backward()
                for p in model.parameters():
                    p.grad = None

            w, e = weight_numels(a.shape)
            res["ops"] = op_profile(one, device, s["vocab"], a.profile_steps, w, e)
            res["ok"] = True
            return res

        oib = {}                                   # set by the "oib" reference: the optimizer steps inside backward
        if a.mode == "eager":
            fwd, body = model, BodyOnly(model)
        else:
            mode = None if a.mode.startswith("default") else a.mode
            fwd, body = torch.compile(model, mode=mode), torch.compile(BodyOnly(model), mode=mode)
            if a.mode == "default_chunked":
                # Audit reference (added 2026-12-09): the same compiled reference (fp32 latents, fp32 AdamW, exact
                # clip), but the head and cross-entropy go through tbt.lean.chunked_ce (chunks of --chunk tokens,
                # compiled chunk core) instead of building the full [tokens, vocab] logits. It separates the saving
                # of the chunked head, which any trainer can use, from that of the low-bit state.
                from tbt.lean import chunked_ce

                class _Hidden(torch.nn.Module):
                    def __init__(self, m):
                        super().__init__()
                        self.m = m

                    def forward(self, idx):
                        m = self.m
                        t = idx.shape[1]
                        h = m.embed(idx)
                        cos, sin = m.rope_cos[:t], m.rope_sin[:t]
                        for blk in m.blocks:
                            h = blk(h, cos, sin)
                        return m.norm(h)

                hid = torch.compile(_Hidden(model))

                def fwd(idx, targets):
                    return None, chunked_ce(hid(idx), model.embed.weight, targets, a.chunk, fast=True)
            elif a.mode.startswith("default_chunked_"):
                fwd, opts, oib = build_strong_reference(a, model, opts, device, res)

        def step(marks=None):
            t = [time.perf_counter()]

            def mark():
                if marks is not None:
                    sync()
                    t.append(time.perf_counter())

            x, y = data.get(rng)
            mark()
            loss = forward_loss(fwd, x, y, device)
            mark()
            loss.backward()                        # with "oib" every parameter is updated in here
            mark()
            if not oib:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
            mark()
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            mark()
            if marks is not None:
                marks.append([b - a_ for a_, b in zip(t, t[1:])])
            return loss

        # first steps: compilation of forward and backward happens here
        sync()
        first = []
        for _ in range(2):
            t0 = time.perf_counter()
            res["loss_after_2_steps"] = float(step())    # no reference kept: a held loss pins tensors of its graph
            sync()
            first.append(time.perf_counter() - t0)
        res["first_steps_s"] = [round(v, 2) for v in first]
        for _ in range(max(0, a.warmup - 2)):
            step()
        sync()
        if cuda:
            res["cold_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
            res["cold_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
            res["rest_alloc_before_gc_gib"] = torch.cuda.memory_allocated() / GIB
            import gc
            gc.collect()                  # same treatment as the packed path: steady-state peaks start here
            res["rest_alloc_gib"] = torch.cuda.memory_allocated() / GIB
            torch.cuda.reset_peak_memory_stats()

        whole = []
        for _ in range(a.steps):
            sync()
            t0 = time.perf_counter()
            step()
            sync()
            whole.append(time.perf_counter() - t0)
        res["step_s"] = med(whole)
        res["tok_per_s"] = tokens / res["step_s"]["median"]
        res["tok_per_s_p10_p90"] = [tokens / res["step_s"]["p90"], tokens / res["step_s"]["p10"]]

        marks = []
        for _ in range(a.steps):
            sync()
            step(marks)
        names = ["data", "forward", "backward", "clip", "optimizer"]
        res["phase_s"] = {n: statistics.median(m[i] for m in marks) for i, n in enumerate(names)}
        res["phase_sum_s"] = statistics.median(sum(m) for m in marks)
        if cuda:
            res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
            res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB

        # head and loss by ablation: forward + backward with and without the head
        x, y = data.get(rng)

        oib["paused"] = True                       # the ablation below times forward + backward without updates

        def fb(f):
            sync()
            t0 = time.perf_counter()
            l_ = forward_loss(f, x, y, device)
            sync()
            t1 = time.perf_counter()
            l_.backward()
            sync()
            t2 = time.perf_counter()
            del l_
            for p in params:
                p.grad = None
            return t1 - t0, t2 - t1

        for name, f in (("full", fwd), ("body", body)):
            for _ in range(max(3, a.warmup // 2)):
                fb(f)
            ts = [fb(f) for _ in range(a.steps)]
            res[f"fwd_bwd_{name}_s"] = [statistics.median(t[0] for t in ts), statistics.median(t[1] for t in ts)]
        res["head_and_loss_s"] = [res["fwd_bwd_full_s"][i] - res["fwd_bwd_body_s"][i] for i in range(2)]

        if a.mode == "eager":
            res["gemm_floor"] = gemm_floor(model, tokens, device)
        else:
            res["compile"] = compile_info()
        res["ok"] = True
    except Exception as e:  # a failed compile is a result, not a crash
        import traceback
        res.update(ok=False, error=f"{type(e).__name__}: {str(e)[:1500]}", trace=traceback.format_exc()[-2500:])
    return res


def build_strong_reference(a, model, opts, device, res):
    """Reference modes "default_chunked_<options>" (added 2026-12-09, after the claims audit): the compiled reference
    with the chunked head of "default_chunked", plus standard memory savings any fp32-latent trainer can use, so the
    packed path is compared against the strongest conventional setup, not only against plain AdamW. Options, joined
    by "_" in any order:

      8bit  AdamW with 8-bit blockwise moments (bitsandbytes AdamW8bit; tensors under 4,096 elements keep 32-bit
            moments, its default). The latent weights stay fp32. Needs bitsandbytes, which is not a dependency.
      oib   optimizer step inside backward (PyTorch's register_post_accumulate_grad_hook pattern, one optimizer per
            parameter): each gradient is applied and freed as soon as it is complete, so no full gradient set is
            held. No gradient clipping (an exact clip would need a second backward pass, as in LOMO).
      ckpt  activation checkpointing of every block (torch.utils.checkpoint, non-reentrant).

    Every block is compiled on its own (so its gradients appear block by block for "oib"); embedding, final norm
    and the chunked head run as in "default_chunked", which compiles the whole body at once: a difference against
    "default_chunked" therefore mixes the options' cost with that of compiling per block. Measured on the GPU on 2026-12-09: oib and ckpt at 53M and 490M, 8bit (bitsandbytes 0.50.2) at 53M, 490M and 1.09B. Returns (fwd, optimizers stepped after backward, oib state)."""
    from torch.utils.checkpoint import checkpoint

    from tbt.lean import chunked_ce

    assert a.opt == "fp32", "the default_chunked_* references are fp32 AdamW references (--opt fp32)"

    flags = set(a.mode[len("default_chunked_"):].split("_"))
    unknown = flags - {"8bit", "oib", "ckpt"}
    assert not unknown, f"unknown reference options {sorted(unknown)} in mode {a.mode}"
    res["reference_options"] = sorted(flags)
    res["clip"] = "none" if "oib" in flags else "global 1.0"
    blocks = [torch.compile(b) for b in model.blocks]

    def fwd(idx, targets):
        t = idx.shape[1]
        h = model.embed(idx)
        cos, sin = model.rope_cos[:t], model.rope_sin[:t]
        for blk in blocks:
            h = checkpoint(blk, h, cos, sin, use_reentrant=False) if "ckpt" in flags else blk(h, cos, sin)
        return None, chunked_ce(model.norm(h), model.embed.weight, targets, a.chunk, fast=True)

    def make_opt(groups):
        if "8bit" in flags:
            try:
                import bitsandbytes as bnb
            except ImportError as e:
                raise RuntimeError("reference option 8bit needs bitsandbytes (pip install bitsandbytes)") from e
            res["bitsandbytes"] = bnb.__version__
            return bnb.optim.AdamW8bit(groups, lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
        return torch.optim.AdamW(groups, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda")

    # same hyperparameters and decay groups as memprof.build_opts (train.py's)
    old = opts[0]
    groups = [{"params": g["params"], "weight_decay": g["weight_decay"]} for g in old.param_groups]
    del opts[:], old
    if "oib" not in flags:
        return fwd, [make_opt(groups)], {}

    state = {"on": True, "paused": False}
    per_param = {}
    for g in groups:
        for p in g["params"]:
            per_param[p] = make_opt([{"params": [p], "weight_decay": g["weight_decay"]}])

    def hook(p):
        if state["paused"]:
            p.grad = None
            return
        o = per_param[p]
        o.step()
        o.zero_grad(set_to_none=True)

    for p in per_param:
        p.register_post_accumulate_grad_hook(hook)
    return fwd, [], state


def child(a, mode, env=None):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--shape", getattr(a, "base_shape", a.shape), "--opt", a.opt, "--device", a.device,
           "--steps", str(a.steps), "--warmup", str(a.warmup), "--act_bits", str(a.act_bits),
           "--profile_steps", str(a.profile_steps), "--chunk", str(a.chunk), "--child", mode]
    if a.dims:
        cmd += ["--dims", a.dims]
    if a.no_instr:
        cmd += ["--no_instr"]
    cmd += ["--event_steps", str(a.event_steps)]
    if a.batch:
        cmd += ["--batch", str(a.batch)]
    if a.seq:
        cmd += ["--seq", str(a.seq)]
    e = dict(os.environ, TBT_GPU_LOCK_HELD="1", **(env or {}))
    e["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / "runs" / "_cc_bench" / f"{a.shape}_{a.dims.replace(',', 'x')}_{mode}")  # one compile cache per job
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=e)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            r["wall_s"] = round(time.time() - t0, 1)
            return r
    return {"ok": False, "mode": mode, "error": "process died: " + (p.stderr or p.stdout)[-1500:]}


def show(r):
    if not r.get("ok"):
        print(f"   {r.get('mode'):<28} FAILED: {r.get('error', '')[:600]}")
        return
    if r["mode"].startswith("profile"):
        o = r["ops"]
        what = "forward + backward, eager" if r["mode"] == "profile" else f"whole step, {r['mode'][8:]}"
        print(f"   operator profile ({what}, launch blocking {o['blocking']}): "
              f"{o['fwd_bwd_s_profiled'] * 1e3:.1f} ms profiled, {o['fwd_bwd_s_unprofiled_here'] * 1e3:.1f} ms unprofiled "
              f"in the same process, {o['aten_self_s'] * 1e3:.1f} ms inside operators")
        for k, v in o["share"].items():
            print(f"     {k:<42}{100 * v:6.1f}%  {o['seconds'][k] * 1e3:8.2f} ms")
        return
    ms = lambda v: f"{v * 1e3:8.2f} ms"  # noqa: E731
    st = r["step_s"]
    print(f"   {r['mode']:<28} {r['tok_per_s'] / 1e3:8.1f}k tok/s   step {ms(st['median'])} (min {ms(st['min'])}, "
          f"p10-p90 {st['p10'] * 1e3:.2f}-{st['p90'] * 1e3:.2f})   first two steps {r['first_steps_s']} s")
    if "instr" in r:
        i = r["instr"]
        print(f"     {r['passes']} backward pass(es), head chunk {r['chunk']}; peak {r.get('peak_alloc_gib', 0):.2f} GiB allocated, "
              f"{r.get('peak_reserved_gib', 0):.2f} reserved, {r.get('rest_alloc_gib', 0):.3f} at rest")
        print(f"     instrumented step {i['step_s'] * 1e3:.1f} ms (data {i['data_s'] * 1e3:.2f} ms); per step:")
        for k, v in i["per_step_s"].items():
            print(f"       {k:<40}{v * 1e3:9.2f} ms  ({i['calls_per_step'].get(k, 0):.0f} calls)")
        print(f"       bf16 cast of all float weights, timed alone: {i['weight_bf16_cast_alone_s_per_use'] * 1e3:.2f} ms per use, "
              f"{i['weight_uses_per_step']} uses per step")
        print("       " + ", ".join(f"{k} {v:.1f}" for k, v in i["calls_per_step"].items() if k.startswith("host reads")) + " per step")
        return
    if "events" in r:
        e = r["events"]["per_step_s"]
        print("     GPU time per step from events (no extra synchronize): " + ", ".join(
            f"{k} {e.get(k, 0) * 1e3:.1f} ms" for k in ("step", "forward_without_head", "head_forward", "update_ternary", "update_embedding", "backward_rest")))
        print("     (head_forward = the head's forward and both of its gradients, which chunked_ce computes in forward)")
        hq = r["events"].get("host_queue_s", {})
        print(f"     host time to queue the forward {hq.get('forward', 0) * 1e3:.1f} ms (GPU time of it {e.get('forward', 0) * 1e3:.1f} ms); "
              f"of which head {hq.get('head_forward', 0) * 1e3:.1f} ms")
    if "phase_sum_s" not in r:           # a fast-path mode of the packed trainer: plain timing only
        print(f"     {r.get('passes')} backward pass(es); peak {r.get('peak_alloc_gib', 0):.2f} GiB allocated, {r.get('peak_reserved_gib', 0):.2f} "
              f"reserved; regrids {r.get('regrids')} in {r.get('steps_done')} steps; compiled lean functions {r.get('fast_compiled', 0)}, "
              f"fell back {len(r.get('fast_failed', {}))}; loss {r.get('loss_last', 0):.3f}")
        return
    tot = r["phase_sum_s"]
    print("     phases: " + ", ".join(f"{k} {v * 1e3:.2f} ms ({100 * v / tot:.0f}%)" for k, v in r["phase_s"].items()))
    f, b, h = r["fwd_bwd_full_s"], r["fwd_bwd_body_s"], r["head_and_loss_s"]
    print(f"     forward/backward: full {f[0] * 1e3:.2f}/{f[1] * 1e3:.2f} ms, without head {b[0] * 1e3:.2f}/{b[1] * 1e3:.2f} ms "
          f"-> head and loss {h[0] * 1e3:.2f}/{h[1] * 1e3:.2f} ms = {100 * sum(h) / sum(f):.0f}% of forward + backward")
    if "peak_alloc_gib" in r:
        print(f"     peak memory during timing: {r['peak_alloc_gib']:.2f} GiB allocated, {r['peak_reserved_gib']:.2f} reserved")
    if "gemm_floor" in r:
        g = r["gemm_floor"]
        print(f"     bf16 matrix multiplies alone (forward, input gradient, weight gradient): body {g['body_ms']} ms, "
              f"head {g['head_ms']} ms; body total {sum(g['body_ms']):.2f} ms, head total {sum(g['head_ms']):.2f} ms")
    if "compile" in r:
        print(f"     torch.compile: {r['compile']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="full", choices=sorted(SHAPES))
    ap.add_argument("--opt", default="fp32", choices=["fp32", "lowbit"])
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--seq", type=int, default=0)
    ap.add_argument("--act_bits", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--modes", default="eager,default",
                    help="comma list of: eager, default, reduce-overhead, max-autotune-no-cudagraphs (train.py's path), "
                         "default_chunked (the compiled reference with a chunked head), default_chunked_<8bit|oib|ckpt joined by _> "
                         "(stronger references), real2, real1 (the real path "
                         "with two or one backward passes), real1_fopt, real1_fast, real2_fast, real_lagged, "
                         "real1_lean, real2_lean (see above)")
    ap.add_argument("--chunk", type=int, default=1024,
                    help="real path and default_chunked: tokens per chunk of the output head")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--profile", action="store_true", help="add the eager operator profile")
    ap.add_argument("--profile_steps", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="time although the GPU is not quiet (marked in the output)")
    ap.add_argument("--idle_mib", type=float, default=1024.0,
                    help="GPU memory in use by other processes that still counts as quiet (the Windows desktop "
                         "alone can hold more than 1 GiB); recorded in the output")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dims", default="", help="d_model,n_layers,n_heads,ffn_dim[,vocab]: a shape outside the table "
                                               "(GPT-2 vocabulary and data_ts unless a vocabulary is given)")
    ap.add_argument("--repeats", type=int, default=1, help="run every mode this many times, each in a fresh process")
    ap.add_argument("--no_instr", action="store_true", help="real modes: skip the instrumented pass")
    ap.add_argument("--event_steps", type=int, default=20, help="real modes: steps of the CUDA-event split")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.dims:
        v = [int(t) for t in a.dims.split(",")]
        vocab = v[4] if len(v) > 4 else 50304
        base = SHAPES[a.shape]
        SHAPES["custom"] = dict(vocab=vocab, d_model=v[0], n_layers=v[1], n_heads=v[2], ffn_dim=v[3], seq=base["seq"],
                                batch=base["batch"], data="data_ts" if vocab == 50304 else None)
        a.base_shape, a.shape = a.shape, "custom"

    if a.child:
        a.mode = a.child
        r = run_mode(a)
        if a.device == "cuda" and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            r["device_used_gib_end"] = (total - free) / GIB      # whole GPU, incl. CUDA context, other programs, allocator cache
            r["reserved_gib_end"] = torch.cuda.memory_reserved() / GIB
        print("RESULT " + json.dumps(r))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    cuda = a.device == "cuda"
    before = gpu_state() if cuda else {}
    if cuda and not quiet(before, max_mib=a.idle_mib) and not a.force:
        busy_exit(f"GPU is not quiet ({before}); not timing. --force runs anyway and marks the output.")
    s = SHAPES[a.shape]
    out = {"shape": a.shape, "opt": a.opt, "batch": a.batch or s["batch"], "seq": a.seq or s["seq"],
           "gpu_before": before, "idle_mib": a.idle_mib, "quiet_before": quiet(before, max_mib=a.idle_mib) if cuda else None, "runs": []}
    print(f"== {a.shape} | {a.opt} | batch {out['batch']} x seq {out['seq']} = {out['batch'] * out['seq']:,} tokens | {a.device}")
    with gpu_lock("P1 stepprof", a.device):
        for mode in [m for m in a.modes.split(",") if m] * a.repeats:
            r = child(a, mode)
            if cuda:
                time.sleep(4)  # nvidia-smi averages over about a second; let the child's load drain first
            r["gpu_after"] = gpu_state(2) if cuda else {}
            out["runs"].append(r)
            show(r)
        if a.profile:
            modes = a.modes.split(",")
            profs = (["profile"] if "eager" in modes else []) + \
                    [f"profile_{m}" for m in modes if m.startswith("real")]
            for pm in profs:
                r = child(a, pm, {"CUDA_LAUNCH_BLOCKING": "1"})
                out["runs"].append(r)
                show(r)
    summary = {}
    for r in out["runs"]:
        if r.get("ok") and "tok_per_s" in r:
            summary.setdefault(r["mode"], []).append(r)
    out["summary"] = {m: {"tok_per_s_median": statistics.median(x["tok_per_s"] for x in rs),
                          "tok_per_s_range": [min(x["tok_per_s"] for x in rs), max(x["tok_per_s"] for x in rs)],
                          "peak_alloc_gib": max(x.get("peak_alloc_gib", 0) for x in rs),
                          "peak_reserved_gib": max(x.get("peak_reserved_gib", 0) for x in rs), "runs": len(rs)}
                      for m, rs in summary.items()}
    for m, rs in summary.items():
        out["summary"][m].update(cold_peak_alloc_gib=max(x.get("cold_peak_alloc_gib", 0) for x in rs),
                                 cold_peak_reserved_gib=max(x.get("cold_peak_reserved_gib", 0) for x in rs),
                                 device_used_gib_end=max(x.get("device_used_gib_end", 0) for x in rs))
    print("   summary (median of fresh processes):")
    for m, v in out["summary"].items():
        print(f"     {m:<14} {v['tok_per_s_median'] / 1e3:8.1f}k tok/s (range {v['tok_per_s_range'][0] / 1e3:.1f}-{v['tok_per_s_range'][1] / 1e3:.1f}, "
              f"{v['runs']} runs)   steady peak {v['peak_alloc_gib']:.2f} GiB allocated, {v['peak_reserved_gib']:.2f} reserved; "
              f"cold start {v['cold_peak_alloc_gib']:.2f} / {v['cold_peak_reserved_gib']:.2f}; whole GPU at the end {v['device_used_gib_end']:.2f}")
    name = f"step_{a.shape}{('_' + a.dims.replace(',', 'x')) if a.dims else ''}_{a.opt}_{a.device}{a.tag}"
    out["chunk"] = a.chunk
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(f"   -> {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
