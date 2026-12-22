"""Where one packed training step's time goes (CUDA), for a model and recipe as train_real.py runs them.

One process, one model, short runs:

  phases     compile + first calls (the warm-up steps), the cold first step, the steady steps (median, p10, p90 of
             --steps steps timed with CUDA events, a synchronize at the end of each step as train_real.py has),
             evaluation (--eval_batches batches) and a checkpoint save, each timed on its own.
  split      CUDA events around the forward (tbt.real's lean_forward), the backward (Tensor.backward: the input and
             weight gradients, the rebuild, the per-layer optimizer steps inside it) and the rest of the step
             (clip, embedding and gains updates, host reads).
  kernels    torch.profiler over --profile_steps steady steps: every GPU kernel's time, attributed to a component by
             its name, the operator that launched it, that operator's shapes (a matmul whose reduction runs over the
             step's tokens is a weight gradient; one with the vocabulary is the head) and the phase it ran in.
  overhead   kernel launches, host synchronizations (cudaStreamSynchronize, device-to-host copies, .item()),
             allocator calls (cudaMalloc / cudaFree) per step, and the GPU's idle share of the steady step (wall
             time not covered by any kernel: launch latency, host work, synchronizations).
  memory     peak allocated and reserved over the steady steps, and the device's total use (cudaMemGetInfo).

Switches come from the environment as in training (TBT_LEAN_INT_MM, TBT_LEAN_REBUILD, TBT_ACCUM_KERNELS) and from
the flags below; the JSON records what actually ran.

  python benchmarks/profile_step.py                      # 490M (d1280 x 20, FFN 3840), batch 8 x 512, A4, --fast
  python benchmarks/profile_step.py --batch 16 --accum 2 --accum_bits 8 --json out.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

import tbt.real as R                                  # noqa: E402
from tbt import lean                                  # noqa: E402
from tbt.model import Config, TernaryLM               # noqa: E402

# (component, test) in order; the first match wins. `k` kernel name, `op` launching operator, `ph` phase.
def classify(k, op, shapes, ph, tokens, vocab):
    kl = k.lower()
    if "_k_tern_mm" in k:
        return "integer matmul: rebuild in backward" if ph == "backward" else "integer matmul: forward"
    if "memcpy" in kl or "memset" in kl:
        return "memcpy / memset"
    if any(s in kl for s in ("flash", "fmha", "attention", "efficient_attention", "sdpa")) or "scaled_dot_product" in op:
        return "attention (SDPA)"
    if k.startswith("_k_ternary") or k.startswith("_k_fp16") or "packed_opt" in kl:
        return "optimizer: fused packed step"
    if k.startswith("_k_") and ("accum" in kl or "add_" in kl or "_k_add" in k or "_k_value" in k or "_k_norm" in k):
        return "gradient sums (fused)"
    gemm = any(s in kl for s in ("gemm", "cutlass", "xmma", "sm80_", "sm90_", "sm100", "sm120", "ampere", "cublas",
                                 "s16816", "s1688", "wmma", "hmma"))
    if gemm or op in ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul", "aten::linear", "aten::_int_mm"):
        dims = [d for s in shapes for d in (s or [])]
        if vocab in dims:
            return "head matmuls (logits, dh, d embedding)"
        if len(shapes) >= 2 and shapes[0] and shapes[1] and len(shapes[0]) == 2 and len(shapes[1]) == 2:
            (m, kk), (_, n) = shapes[0], shapes[1]
            if kk == tokens:
                return "weight-gradient matmul (dW)"
            if m == tokens:
                return "input-gradient matmul (dX)" if ph == "backward" else "float matmul: forward"
        return "other matmul"
    if "embedding" in op or "index_select" in op or "embedding" in kl or "_k_rows" in k:
        return "embedding lookup / gather"
    if any(s in kl for s in ("log_softmax", "logsumexp", "softmax", "nll", "cross_entropy", "_ce_")):
        return "cross-entropy"
    if k.startswith("triton_"):
        if any(s in kl for s in ("amax", "round", "clamp")):
            return "activation quantization (fused with norm where compiled)"
        if any(s in kl for s in ("rsqrt", "pow", "mean")):
            return "RMSNorm (and fused neighbours)"
        return "other compiled elementwise / reductions"
    if any(s in op for s in ("aten::abs", "aten::amax", "aten::round", "aten::clamp")):
        return "activation quantization (fused with norm where compiled)"
    if any(s in op for s in ("rsqrt", "aten::pow", "aten::mean")):
        return "RMSNorm (and fused neighbours)"
    if "norm" in op and ph == "post":
        return "clip / norms"
    return "other: " + (op or k)[:40]


def build(a, device):
    cfg = Config(vocab_size=a.vocab, seq_len=a.seq_len, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                 ffn_dim=a.ffn_dim, quant="ternary", act_bits=a.act_bits, tie_embeddings=True,
                 loop_start=a.loop_start, loop_end=a.loop_end, loop_iters=a.loop_iters)
    torch.manual_seed(0)
    lagged = a.clip_passes == "lagged"
    cls = R.LaggedClipTrainer if lagged else R.RealTrainer
    lean.configure(fast=a.fast, recompute=a.recompute)
    if a.rebuild is not None:
        lean.configure(rebuild=a.rebuild)
    if a.rebuild_blocks is not None:
        lean.configure(rebuild_blocks=a.rebuild_blocks)
    tr = cls(TernaryLM(cfg), device=device, seed=0, chunk=a.chunk, clip_passes="auto" if lagged else a.clip_passes,
             clip_patience=a.clip_patience, accum=a.accum, accum_bits=a.accum_bits, one_pass_clip=not a.two_pass_clip)
    if lagged:
        tr.lag, tr.exact_steps = 50, 3
    if a.fast:
        tr.set_fast(True)
    return tr, cfg


def batch(a, gen, device):
    def one(b):
        x = torch.randint(0, a.vocab, (b, a.seq_len), generator=gen)
        return x.to(device, non_blocking=True), torch.roll(x, -1, 1).to(device, non_blocking=True)
    if a.accum > 1:
        xs, ys = zip(*(one(a.batch) for _ in range(a.accum)))
        return list(xs), list(ys)
    return one(a.batch)


class Split:
    """CUDA events around forward and backward inside trainer.step (the trainer's own code is not edited)."""

    def __init__(self):
        self.on, self.marks, self.phase = False, [], "post"
        self._fwd, self._bwd = R.lean_forward, torch.Tensor.backward
        split = self

        def fwd(*args, **kw):
            if not split.on:
                return split._fwd(*args, **kw)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            split.phase = "forward"
            try:
                out = split._fwd(*args, **kw)
            finally:
                split.phase = "post"
            e1.record()
            split.marks.append(("forward", e0, e1))
            return out

        def bwd(t, *args, **kw):
            if not split.on:
                return split._bwd(t, *args, **kw)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            split.phase = "backward"
            try:
                out = split._bwd(t, *args, **kw)
            finally:
                split.phase = "post"
            e1.record()
            split.marks.append(("backward", e0, e1))
            return out
        R.lean_forward, torch.Tensor.backward = fwd, bwd

    def restore(self):
        R.lean_forward, torch.Tensor.backward = self._fwd, self._bwd


class Regions:
    """CUDA events around functions of the step, nested: a region's own time excludes the regions inside it. Autograd
    runs backward on its own thread, so the stack is per thread; each record notes the phase (forward / backward /
    post) the Split wrappers were in."""

    def __init__(self, split):
        import threading
        self.split, self.on, self.calls = split, False, 0
        self.local = threading.local()
        self.records = []                                # [name, phase, e0, e1, parent]
        self.patched = []

    def _wrap(self, fn, name):
        regions = self

        def w(*args, **kw):
            if not regions.on or torch.compiler.is_compiling():
                return fn(*args, **kw)
            stack = getattr(regions.local, "stack", None)
            if stack is None:
                stack = regions.local.stack = []
            e0 = torch.cuda.Event(enable_timing=True)
            e0.record()
            rec = [name, regions.split.phase, e0, None, stack[-1] if stack else None]
            regions.records.append(rec)
            regions.calls += 1
            stack.append(rec)
            try:
                return fn(*args, **kw)
            finally:
                stack.pop()
                e1 = torch.cuda.Event(enable_timing=True)
                e1.record()
                rec[3] = e1
        return w

    def patch(self, obj, attr, name, static=False):
        if not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)
        self.patched.append((obj, attr, obj.__dict__.get(attr, orig) if isinstance(obj, type) else orig))
        w = self._wrap(orig, name)
        setattr(obj, attr, staticmethod(w) if static else w)

    def install(self):
        import torch.nn.functional as F
        L, TK = lean, sys.modules["tbt.tern_kernels"]
        self.patch(L, "_fast_layer_forward", "layer forward: norm + activation quantization (compiled prep)")
        # not _layer_backward / _layer_forward: the compiled cores call them inside traced code
        self.patch(L, "_tern_linear", "integer matmul")
        self.patch(TK, "decode_ternary", "weight decode: codes to int8 ternary (per integer matmul)")
        orig = L._OutputRecipe.rebuild                  # one region per rebuild site
        per = {k: self._wrap(orig, f"rebuild from codes: {k or 'other'}") for k in (*L.REBUILD_SITES, None)}
        self.patched.append((L._OutputRecipe, "rebuild", orig))
        L._OutputRecipe.rebuild = lambda rec: per.get(getattr(rec, "site", None), per[None])(rec)
        self.patch(L, "_fast_layer_backward", "layer backward: dX + dW matmuls, norm/quant backward (compiled)")
        self.patch(R.RealTrainer, "_on_weight_grad", "weight update inside backward (optimizer, sums)")
        self.patch(R.RealTrainer, "_on_embed_grad", "embedding gradient: update or sum")
        self.patch(L._ChunkedCEFn, "forward", "output head + cross-entropy (logits, softmax, dh, d embedding)", static=True)
        self.patch(L._ChunkedCEFn, "backward", "output head backward (scaling)", static=True)
        self.patch(F, "scaled_dot_product_attention", "attention (SDPA)")
        self.patch(L._AttnRebuildFn, "backward", "attention backward (q, k, v rebuilt; SDPA again + its backward)", static=True)
        self.patch(L._SplitRopeFn, "forward", "rope + head split", static=True)
        self.patch(L._SplitRopeFn, "backward", "rope + head split", static=True)
        self.patch(L._LeanNormFn, "forward", "RMSNorm (standalone)", static=True)
        self.patch(L._LeanNormFn, "backward", "RMSNorm (standalone)", static=True)
        self.patch(L._RecomputeBlockFn, "backward", "block recompute (forward again)", static=True)
        self.patch(L._Relu2GateFn, "forward", "FFN gate", static=True)
        self.patch(L._Relu2GateFn, "backward", "FFN gate", static=True)
        self.patch(TK, "tern_matmul", "integer matmul")

    def uninstall(self):
        for obj, attr, orig in reversed(self.patched):
            setattr(obj, attr, orig)
        self.patched = []

    def exclusive(self):
        torch.cuda.synchronize()
        incl = {}
        for r in self.records:
            if r[3] is not None:
                try:
                    incl[id(r)] = r[2].elapsed_time(r[3])
                except ValueError:                        # not recorded (inside traced code): left out
                    r[3] = None
        own = defaultdict(float)
        for r in self.records:
            if r[3] is None:
                continue
            own[(r[0], r[1])] += incl[id(r)]
            if r[4] is not None:
                own[(r[4][0], r[4][1])] -= incl[id(r)]
        return dict(own)


class HostReads:
    """Counts reads of device values on the host (each one waits for the GPU)."""

    def __init__(self):
        self.on, self.count, self.kinds, self.saved = False, 0, defaultdict(int), []
        for name in ("item", "tolist", "__bool__", "__float__", "__int__"):
            orig = getattr(torch.Tensor, name)
            self.saved.append((name, orig))
            setattr(torch.Tensor, name, self._wrap(orig, name))

    def _wrap(self, orig, name):
        me = self

        def w(t, *args, **kw):
            if me.on and t.is_cuda:
                me.count += 1
                me.kinds[name] += 1
            return orig(t, *args, **kw)
        return w

    def uninstall(self):
        for name, orig in self.saved:
            setattr(torch.Tensor, name, orig)


def matmul_floor(tr, cfg, a, reps=10):
    """The step's matmuls timed alone at its shapes, bf16 on cuBLAS (and the forward integer kernel): a floor for
    the time they take inside the step, and the split of the layer backward into dX and dW."""
    from tbt import tern_kernels as TK
    T = a.batch * a.seq_len
    dev = "cuda"

    def t(fn):
        for _ in range(2):
            fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / reps

    out = defaultdict(float)
    shapes = defaultdict(int)
    for e in tr.layers:
        m = e.module
        shapes[(m.out_features, m.in_features)] += e.uses
    with torch.no_grad():
        for (O, K), uses in shapes.items():
            dy = torch.randn(T, O, device=dev, dtype=torch.bfloat16)
            w = torch.randn(O, K, device=dev, dtype=torch.bfloat16)
            x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
            out["dX matmuls (bf16)"] += uses * a.accum * t(lambda: dy @ w)
            out["dW matmuls (bf16)"] += uses * a.accum * t(lambda: dy.t() @ x)
            if TK.available(dev):
                q = torch.randint(-8, 8, (T, K), device=dev, dtype=torch.int8)
                j = torch.randint(-128, 128, (O, K), device=dev, dtype=torch.int8)
                s = torch.rand(T, 1, device=dev)
                zm1 = torch.tensor(40, dtype=torch.int8, device=dev)
                out["forward integer matmuls"] += uses * a.accum * t(lambda: TK.tern_matmul(q, j, s, 0.02, zm1))
            out["forward bf16 matmuls (if the integer path were off)"] += uses * a.accum * t(lambda: x @ w.t())
        V, d = cfg.vocab_size, cfg.d_model
        h = torch.randn(T, d, device=dev, dtype=torch.float16)
        E = torch.randn(V, d, device=dev, dtype=torch.float16)
        dl = torch.randn(T, V, device=dev, dtype=torch.float16)
        out["head matmuls (fp16: logits, dh, d embedding)"] = a.accum * (t(lambda: h @ E.t()) + t(lambda: dl @ E)
                                                                         + t(lambda: dl.t() @ h))
    return dict(out)


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=1280)
    ap.add_argument("--n_layers", type=int, default=20)
    ap.add_argument("--n_heads", type=int, default=20)
    ap.add_argument("--ffn_dim", type=int, default=3840)
    ap.add_argument("--vocab", type=int, default=49152)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--act_bits", type=int, default=4)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--loop_iters", type=int, default=1)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--accum_bits", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=1024, help="tokens per chunk of the output head")
    ap.add_argument("--clip_passes", default="auto", choices=["auto", "two", "one", "lagged"])
    ap.add_argument("--clip_patience", type=int, default=100)
    ap.add_argument("--two_pass_clip", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--rebuild", default=None, help="rebuild policy: full, none, or sites (attention,resid,ffn)")
    ap.add_argument("--rebuild_blocks", default=None, help="blocks the rebuild policy applies to, e.g. 0-9")
    ap.add_argument("--no_fast", dest="fast", action="store_false")
    ap.add_argument("--warmup", type=int, default=6, help="steps before timing (compilation, autotuning, first calls)")
    ap.add_argument("--steps", type=int, default=15, help="steady steps timed with CUDA events")
    ap.add_argument("--profile_steps", type=int, default=3)
    ap.add_argument("--eval_batches", type=int, default=4)
    ap.add_argument("--json", default="")
    ap.add_argument("--top", type=int, default=15, help="kernels listed by time")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    tokens = a.batch * a.seq_len
    tok_update = tokens * a.accum
    res = {"args": vars(a), "env": {k: v for k, v in os.environ.items() if k.startswith("TBT_")}}

    t0 = time.perf_counter()
    tr, cfg = build(a, dev)
    torch.cuda.synchronize()
    res["build_s"] = time.perf_counter() - t0
    gen = torch.Generator().manual_seed(0)
    lr, wd = 1e-4, 0.1                       # small: the weights barely move, so the timed steps stay comparable

    # compilation, autotuning and first calls; the first step on its own is the cold start
    t0 = time.perf_counter()
    for i in range(a.warmup):
        x, y = batch(a, gen, dev)
        ts = time.perf_counter()
        tr.step(x, y, lr, wd)
        torch.cuda.synchronize()
        if i == 0:
            res["cold_first_step_s"] = time.perf_counter() - ts
    res["warmup_s"] = time.perf_counter() - t0

    # steady steps: CUDA events around each step and its phases
    split = Split()
    torch.cuda.reset_peak_memory_stats()
    split.on = True
    rows = []
    try:
        for _ in range(a.steps):
            x, y = batch(a, gen, dev)
            split.marks = []
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            w0 = time.perf_counter()
            e0.record()
            out = tr.step(x, y, lr, wd)
            e1.record()
            torch.cuda.synchronize()
            wall = time.perf_counter() - w0
            ph = defaultdict(float)
            for name, s, t in split.marks:
                ph[name] += s.elapsed_time(t)
            total = e0.elapsed_time(e1)
            rows.append({"step_ms": total, "wall_ms": wall * 1e3, "forward_ms": ph["forward"],
                         "backward_ms": ph["backward"], "rest_ms": total - ph["forward"] - ph["backward"],
                         "passes": out.get("passes")})
    finally:
        split.on = False
    st = [r["step_ms"] for r in rows]
    res["steady"] = {
        "step_ms_p10": pct(st, 10), "step_ms_p50": pct(st, 50), "step_ms_p90": pct(st, 90),
        "wall_ms_p50": pct([r["wall_ms"] for r in rows], 50),
        "tok_per_s": tok_update / (pct(st, 50) / 1e3),
        "forward_ms_p50": pct([r["forward_ms"] for r in rows], 50),
        "backward_ms_p50": pct([r["backward_ms"] for r in rows], 50),
        "rest_ms_p50": pct([r["rest_ms"] for r in rows], 50),
        "passes": sorted({r["passes"] for r in rows}),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
    }
    free, total = torch.cuda.mem_get_info()
    res["steady"]["device_used_gib"] = (total - free) / 2 ** 30
    res["steady"]["device_total_gib"] = total / 2 ** 30

    # where the steady step's GPU time goes: nested CUDA-event regions around the project's own functions (each
    # region's own time, its children's subtracted), the phase it ran in, host reads and allocator calls
    regions = Regions(split)
    regions.install()
    reads = HostReads()
    stats0 = torch.cuda.memory_stats()
    regions.on = reads.on = split.on = True
    step_ms = []
    try:
        for _ in range(a.profile_steps):
            x, y = batch(a, gen, dev)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            tr.step(x, y, lr, wd)
            e1.record()
            torch.cuda.synchronize()
            step_ms.append(e0.elapsed_time(e1))
    finally:
        regions.on = reads.on = split.on = False
        regions.uninstall()
        reads.uninstall()
        split.restore()
    stats1 = torch.cuda.memory_stats()
    n = a.profile_steps
    own = regions.exclusive()
    comp = {k: v / n for k, v in sorted(own.items(), key=lambda kv: -kv[1])}
    phase_tot = defaultdict(float)
    for (name, ph), v in own.items():
        phase_tot[ph] += v / n
    step = sum(step_ms) / n
    fwd, bwd = res["steady"]["forward_ms_p50"], res["steady"]["backward_ms_p50"]
    rows = [(f"{name} [{ph}]", v) for (name, ph), v in comp.items()]
    rows += [("other: glue, residual adds, embedding lookup, gaps [forward]", max(0.0, fwd - phase_tot["forward"])),
             ("other: glue, gaps [backward]", max(0.0, bwd - phase_tot["backward"])),
             ("other: clip, gains' AdamW, host reads, gaps [post]", max(0.0, step - fwd - bwd - phase_tot["post"]))]
    rows.sort(key=lambda r: -r[1])
    res["components_ms_per_step"] = dict(rows)
    res["components_share"] = {k: v / step for k, v in rows}
    res["profiled_step_ms"] = step
    res["overhead_per_step"] = {
        "host_reads": reads.count / n, "host_reads_by_kind": {k: v / n for k, v in reads.kinds.items()},
        "device_allocs": (stats1.get("num_device_alloc", 0) - stats0.get("num_device_alloc", 0)) / n,
        "device_frees": (stats1.get("num_device_free", 0) - stats0.get("num_device_free", 0)) / n,
        "allocator_allocations": (stats1["allocation.all.allocated"] - stats0["allocation.all.allocated"]) / n,
        "alloc_retries": (stats1.get("num_alloc_retries", 0) - stats0.get("num_alloc_retries", 0)) / n,
        "regions_per_step": regions.calls / n,
    }
    res["matmul_floor"] = matmul_floor(tr, cfg, a)

    # evaluation and checkpointing, each on its own
    vb = [batch(argparse.Namespace(**{**vars(a), "accum": 1}), gen, dev) for _ in range(a.eval_batches)]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tr.evaluate(vb)
    torch.cuda.synchronize()
    res["eval_s"] = time.perf_counter() - t0
    res["eval_batches"] = a.eval_batches
    with tempfile.TemporaryDirectory() as d:
        t0 = time.perf_counter()
        tr.save(os.path.join(d, "ck.pt"))
        res["checkpoint_save_s"] = time.perf_counter() - t0
        res["checkpoint_bytes"] = os.path.getsize(os.path.join(d, "ck.pt"))
    rb = lean.configure()["rebuild_blocks"]
    res["effective"] = {"int_mm": lean.configure()["int_mm"], "rebuild": sorted(lean.configure()["rebuild"]),
                        "rebuild_blocks": None if rb is None else sorted(rb),
                        "compiled": lean.configure()["fast"], "recompute": lean.configure()["recompute"],
                        "fused_optimizer": all(e.state._use_kernel() for e in tr.layers),
                        "compile_fallbacks": lean.fast_info()["failed"] if a.fast else {},
                        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    report(res)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)


def report(res):
    s, o = res["steady"], res["overhead_per_step"]
    print(f"\nbuild {res['build_s']:.1f} s, warm-up (compile, autotune, first calls) {res['warmup_s']:.1f} s, "
          f"cold first step {res['cold_first_step_s']:.2f} s")
    print(f"steady step {s['step_ms_p50']:.1f} ms (p10 {s['step_ms_p10']:.1f}, p90 {s['step_ms_p90']:.1f}), "
          f"{s['tok_per_s']:,.0f} tok/s; forward {s['forward_ms_p50']:.1f}, backward {s['backward_ms_p50']:.1f}, "
          f"rest {s['rest_ms_p50']:.1f} ms; passes {s['passes']}")
    print(f"memory: peak allocated {s['peak_allocated_gib']:.2f} GiB, reserved {s['peak_reserved_gib']:.2f} GiB, "
          f"device in use {s['device_used_gib']:.2f} of {s['device_total_gib']:.2f} GiB")
    print(f"per step: {o['host_reads']:.0f} host reads {dict(o['host_reads_by_kind'])}, {o['device_allocs']:.1f} "
          f"cudaMalloc, {o['allocator_allocations']:.0f} allocator allocations, {o['alloc_retries']:.1f} retries")
    print(f"eval {res['eval_s']:.2f} s for {res['eval_batches']} batches; checkpoint save {res['checkpoint_save_s']:.2f} s "
          f"({res['checkpoint_bytes'] / 2 ** 20:.0f} MiB)")
    print(f"\nGPU time by component (CUDA events, own time; profiled step {res['profiled_step_ms']:.1f} ms with "
          f"{o['regions_per_step']:.0f} timed regions)")
    for k, v in res["components_ms_per_step"].items():
        print(f"  {v:8.2f} ms  {res['components_share'][k] * 100:5.1f}%  {k}")
    print("\nmatmuls timed alone at the step's shapes (a floor)")
    for k, v in res["matmul_floor"].items():
        print(f"  {v:8.2f} ms  {k}")


if __name__ == "__main__":
    main()
