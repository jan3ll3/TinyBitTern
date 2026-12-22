"""The compiled functions of one training step, each against its floors: how much of the element-wise work could
fusion still recover.

    python benchmarks/kernel_breakdown.py --batch 16 --rebuild none --json out.json

Every compiled function (tbt.lean._fast: one per layer kind and shape) is timed with CUDA events over steady steps.
Its memory floor is the bytes it must move at least, its tensor inputs read once and its outputs written once, at
the copy bandwidth measured on this GPU; a layer backward also holds the dX and dW matmuls, timed alone at its
shapes (bf16, as it runs them). The time above both floors is what a better kernel, or fewer kernels, could take
off; a function at its floor can only gain by moving fewer bytes (a fusion across function boundaries).

The backward is also split by autograd node: before each timed backward, every node of the graph gets CUDA events
from a pre-hook and a hook, and nodes are summed by type (a node's time includes the compiled functions it calls;
the engine's sums of gradients that meet at one tensor run between nodes and show as the remainder).

(Inductor's own per-kernel profiling, TORCHINDUCTOR_PROFILE=1, does not see every kernel on this build, and its
first-call benchmarking re-runs in-place kernels, which corrupts the step; CUPTI does not work on this machine.)
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from profile_step import batch, build          # noqa: E402
from tbt import lean as L                       # noqa: E402


def copy_gbs():
    x = torch.empty(256 * 2 ** 20, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        y.copy_(x)
    e1.record()
    torch.cuda.synchronize()
    return 2 * x.numel() * 4 / (e0.elapsed_time(e1) / 10) / 1e6


def nbytes(v):
    if torch.is_tensor(v):
        return v.numel() * v.element_size()
    if isinstance(v, (tuple, list)):
        return sum(nbytes(x) for x in v)
    return 0


def mm_ms(m, k, n, reps=10):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        a @ b
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    ap = argparse.ArgumentParser()
    for k, v in dict(d_model=1280, n_layers=20, n_heads=20, ffn_dim=3840, vocab=49152, seq_len=512, batch=16,
                     act_bits=4, loop_start=0, loop_end=0, loop_iters=1, chunk=1024).items():
        ap.add_argument(f"--{k}", type=int, default=v)
    ap.add_argument("--rebuild", default="none")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    a.accum, a.accum_bits, a.clip_passes, a.clip_patience, a.two_pass_clip = 1, 32, "auto", 100, False
    a.recompute, a.fast, a.rebuild_blocks = False, True, None
    torch.backends.cuda.matmul.allow_tf32 = True
    gbs = copy_gbs()

    on = [False]
    rec = []                                    # (tag, e0, e1, bytes, shapes)
    orig_fast = L._fast

    def tagged_fast(fn, *key, **kw):
        g = orig_fast(fn, *key, **kw)
        shape = next((k for k in key if isinstance(k, tuple)), "")
        tag = f"{fn.__name__} {key[0] if key and isinstance(key[0], str) else ''} {shape}".strip()

        def w(*args):
            if not on[0]:
                return g(*args)
            e0 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = g(*args)
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            dy = args[0] if fn.__name__ == "_core_layer_backward" else None
            rec.append((tag, e0, e1, nbytes(args) + nbytes(out),
                        (tuple(dy.shape), tuple(args[4].shape)) if dy is not None else None))
            return out
        return w
    L._fast = tagged_fast

    nodes = []                                  # (node name, e0, e1)
    orig_backward = torch.Tensor.backward

    def hooked_backward(self, *args, **kw):
        if not on[0] or self.grad_fn is None:
            return orig_backward(self, *args, **kw)
        handles, seen, todo = [], set(), [self.grad_fn]
        while todo:
            fn = todo.pop()
            if fn is None or fn in seen:
                continue
            seen.add(fn)
            slot = {}

            def pre(grad_outputs, fn=fn, slot=slot):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                slot["e0"] = e

            def post(grad_inputs, grad_outputs, fn=fn, slot=slot):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                if "e0" in slot:
                    nodes.append((fn.name(), slot.pop("e0"), e))
            with contextlib.suppress(Exception):
                handles.append(fn.register_prehook(pre))
                handles.append(fn.register_hook(post))
            todo.extend(f for f, _ in fn.next_functions)
        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        try:
            return orig_backward(self, *args, **kw)
        finally:
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            nodes.append(("(whole backward)", e0, e1))
            for h in handles:
                h.remove()
    torch.Tensor.backward = hooked_backward

    tr, cfg = build(a, "cuda")
    gen = torch.Generator().manual_seed(0)
    for _ in range(a.warmup):
        tr.step(*batch(a, gen, "cuda"), 1e-4, 0.1)
    tr.clip.state = "one"                       # ordinary steps, as most of training runs
    tr.step(*batch(a, gen, "cuda"), 1e-4, 0.1)
    torch.cuda.synchronize()
    on[0] = True
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(a.steps):
        tr.step(*batch(a, gen, "cuda"), 1e-4, 0.1)
    e1.record()
    torch.cuda.synchronize()
    on[0] = False
    step_ms = e0.elapsed_time(e1) / a.steps

    agg = collections.defaultdict(lambda: dict(ms=0.0, bytes=0, calls=0, shapes=None))
    for tag, s0, s1, nb, shapes in rec:
        d = agg[tag]
        d["ms"] += s0.elapsed_time(s1) / a.steps
        d["bytes"] += nb / a.steps
        d["calls"] += 1 / a.steps
        d["shapes"] = shapes
    mm_cache = {}
    rows = []
    for tag, d in agg.items():
        mm = 0.0
        if d["shapes"] is not None:             # layer backward: dX = dy @ W, dW = dy^T @ x, at its shapes
            (*lead, o), (o2, i) = d["shapes"]
            t = 1
            for v in lead:
                t *= v
            k = (t, o, i)
            if k not in mm_cache:
                mm_cache[k] = mm_ms(t, o, i) + mm_ms(o, t, i)
            mm = mm_cache[k] * d["calls"]
        floor = d["bytes"] / gbs / 1e6
        rows.append(dict(function=tag, ms=d["ms"], calls=round(d["calls"]), gb=d["bytes"] / 1e9, mem_floor_ms=floor,
                         matmul_ms=mm, excess_ms=d["ms"] - mm - floor))
    rows.sort(key=lambda r: -r["ms"])
    tot = {k: sum(r[k] for r in rows) for k in ("ms", "gb", "mem_floor_ms", "matmul_ms", "excess_ms")}
    print(f"batch {a.batch}, rebuild {a.rebuild}: step {step_ms:.1f} ms; compiled functions {tot['ms']:.1f} ms "
          f"(matmuls {tot['matmul_ms']:.1f}, memory floor {tot['mem_floor_ms']:.1f} at {gbs:.0f} GB/s, "
          f"above both {tot['excess_ms']:.1f})")
    print(f"{'ms':>8s} {'matmul':>7s} {'GB':>6s} {'mem floor':>9s} {'above':>7s} {'calls':>5s}  function")
    for r in rows:
        print(f"{r['ms']:8.2f} {r['matmul_ms']:7.2f} {r['gb']:6.2f} {r['mem_floor_ms']:9.2f} {r['excess_ms']:7.2f} "
              f"{r['calls']:5d}  {r['function']}")
    by_node = collections.defaultdict(lambda: [0.0, 0])
    for name, s0, s1 in nodes:
        by_node[name][0] += s0.elapsed_time(s1) / a.steps
        by_node[name][1] += 1
    whole = by_node.pop("(whole backward)", [0.0, 0])[0]
    in_nodes = sum(v[0] for v in by_node.values())
    print(f"\nbackward by autograd node: whole backward {whole:.1f} ms; inside nodes {in_nodes:.1f}; between nodes "
          f"(gradient sums, engine) {whole - in_nodes:.1f}")
    print(f"{'ms':>8s} {'calls':>6s}  node")
    node_rows = sorted(((k, v[0], v[1] // a.steps) for k, v in by_node.items()), key=lambda r: -r[1])
    for name, ms, n in node_rows:
        if ms >= 0.05:
            print(f"{ms:8.2f} {n:6d}  {name}")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"args": vars(a), "copy_gbs": gbs, "step_ms": step_ms, "rows": rows, "totals": tot,
                       "backward_ms": whole, "nodes": [dict(node=k, ms=m, calls=n) for k, m, n in node_rows]}, f,
                      indent=1)


if __name__ == "__main__":
    main()
