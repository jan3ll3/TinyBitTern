"""Find an efficient training configuration of the packed trainer for a model, a GPU and a memory budget.

    python autotune.py --model 490M --seq_len 512 --memory_budget_gb 14 --objective throughput
    python autotune.py --d_model 1280 --n_layers 20 --n_heads 20 --ffn_dim 3840 --effective_batch 32 --objective fixed_batch
    python train_real.py --profile profiles/<name>.json ...        # apply a saved profile (explicit flags win)

Objectives
  throughput   the highest steady-state tokens per second within the budget
  memory       the lowest peak reserved memory (at --effective_batch, or the smallest batch tried)
  balanced     the lowest memory among configurations within --balanced_tol (default 5%) of the best throughput
  fixed_batch  the highest throughput at --effective_batch tokens per update (physical batch x accumulation)
  max_model    estimate the most layers (at this width) the budget trains, from measured per-layer costs; with time
               left, verify the estimate with a short run

What may change. By default only settings that leave the training arithmetic as it is: the physical batch and the
accumulation count (an update always covers --effective_batch sequences when it is given; without it the batch is
free and the report says so), the integer forward, the rebuild from codes, block recomputation, the compiled layers
and fused optimizer kernel (--fast), the head's chunk size, and the exact clip in one or two backward passes (the
same update either way). With 32-bit sums accumulation is the larger batch's arithmetic, except that its clip is
exact on every update (it never runs an unclipped step). --experimental also searches the sums' precision, the
lagged clip, the activation bits and the int8 backward matmuls (--grad_mm int8 / int8_dx, at the best batch and
policy and at the next rebuild steps); the result is then labelled as changing the algorithm.

Search (staged, within --budget_minutes, compilation included):
  A  the default configuration at the smallest batch: speed, memory, the per-sequence activation cost
  B  the batch, doubling while the memory model and the measurement allow, then one step between the best and the
     next; candidates whose throughput gain falls below --plateau stop the growth
  C  rebuild policies: at each batch, the policy that rebuilds the least that the memory model fits (sites given up
     cheapest first: ffn, then the mid-block residual, then attention; the first also on part of the blocks; the
     model adds each kept site's bytes per token to stage A's measurement); then structural alternatives (recompute
     on, integer forward off, two-pass clip, head chunk sizes) at the best batch; a candidate more than --eliminate
     slower than the best is dropped early
  D  the best few again in fresh processes: run-to-run spread; the most stable within the noise of the best wins
Then the winner trains a few steps through train_real.py with an evaluation and a checkpoint, within the budget.

Each candidate runs in a child process (an out-of-memory error ends the child, never the tuner); one child measures
one structural configuration at several batches. Compilation caches persist between children. Results are written
after every candidate to --out (profiles/<gpu>_<model>_s<seq>.json by default) so an interrupted run keeps them.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = {   # name: (d_model, n_layers, n_heads, ffn_dim)
    "53M": (512, 8, 8, 1536),
    "490M": (1280, 20, 20, 3840),
    "1.09B": (1664, 28, 26, 4992),
}
PROFILE_KEYS = ("batch", "accum", "accum_bits", "chunk", "recompute", "int_mm", "rebuild", "rebuild_blocks", "fast",
                "two_pass_clip", "clip_passes", "act_bits", "grad_mm")
CONFIG_KEYS = ("fast", "recompute", "int_mm", "rebuild", "rebuild_blocks", "two_pass_clip", "clip_passes", "accum",
               "accum_bits", "chunk", "act_bits", "grad_mm")
ARITHMETIC_KEYS = ("accum_bits", "clip_passes", "act_bits", "grad_mm")   # settings that change the training arithmetic
# The rebuild sites in the order they are given up when memory is short: cheapest time per byte saved first
# (measured at 490M, batch 16: ffn 10, resid 15, attention 27 ms per GiB). The bytes one site keeps per token
# and block application when it is not rebuilt (tbt/lean.py _block_forward):
REBUILD_ORDER = ("ffn", "resid", "attention")


def site_bytes(model):
    d, f = model["d_model"], model["ffn_dim"]
    return {"ffn": 2 * f * 2, "resid": d * 4, "attention": 3 * d * 2}


def block_calls(model):
    n, s, e, k = model["n_layers"], model.get("loop_start", 0), model.get("loop_end", 0), model.get("loop_iters", 1)
    return n + (e - s) * (k - 1) if e > s else n


def rebuild_ladder(n_layers, steps=4):
    """Policies from keeping everything to rebuilding everything, cheapest site first (REBUILD_ORDER):
    [(sites, blocks, {site: fraction of blocks rebuilt})]. The first site also comes on part of the blocks (in
    `steps` parts); a later site is added on every block at once (one block set serves all sites)."""
    out = [("none", None, {})]
    done = []
    for site in REBUILD_ORDER:
        if not done:
            for i in range(1, steps):
                k = round(n_layers * i / steps)
                if 0 < k < n_layers:
                    out.append((site, f"0-{k - 1}", {site: k / n_layers}))
        done.append(site)
        sites = "full" if len(done) == len(REBUILD_ORDER) else "+".join(done)
        out.append((sites, None, {s: 1.0 for s in done}))
    return out


# ----------------------------------------------------------------------------------------------
# Hardware and software
# ----------------------------------------------------------------------------------------------

def fingerprint():
    import torch
    out = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version.split()[0]}
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        out["triton"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        out.update(gpu=p.name, capability=f"{p.major}.{p.minor}", sm_count=p.multi_processor_count,
                   total_gib=total / 2 ** 30, free_gib=free / 2 ** 30, background_gib=(total - free) / 2 ** 30,
                   bf16=torch.cuda.is_bf16_supported())
        sys.path.insert(0, ROOT)
        from tbt import tern_kernels
        from tbt import accum_kernels
        out["kernels"] = {"integer_matmul": tern_kernels.available("cuda"),
                          "gradient_sums": accum_kernels.available("cuda"),
                          "fused_optimizer": out["triton"] is not None}
    with contextlib.suppress(Exception):
        out["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                    timeout=10).stdout.strip()
    with contextlib.suppress(Exception):   # the code the measurements depend on: a change invalidates a profile
        h = hashlib.sha256()
        for f in ("tbt/lean.py", "tbt/real.py", "tbt/tern_kernels.py", "tbt/accum_kernels.py", "tbt/packed_opt.py",
                  "tbt/accum.py"):
            with open(os.path.join(ROOT, f), "rb") as fh:
                h.update(fh.read())
        out["code_hash"] = h.hexdigest()[:16]
    return out


def slug(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower().replace("nvidia", "").replace("geforce", ""))


# ----------------------------------------------------------------------------------------------
# The child: one structural configuration, several batches
# ----------------------------------------------------------------------------------------------

def worker(spec):
    """Measure one configuration at increasing batches; print one RESULT line per batch."""
    import numpy as np
    import torch
    sys.path.insert(0, ROOT)
    import tbt.real as R
    from tbt import lean
    from tbt.model import Config, TernaryLM
    torch.backends.cuda.matmul.allow_tf32 = True
    m = spec["model"]
    lean.configure(fast=spec["fast"], recompute=spec["recompute"], int_mm=spec["int_mm"], rebuild=spec["rebuild"],
                   rebuild_blocks=spec.get("rebuild_blocks"), grad_mm=spec.get("grad_mm", "bf16"))
    cfg = Config(vocab_size=m["vocab"], seq_len=m["seq_len"], d_model=m["d_model"], n_layers=m["n_layers"],
                 n_heads=m["n_heads"], ffn_dim=m["ffn_dim"], quant="ternary", act_bits=spec["act_bits"],
                 tie_embeddings=True, loop_start=m.get("loop_start", 0), loop_end=m.get("loop_end", 0),
                 loop_iters=m.get("loop_iters", 1))
    torch.manual_seed(0)
    lagged = spec["clip_passes"] == "lagged"
    cls = R.LaggedClipTrainer if lagged else R.RealTrainer
    t0 = time.perf_counter()
    tr = cls(TernaryLM(cfg), device="cuda", seed=0, chunk=spec["chunk"],
             clip_passes="auto" if lagged else spec["clip_passes"], clip_patience=10 ** 9,
             accum=spec["accum"], accum_bits=spec["accum_bits"], one_pass_clip=not spec["two_pass_clip"])
    if lagged:
        tr.lag, tr.exact_steps = 50, 0
    if spec["fast"]:
        tr.set_fast(True)
    build_s = time.perf_counter() - t0
    persistent = torch.cuda.memory_allocated()
    gen = torch.Generator().manual_seed(0)

    def data(b):
        def one():
            x = torch.randint(0, m["vocab"], (b, m["seq_len"]), generator=gen)
            return x.cuda(non_blocking=True), torch.roll(x, -1, 1).cuda(non_blocking=True)
        if spec["accum"] > 1:
            xs, ys = zip(*(one() for _ in range(spec["accum"])))
            return list(xs), list(ys)
        return one()

    def timed(b, n):
        out = []
        for _ in range(n):
            x, y = data(b)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            tr.step(x, y, 1e-4, 0.1)
            e1.record()
            torch.cuda.synchronize()
            out.append(e0.elapsed_time(e1))
        return out

    prev = None
    for b in spec["batches"]:
        rec = {"batch": b, "build_s": build_s, "persistent_bytes": persistent}
        if prev is not None:     # activation memory grows with the batch: skip what this configuration cannot fit
            pred = persistent + (prev["peak_reserved"] - persistent) * b / prev["batch"]
            if pred > spec["budget_bytes"] - spec.get("headroom_bytes", 0):
                rec.update(ok=False, skipped=True, error=f"predicted {pred / 2**30:.1f} GiB reserved: over the budget")
                print("RESULT " + json.dumps(rec), flush=True)
                break
        # the same tokens per measurement at every batch: fewer, longer steps at large batches
        n_steps = max(4, round(spec["steps"] * 8 / max(8, b * spec["accum"])))
        n_warm = max(2, round(spec["warmup"] * 8 / max(8, b * spec["accum"])))
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            w0 = time.perf_counter()
            timed(b, n_warm)                             # compiles for this shape; the first step is the cold one
            rec["warmup_s"] = time.perf_counter() - w0
            # exact clip steps (the auto schedule's first steps, every step of --clip_passes two): the worst case
            exact = timed(b, n_steps) if not lagged else []
            # steady one-pass steps (the auto schedule after its patience; lagged; every accumulation update is exact)
            one = []
            if lagged:
                one = timed(b, n_steps)
            elif spec["clip_passes"] == "auto" and spec["accum"] == 1:
                tr.clip.state = "one"
                one = timed(b, n_steps)
                tr.clip.state = "two"
            tok = b * spec["accum"] * m["seq_len"]
            med = lambda xs: float(np.median(xs)) if xs else None  # noqa: E731
            steady = one or exact
            rec.update(
                ok=True, tokens_per_update=tok,
                step_ms_p10=float(np.percentile(steady, 10)), step_ms_p50=med(steady),
                step_ms_p90=float(np.percentile(steady, 90)),
                tok_per_s=tok / (med(steady) / 1e3),
                exact_step_ms=med(exact), exact_tok_per_s=tok / (med(exact) / 1e3) if exact else None,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                cv=float(np.std(steady) / np.mean(steady)))
        except torch.OutOfMemoryError as e:
            rec.update(ok=False, oom=True, error=str(e)[:200])
            print("RESULT " + json.dumps(rec), flush=True)
            break
        print("RESULT " + json.dumps(rec), flush=True)
        prev = rec
        if rec["peak_reserved"] > spec["budget_bytes"]:
            break                                        # a larger batch only needs more
    if spec.get("eval_batches"):                          # the evaluation's own peak, once
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        b = spec["batches"][0]
        vb = [data(b) if spec["accum"] == 1 else tuple(z[0] for z in data(b)) for _ in range(2)]
        tr.evaluate(vb)
        print("EVAL " + json.dumps({"peak_allocated": torch.cuda.max_memory_allocated(),
                                     "peak_reserved": torch.cuda.max_memory_reserved()}), flush=True)


def run_child(spec, timeout):
    env = {**os.environ, "PYTHONPATH": ROOT, "PYTHONIOENCODING": "utf-8",
           "TORCHINDUCTOR_CACHE_DIR": os.environ.get("TORCHINDUCTOR_CACHE_DIR", os.path.join(ROOT, "runs", ".inductor_cache")),
           "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR", os.path.join(ROOT, "runs", ".triton_cache"))}
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)], cwd=ROOT, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        out, rc = p.stdout, p.returncode
        err = p.stderr[-1500:] if rc else ""
    except subprocess.TimeoutExpired as e:
        out, rc, err = (e.stdout or "") if isinstance(e.stdout, str) else "", -1, "timeout"
    rows = [json.loads(ln[7:]) for ln in out.splitlines() if ln.startswith("RESULT ")]
    ev = [json.loads(ln[5:]) for ln in out.splitlines() if ln.startswith("EVAL ")]
    if rc and not rows:
        rows = [{"batch": spec["batches"][0], "ok": False, "error": (err or "child failed")[-400:]}]
    if rc and rows and rows[-1].get("ok"):           # died after its last report: the next batch did not finish
        done = {r.get("batch") for r in rows}
        nxt = next((b for b in spec["batches"] if b not in done), None)
        rows.append({"batch": nxt, "ok": False, "error": ("timeout (time budget)" if err == "timeout" else err[-400:])})
    return rows, (ev[0] if ev else None), time.time() - t0


# ----------------------------------------------------------------------------------------------
# The tuner
# ----------------------------------------------------------------------------------------------

class Tuner:
    def __init__(self, a, fp):
        self.a, self.fp, self.t0 = a, fp, time.time()
        self.results, self.notes = [], []
        self.budget_bytes = int(a.memory_budget_gb * 2 ** 30)
        d, n, h, f = (MODELS[a.model] if a.model else (a.d_model, a.n_layers, a.n_heads, a.ffn_dim))
        self.model = dict(d_model=a.d_model or d, n_layers=a.n_layers or n, n_heads=a.n_heads or h,
                          ffn_dim=a.ffn_dim or f, vocab=a.vocab, seq_len=a.seq_len, loop_start=a.loop_start,
                          loop_end=a.loop_end, loop_iters=a.loop_iters)
        self.base = dict(model=self.model, act_bits=a.act_bits, fast=True, recompute=False, int_mm=True, rebuild="full",
                         rebuild_blocks=None, grad_mm="bf16",
                         two_pass_clip=False, clip_passes=a.clip_passes, accum=1, accum_bits=32, chunk=1024,
                         warmup=a.warmup, steps=a.steps, budget_bytes=self.budget_bytes,
                         headroom_bytes=int(a.headroom_gb * 2 ** 30))
        self.child_s = None                                # measured cost of one child, for the time budget

    def left(self):
        return self.a.budget_minutes * 60 - (time.time() - self.t0)

    def affordable(self, n=1):
        est = self.child_s or 90.0
        return self.left() > est * n

    def measured(self, over, b):
        """A configuration and batch already measured in a stage before D (not measured twice)."""
        key = {**{k: self.base[k] for k in CONFIG_KEYS}, **over, "batch": b}
        return any(r.get("ok") and r["stage"] != "D" and r["config"] == key for r in self.results)

    def measure(self, label, batches, stage, eval_once=False, **over):
        if stage not in ("D", "M"):            # M measures other model shapes, which measured() does not tell apart
            batches = [b for b in batches if not self.measured(over, b)]
            if not batches:
                return []
        spec = {**self.base, **over, "batches": list(batches), "eval_batches": eval_once}
        cap = 3 * self.child_s if self.child_s else 600       # one slow child must not take the whole budget
        rows, ev, took = run_child(spec, timeout=int(max(60, min(self.left(), cap * max(1, len(batches))))))
        self.child_s = took if self.child_s is None else 0.5 * (self.child_s + took)
        cfgv = {k: spec.get(k) for k in CONFIG_KEYS}
        out = []
        for r in rows:
            r.update(label=label, stage=stage, config={**cfgv, "batch": r.get("batch")})
            if r.get("ok"):
                r["fits"] = r["peak_reserved"] + self.headroom() <= self.budget_bytes
            self.results.append(r)
            out.append(r)
            ok = r.get("ok")
            print(f"  [{stage}] {label:28s} b{r.get('batch')!s:>3}x{cfgv['accum']}: "
                  + (f"{r['tok_per_s']:8,.0f} tok/s  p50 {r['step_ms_p50']:7.1f} ms  alloc {r['peak_allocated'] / 2**30:5.2f}"
                     f"  reserved {r['peak_reserved'] / 2**30:5.2f} GiB{'' if r['fits'] else '  OVER BUDGET'}"
                     if ok else f"{'skipped' if r.get('skipped') else 'failed'}: "
                     f"{('out of memory' if r.get('oom') else r.get('error', ''))[:90]}"), flush=True)
        if ev:
            self.eval_peak = ev["peak_reserved"]
        self.save()
        return out

    def headroom(self):
        return int(self.a.headroom_gb * 2 ** 30) + getattr(self, "eval_extra", 0)

    def ok(self, rows=None):
        rows = self.results if rows is None else rows
        return [r for r in rows if r.get("ok") and r.get("fits")]

    def fixed(self):
        return self.a.effective_batch is not None

    def best(self, rows=None):
        rows = self.ok(rows)
        if self.a.objective == "memory":
            return min(rows, key=lambda r: r["peak_reserved"], default=None)
        if self.a.objective == "balanced":
            if not rows:
                return None
            top = max(r["tok_per_s"] for r in rows)
            near = [r for r in rows if r["tok_per_s"] >= (1 - self.a.balanced_tol) * top]
            return min(near, key=lambda r: r["peak_reserved"])
        return max(rows, key=lambda r: r["tok_per_s"], default=None)

    def batch_plan(self):
        """(physical batch, accumulation) pairs to try, smallest first."""
        if self.fixed():
            e = self.a.effective_batch
            pairs = [(b, e // b) for b in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128) if b <= e and e % b == 0]
            return sorted(pairs, key=lambda p: -p[1])     # most accumulation (least memory) first
        return [(b, 1) for b in self.a.batches]

    # -- stages ----------------------------------------------------------------------------------

    def stage_a(self):
        plan = self.batch_plan()
        b0, k0 = plan[0] if not self.fixed() else plan[min(len(plan) - 1, len(plan) // 2)]
        print(f"A: the default configuration at batch {b0}x{k0}")
        rows = self.measure("default", [b0], "A", eval_once=True, accum=k0)
        r = rows[0] if rows else None
        if r and r.get("ok"):
            seqs = b0
            self.persistent = r["persistent_bytes"]
            self.act_per_seq = max(1, (r["peak_reserved"] - self.persistent) / seqs)
            ev = getattr(self, "eval_peak", 0)
            self.eval_extra = max(0, ev - r["peak_reserved"])     # evaluation needs more than training: keep it free
            self.notes.append(f"A: persistent {self.persistent / 2**30:.2f} GiB, about "
                              f"{self.act_per_seq / 2**20:.0f} MiB reserved per sequence of {self.a.seq_len} tokens; "
                              f"evaluation peak {ev / 2**30:.2f} GiB")
        return r

    def predicted_max_batch(self, factor=1.0, rebuilt=None):
        """The largest batch the memory model fits; rebuilt: a rebuild policy as {site: fraction of blocks rebuilt}
        (None: the full rebuild that stage A measured)."""
        if not hasattr(self, "act_per_seq"):
            return max(self.a.batches)
        room = self.budget_bytes - self.headroom() - self.persistent
        return max(1, int(room / (self.seq_cost(rebuilt) * factor)))

    def seq_cost(self, rebuilt=None):
        """Reserved bytes per sequence under a rebuild policy: stage A's measurement (full rebuild) plus the
        activations the policy keeps instead of rebuilding (site_bytes per token and block application)."""
        if rebuilt is None:
            return self.act_per_seq
        sb, calls, t = site_bytes(self.model), block_calls(self.model), self.a.seq_len
        extra = sum(sb[s] * (1 - rebuilt.get(s, 0.0)) for s in REBUILD_ORDER) * calls * t
        return self.act_per_seq + extra * 1.05                  # the allocator's rounding: reserved over allocated

    def stage_b(self):
        print("B: batch search")
        if self.fixed():
            plan = self.batch_plan()
            for b, k in plan:
                if not self.affordable():
                    self.notes.append("B: stopped by the time budget")
                    break
                self.measure("default", [b], "B", accum=k)
            return
        cap = self.predicted_max_batch()
        grow = [b for b in self.a.batches if b <= cap * 1.15]
        skipped = [b for b in self.a.batches if b not in grow]
        if skipped:
            self.notes.append(f"B: batches {skipped} skipped: the memory model predicts they exceed the budget")
        rows = self.measure("default", grow, "B")
        good = [r for r in self.ok(rows)]
        # stop growing at a plateau: report where the gain fell below --plateau
        good.sort(key=lambda r: r["batch"])
        for x, y in zip(good, good[1:]):
            if y["tok_per_s"] < x["tok_per_s"] * (1 + self.a.plateau):
                self.notes.append(f"B: plateau from batch {x['batch']} to {y['batch']} "
                                  f"({y['tok_per_s'] / x['tok_per_s'] - 1:+.1%})")
                break
        # refine between the best and its larger neighbour
        best = self.best(rows)
        if best:
            bigger = [r["batch"] for r in rows if r.get("batch") and r["batch"] > best["batch"]]
            if bigger and self.affordable():
                mid = (best["batch"] + min(bigger)) // 2
                if mid not in (best["batch"], min(bigger)) and mid % 2 == 0:
                    self.measure("default", [mid], "B")

    def stage_c(self):
        print("C: structural alternatives")
        best = self.best()
        if not best:
            return
        b, k = best["config"]["batch"], best["config"]["accum"]
        top = best["tok_per_s"]
        self.stage_rebuild(k)
        best = self.best() or best
        b, top = best["config"]["batch"], best["tok_per_s"]
        cands = [
            ("recompute on", dict(recompute=True)),
            ("integer forward off", dict(int_mm=False, rebuild="none")),
            ("two-pass exact clip", dict(two_pass_clip=True)),
            ("head chunk 2048", dict(chunk=2048)),
            ("head chunk 4096", dict(chunk=4096)),
            ("head chunk 512", dict(chunk=512)),
        ]
        if self.a.experimental:
            cands += [("8-bit sums", dict(accum_bits=8)), ("lagged clip", dict(clip_passes="lagged")),
                      ("int8 backward (dX and dW)", dict(grad_mm="int8")),
                      ("int8 backward (dX only)", dict(grad_mm="int8_dx"))]
        for label, over in cands:
            if not self.affordable():
                self.notes.append(f"C: stopped by the time budget before '{label}'")
                break
            if over.get("accum_bits") and k == 1:
                continue
            if label.startswith("int8 backward"):            # on the best configuration so far (batch and policy)
                cur = self.best() or best
                over = {**{x: cur["config"][x] for x in ("rebuild", "rebuild_blocks")}, **over}
            # recompute frees memory: try a larger batch too
            batches = [b]
            if label == "recompute on" and not self.fixed():
                batches = sorted({b, b * 2})
            rows = self.measure(label, batches, "C", accum=k, **over)
            got = [r for r in self.ok(rows)]
            if got and max(r["tok_per_s"] for r in got) < top * (1 - self.a.eliminate):
                print(f"     eliminated: more than {self.a.eliminate:.0%} slower than the best")

    def stage_rebuild(self, k):
        """Rebuild policies: at each batch, the policy that keeps the most activations (rebuilds the least) that
        the memory model fits, from rebuild_ladder. Keeping is faster; rebuilding frees memory for a larger batch.
        With a fixed effective batch, only the batch of the best so far."""
        ladder = rebuild_ladder(self.model["n_layers"])
        best = self.best()
        batches = [best["config"]["batch"]] if self.fixed() else sorted(set(self.a.batches) | {best["config"]["batch"]})
        cap_full = self.predicted_max_batch()
        plan = []
        for b in batches:
            if b * k > cap_full * 1.15:
                continue
            for sites, blocks, rebuilt in ladder:
                if self.predicted_max_batch(rebuilt=rebuilt) >= b * k:
                    if sites != "full":
                        plan.append((b, sites, blocks))
                    break
        # the frontier at the fastest batch so far: the next whole-site steps of the ladder (less memory, a little
        # slower), for the balanced and memory objectives and the report
        bb = max(self.ok(), key=lambda r: r["tok_per_s"])["config"]["batch"] if self.ok() else None
        if bb is not None and bb > 0:
            first = next((s for b, s, _ in plan if b == bb), "full")
            whole = [x[0] for x in ladder if x[1] is None]
            for sites in whole[whole.index(first) + 1:] if first in whole else []:
                if sites != "full":
                    plan.append((bb, sites, None))
        self.notes.append("C: rebuild policies planned (batch: policy): "
                          + (", ".join(f"{b}: {s}{'@' + bl if bl else ''}" for b, s, bl in plan) or "none"))
        for b, sites, blocks in plan:
            if not self.affordable():
                self.notes.append(f"C: stopped by the time budget before rebuild {sites} at batch {b}")
                break
            label = f"rebuild {sites}" + (f" blocks {blocks}" if blocks else "")
            self.measure(label, [b], "C", accum=k, rebuild=sites, rebuild_blocks=blocks)

    def stage_d(self):
        print("D: finalists again in fresh processes")
        ranked = sorted(self.ok(), key=lambda r: -r["tok_per_s"])
        seen, finalists = set(), []
        for r in ranked:
            key = json.dumps(r["config"], sort_keys=True)
            if key not in seen:
                seen.add(key)
                finalists.append(r)
            if len(finalists) == self.a.finalists:
                break
        for r in finalists:
            if not self.affordable():
                self.notes.append("D: stopped by the time budget; the finalists' spread is from one run each")
                break
            c = r["config"]
            over = {k: c[k] for k in c if k != "batch"}
            again = self.measure(r["label"] + " (repeat)", [c["batch"]], "D", **over)
            if again and again[0].get("ok"):
                r["repeat_tok_per_s"] = again[0]["tok_per_s"]
                r["spread"] = abs(again[0]["tok_per_s"] - r["tok_per_s"]) / r["tok_per_s"]
        self.save()

    def pick(self):
        rows = self.ok()
        rows = [r for r in rows if r["stage"] != "D"]
        if not rows:
            return None
        for r in rows:   # the mean of the run and its repeat where there is one
            r["score_tok_per_s"] = (r["tok_per_s"] + r["repeat_tok_per_s"]) / 2 if "repeat_tok_per_s" in r else r["tok_per_s"]
        if self.a.objective in ("memory",):
            return min(rows, key=lambda r: r["peak_reserved"])
        top = max(rows, key=lambda r: r["score_tok_per_s"])
        noise = max(top.get("spread", 0.02), 0.02)
        if self.a.objective == "balanced":
            near = [r for r in rows if r["score_tok_per_s"] >= (1 - self.a.balanced_tol) * top["score_tok_per_s"]]
            return min(near, key=lambda r: r["peak_reserved"])
        # within the noise of the best, prefer less memory
        near = [r for r in rows if r["score_tok_per_s"] >= (1 - noise) * top["score_tok_per_s"]]
        return min(near, key=lambda r: r["peak_reserved"])

    def validate(self, w):
        """The winner through train_real.py: a few steps, an evaluation, a checkpoint and the export."""
        if not self.affordable():
            self.notes.append("validation skipped: no time left")
            return None
        c = w["config"]
        m = self.model
        out = os.path.join(ROOT, "runs", "autotune")
        cmd = [sys.executable, os.path.join(ROOT, "train_real.py"), "--data", self.a.data, "--out_dir", out,
               "--run", "validate", "--overwrite", "--device", "cuda", "--steps", "12", "--warmup", "2",
               "--eval_every", "100000", "--eval_iters", "4", "--log_every", "6",
               "--d_model", str(m["d_model"]), "--n_layers", str(m["n_layers"]), "--n_heads", str(m["n_heads"]),
               "--ffn_dim", str(m["ffn_dim"]), "--seq_len", str(m["seq_len"]),
               "--loop_start", str(m["loop_start"]), "--loop_end", str(m["loop_end"]), "--loop_iters", str(m["loop_iters"]),
               "--batch", str(c["batch"]), "--accum", str(c["accum"]), "--accum_bits", str(c["accum_bits"]),
               "--act_bits", str(c["act_bits"]), "--chunk", str(c["chunk"]),
               "--int_mm", "on" if c["int_mm"] else "off", "--rebuild", str(c["rebuild"]),
               "--clip_passes", c["clip_passes"]]
        if c.get("rebuild_blocks"):
            cmd += ["--rebuild_blocks", str(c["rebuild_blocks"])]
        if c.get("grad_mm", "bf16") != "bf16":
            cmd += ["--grad_mm", c["grad_mm"]]
        cmd += (["--fast"] if c["fast"] else []) + (["--recompute"] if c["recompute"] else []) + \
               (["--two_pass_clip"] if c["two_pass_clip"] else [])
        env = {**os.environ, "PYTHONPATH": ROOT, "PYTHONIOENCODING": "utf-8"}
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = []
        with contextlib.suppress(Exception):
            with open(os.path.join(out, "validate", "log.jsonl")) as f:
                log = [json.loads(ln) for ln in f if ln.strip()]
        peaks = [r.get("peak_reserved", 0) for r in log] + [r.get("eval_peak_mem", 0) for r in log]
        res = {"returncode": p.returncode, "peak_reserved": max(peaks, default=None),
               "evaluated": any("val_loss" in r for r in log), "tail": (p.stdout + p.stderr)[-800:] if p.returncode else ""}
        res["within_budget"] = bool(res["peak_reserved"]) and res["peak_reserved"] <= self.budget_bytes
        return res

    def scaled(self, n):
        """The model at depth n: a looped core keeps its place and share of the depth (blocks loop_start..loop_end
        of n0 become the same fraction of n), so persistent and activation memory both scale with n."""
        m, n0 = self.model, self.model["n_layers"]
        if m.get("loop_iters", 1) > 1 and m.get("loop_end", 0) > m.get("loop_start", 0):
            ls = round(m["loop_start"] * n / n0)
            le = max(ls + 1, round(m["loop_end"] * n / n0))
            return dict(m, n_layers=n, loop_start=ls, loop_end=le)
        return dict(m, n_layers=n)

    def max_model(self):
        """Layers the budget trains at this width, from two measured depths (persistent and activation cost per
        layer); verified with a short run when there is time. A looped core scales with the depth (scaled)."""
        n0 = self.model["n_layers"]
        n1 = max(2, n0 // 2)
        b = self.a.effective_batch or self.a.batches[0]
        r0 = self.measure(f"{n0} layers", [b], "M")
        save = self.model
        self.model = self.scaled(n1)
        self.base["model"] = self.model
        r1 = self.measure(f"{n1} layers", [b], "M")
        self.model = save
        self.base["model"] = save
        if not (r0 and r0[0].get("ok") and r1 and r1[0].get("ok")):
            return {"error": "the two reference depths did not both run"}
        per_layer = (r0[0]["peak_reserved"] - r1[0]["peak_reserved"]) / (n0 - n1)
        fixed_cost = r0[0]["peak_reserved"] - per_layer * n0
        room = self.budget_bytes - self.headroom() - fixed_cost
        est = int(room // per_layer)
        out = {"per_layer_gib": per_layer / 2 ** 30, "fixed_gib": fixed_cost / 2 ** 30, "estimated_layers": est,
               "estimated_params": None, "batch": b, "verified": False}
        est_model = self.scaled(est)
        out["model"] = est_model
        if est > n0 and self.affordable(2):
            self.model = est_model
            self.base["model"] = self.model
            v = self.measure(f"{est} layers (estimate)", [b], "M")
            out["verified"] = bool(v and v[0].get("ok") and v[0].get("fits"))
            out["verify_peak_reserved_gib"] = v[0]["peak_reserved"] / 2 ** 30 if v and v[0].get("ok") else None
            self.model = save
            self.base["model"] = save
        return out

    def save(self, final=None):
        doc = {"kind": "tbt-autotune-profile-v1", "fingerprint": self.fp, "model": self.model,
               "objective": self.a.objective, "memory_budget_gb": self.a.memory_budget_gb,
               "headroom_gb": self.a.headroom_gb, "effective_batch": self.a.effective_batch,
               "experimental": self.a.experimental, "elapsed_s": time.time() - self.t0,
               "notes": self.notes, "results": self.results, "status": "complete" if final else "running"}
        if final:
            doc.update(final)
        os.makedirs(os.path.dirname(os.path.abspath(self.a.out)), exist_ok=True)
        with open(self.a.out, "w") as f:
            json.dump(doc, f, indent=1)


def table(t):
    """The measured configurations (stage D's repeats folded into their rows), by the mean of run and repeat."""
    def score(r):
        return (r["tok_per_s"] + r["repeat_tok_per_s"]) / 2 if "repeat_tok_per_s" in r else r["tok_per_s"]
    rows = sorted((r for r in t.ok() if r["stage"] != "D"), key=lambda r: -score(r))
    print("\nrank  configuration                          batch  tok/s   repeat    p50 ms  alloc GiB  reserved GiB")
    seen = set()
    i = 0
    for r in rows:
        key = json.dumps(r["config"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        i += 1
        rep = f"{r['repeat_tok_per_s']:7,.0f}" if "repeat_tok_per_s" in r else "      -"
        print(f"{i:4d}  {r['label'][:38]:38s} {r['config']['batch']:3d}x{r['config']['accum']:<2d} "
              f"{r['tok_per_s']:7,.0f}  {rep}  {r['step_ms_p50']:7.1f}  {r['peak_allocated'] / 2**30:9.2f}  "
              f"{r['peak_reserved'] / 2**30:11.2f}")
        if i == 14:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=sorted(MODELS), default=None)
    ap.add_argument("--d_model", type=int, default=0)
    ap.add_argument("--n_layers", type=int, default=0)
    ap.add_argument("--n_heads", type=int, default=0)
    ap.add_argument("--ffn_dim", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=49152)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--loop_iters", type=int, default=1)
    ap.add_argument("--act_bits", type=int, default=4)
    ap.add_argument("--clip_passes", default="auto", choices=["auto", "two", "one", "lagged"],
                    help="the recipe's clip (kept; only its exact steps' implementation is tuned)")
    ap.add_argument("--objective", default="throughput",
                    choices=["throughput", "memory", "balanced", "fixed_batch", "max_model"])
    ap.add_argument("--effective_batch", type=int, default=None,
                    help="sequences per update to keep (physical batch x accumulation); omitted: the batch is free")
    ap.add_argument("--memory_budget_gb", type=float, default=None,
                    help="default: the device's free memory now, minus --headroom_gb")
    ap.add_argument("--headroom_gb", type=float, default=0.75,
                    help="kept free beyond each configuration's measured peak (fragmentation, the desktop's changes)")
    ap.add_argument("--batches", default="8,16,32,48,64", help="batches tried in stage B (free batch)")
    ap.add_argument("--budget_minutes", type=float, default=15)
    ap.add_argument("--quick", action="store_true", help="5 minutes, short measurements, no repeats")
    ap.add_argument("--thorough", action="store_true", help="45 minutes, longer measurements, three finalists")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--finalists", type=int, default=2)
    ap.add_argument("--plateau", type=float, default=0.03, help="smallest relative gain that keeps the batch growing")
    ap.add_argument("--eliminate", type=float, default=0.15)
    ap.add_argument("--balanced_tol", type=float, default=0.05)
    ap.add_argument("--experimental", action="store_true", help="also search settings that change the arithmetic")
    ap.add_argument("--no_validate", action="store_true")
    ap.add_argument("--data", default="data_ts", help="dataset for the validation run")
    ap.add_argument("--out", default="")
    ap.add_argument("--force", action="store_true", help="run although the GPU is busy (marked in the profile)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(json.loads(a.worker))
        return
    if not a.model and not all((a.d_model, a.n_layers, a.n_heads, a.ffn_dim)):
        a.model = "490M"
    a.batches = [int(b) for b in a.batches.split(",")]
    if a.quick:
        a.budget_minutes, a.steps, a.warmup, a.finalists = min(a.budget_minutes, 5), 8, 3, 0
    if a.thorough:
        a.budget_minutes, a.steps, a.finalists = max(a.budget_minutes, 45), 25, 3
    if a.objective == "fixed_batch" and a.effective_batch is None:
        ap.error("--objective fixed_batch needs --effective_batch")
    fp = fingerprint()
    if not fp.get("gpu"):
        raise SystemExit("autotune needs a CUDA GPU")
    if a.memory_budget_gb is None:
        a.memory_budget_gb = round(fp["free_gib"] - a.headroom_gb, 2)
    sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
    from memprof import busy_exit, gpu_lock, gpu_state, quiet
    st = gpu_state()
    busy = not quiet(st, max_mib=2048, max_util=25)
    if busy and not a.force:
        busy_exit(f"GPU is busy ({st}); the measurements would be noisy. --force runs anyway and marks the profile.")
    d = MODELS[a.model] if a.model else (a.d_model, a.n_layers, a.n_heads, a.ffn_dim)
    name = a.model or f"d{d[0]}x{d[1]}"
    a.out = a.out or os.path.join(ROOT, "profiles", f"{slug(fp['gpu'])}_{name.lower()}_s{a.seq_len}"
                                  f"{'_' + a.objective if a.objective != 'throughput' else ''}.json")
    print(f"{fp['gpu']} (sm {fp['capability']}), {fp['total_gib']:.1f} GiB, {fp['free_gib']:.1f} free "
          f"({fp['background_gib']:.2f} GiB in use by others); torch {fp['torch']}, CUDA {fp['cuda']}, Triton {fp['triton']}")
    print(f"model {name}, seq {a.seq_len}; objective {a.objective}; memory budget {a.memory_budget_gb:.2f} GiB "
          f"(+{a.headroom_gb} GiB headroom kept); time budget {a.budget_minutes:.0f} min"
          + (f"; effective batch fixed at {a.effective_batch}" if a.effective_batch else "; batch free (changes the "
             "effective batch: the update covers more sequences)"))
    t = Tuner(a, fp)
    t.notes.append(f"GPU state at start: {st}" + (" (busy: forced)" if busy else ""))
    with gpu_lock("autotune", "cuda"):
        if a.objective == "max_model":
            res = t.max_model()
            t.save({"max_model": res})
            print(json.dumps(res, indent=1))
            return
        t.stage_a()
        t.stage_b()
        t.stage_c()
        if a.finalists:
            t.stage_d()
        w = t.pick()
        if not w:
            t.save({"winner": None})
            raise SystemExit("no configuration ran within the budget")
        table(t)
        print(f"\nwinner: {w['label']} at batch {w['config']['batch']}x{w['config']['accum']}: "
              f"{w['tok_per_s']:,.0f} tok/s, reserved {w['peak_reserved'] / 2**30:.2f} GiB"
              + (f" (repeat {w['repeat_tok_per_s']:,.0f})" if "repeat_tok_per_s" in w else ""))
        val = None if a.no_validate else t.validate(w)
        if val:
            print(f"validation through train_real.py: rc {val['returncode']}, evaluated {val['evaluated']}, peak "
                  f"reserved {(val['peak_reserved'] or 0) / 2**30:.2f} GiB, within budget {val['within_budget']}")
        algorithm_changed = any(w["config"][k] != t.base[k] for k in ARITHMETIC_KEYS) or \
            (not t.fixed() and w["config"]["batch"] * w["config"]["accum"] != a.batches[0])
        t.save({"winner": {**{k: w["config"][k] for k in PROFILE_KEYS if k in w["config"]},
                           "tok_per_s": w["tok_per_s"], "step_ms_p50": w["step_ms_p50"],
                           "step_ms_p10": w["step_ms_p10"], "step_ms_p90": w["step_ms_p90"],
                           "peak_allocated": w["peak_allocated"], "peak_reserved": w["peak_reserved"],
                           "spread": w.get("spread"), "label": w["label"]},
                "changes_effective_batch": not t.fixed(),
                "changes_arithmetic": bool(algorithm_changed and a.experimental),
                "validation": val})
        print(f"profile: {a.out}  ({t.notes and '; '.join(t.notes)})")


if __name__ == "__main__":
    main()
