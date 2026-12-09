"""The real low-bit training path: packed optimizer state + lean backward, joined in one training step.

`RealTrainer` takes a `TernaryLM` and
  * converts every ternary matrix to a `PackedTernaryState` (int8 latent codes, 4-bit moments: 2.03 bytes per
    weight) and the tied embedding to a `PackedFP16State` (fp16 weight, 4-bit moments: 3.03 bytes per weight),
    then releases the float tensors. Between steps no fp32, bf16 or fp16 tensor the size of a ternary matrix
    exists. Norm gains and biases stay fp32 on ordinary AdamW;
  * runs one training step through `lean_forward`: `ternary_source` hands each layer a handle on the packed
    state's latent codes plus its threshold and scale (`TernaryCodes`; the layer builds its weight from them in
    forward and again in backward, so no int8 ternary tensor is kept in between), and `on_weight_grad` steps that state the moment its gradient
    arrives, so no ternary weight gradient outlives its own layer's backward;
  * clips by the global gradient norm without holding gradients. While the clip can bind: one forward and
    two backward passes over the same graph (the first only adds up norms and drops every gradient, the
    second applies the updates scaled by the factor `clip_grad_norm_` would use). Once the norm has stayed
    below the threshold for a while: one backward pass, with the norm still added up as gradients stream
    past. If it ever exceeds the threshold there, that step has already been applied unclipped; it is
    recorded and the following steps go back to two passes. See `ClipSchedule`;
  * gives the tied embedding its one update per step from the sum of its two gradients (the dense one from
    the chunked head and the sparse one from the input lookup);
  * saves and loads the packed state, and exports to the existing packed inference format.

Recipe: the candidate layout, i.e. LowBitAdamW(lat_bits=8, grid="midrise", lat_round="sr", m_bits=4,
m_round="sr", v_bits=4, regrid_tol=0.05) for the ternary weights, with 16-bit (bf16) block scales.

How the embedding gradient is collected, and why
  lean.py is used unmodified. Its `chunked_ce` computes the head's gradient for the embedding during the
  forward call and stashes it (fp32, [vocab, d]). Autograd casts any gradient to the dtype of the tensor it
  belongs to, so an fp16 (or, under autocast, bf16) embedding tensor would receive that fp32 gradient
  rounded to 16 bits. To avoid both that and an fp32 copy of the embedding, the trainer
    - gives the head a transient copy of the embedding in the matmul dtype (the copy chunked_ce would make
      anyway), marked as requiring a gradient through `_HeadWeightFn`, whose backward discards what it gets;
    - reads the stashed fp32 gradient directly from the loss node (`loss.grad_fn.saved_tensors[1]`);
    - looks the input rows up through `_LookupFn`, whose backward is the last node of the backward pass and
      adds the rows' gradients into that buffer, then steps the embedding state.
  The cost of working around lean.py instead of changing it: `chunked_ce.backward` still computes and drops
  one scaled copy of the stash. A callback argument on `chunked_ce` would remove that (see the report).

Nothing in this file edits tbt/model.py, tbt/quant.py, tbt/lean.py or tbt/packed_opt.py.
"""
from __future__ import annotations

import copy
import gc
import math
import os
import sys
from collections import deque
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .lean import TernaryCodes, chunked_ce, lean_forward, ternary_from_codes
from .model import Config, TernaryLM, _apply_rope, build_packed
from .packed_opt import PackedFP16State, PackedTernaryState
from .quant import BitLinear, act_quant, apply_hadamard, pack_ternary

__all__ = ["RealTrainer", "LaggedClipTrainer", "ClipSchedule", "float_tensor_scan", "process_memory", "load_exported"]

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# TBT_CHECK_RECON=1: every layer also forms its int8 ternary tensor in forward (kept for the check only) and its
# backward checks that the weight rebuilt from the latent codes equals it, and that the scale is unchanged.
_CHECK_RECON = os.environ.get("TBT_CHECK_RECON", "0") not in ("", "0")
RECON_CHECKS = [0]                                       # number of backward checks run (TBT_CHECK_RECON=1)


def _codes_unchanged(st, codes, t0, ref=None):
    """Run by a layer's backward before it rebuilds its weight from the codes the forward used."""
    if st.t != t0 or st.codes is not codes:
        raise RuntimeError("the ternary codes were updated between a layer's forward and its backward (a layer "
                           "used twice in one graph?); set trainer.rebuild_ternary = False to keep the forward's "
                           "int8 ternary tensor instead")
    if ref is not None:
        tern, scale, zm1 = ref
        assert torch.equal(st.ternary(), tern), "TBT_CHECK_RECON: ternary() differs from the forward's"
        assert torch.equal(ternary_from_codes(st.codes, zm1), tern.float()), \
            "TBT_CHECK_RECON: the weight rebuilt from the codes differs from the forward's ternary tensor"
        assert torch.equal(st.scale(), scale), "TBT_CHECK_RECON: the scale differs from the forward's"
        assert torch.equal(st.ternary_threshold(), zm1), "TBT_CHECK_RECON: the threshold differs from the forward's"
        RECON_CHECKS[0] += 1
_vnorm = torch.linalg.vector_norm


# ----------------------------------------------------------------------------------------------
# Process memory (the CPU stand-in for torch.cuda.max_memory_allocated)
# ----------------------------------------------------------------------------------------------

def process_memory():
    """{"current": bytes, "peak": bytes} of this process: private commit on Windows (what the process has
    allocated, whether or not it is in RAM), peak resident size elsewhere. The peak is a high-water mark
    for the whole life of the process and cannot be reset."""
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return {"current": peak, "peak": peak}
    import ctypes
    from ctypes import wintypes as w

    class PMC(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = w.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(PMC), w.DWORD]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return {"current": pmc.PagefileUsage, "peak": pmc.PeakPagefileUsage}


# ----------------------------------------------------------------------------------------------
# The embedding without an fp32 copy
# ----------------------------------------------------------------------------------------------

def _add_rows(dst, idx, rows):
    """dst[idx[i]] += rows[i], in place, with the rows of a repeated index added in the order they appear,
    on every device. Returns dst.

    On CUDA `index_add_` adds repeated indices in no fixed order: the same call gives sums that differ in
    the last bit from run to run (measured, RTX 5060 Ti: up to 1.2e-7 of the largest entry). The embedding
    gradient must not do that, because the clip measures it in one backward pass and applies it in the
    next, and because a resumed run should repeat the uninterrupted one. `index_put_(accumulate=True)` on
    CUDA sorts the indices (a stable sort) and adds each index's rows one after another; it is what
    `torch.use_deterministic_algorithms(True)` makes `index_add_` do. On this machine it gives the bits of
    the CPU's `index_add_`. test_real.py section 3 asserts that repeated calls agree to the bit on whatever
    device it runs on, and prints whether the bits are the CPU's. It sorts one index per token."""
    if dst.device.type == "cpu":
        return dst.index_add_(0, idx, rows)                    # sequential, in order
    return dst.index_put_((idx,), rows, accumulate=True)


class _LookupFn(torch.autograd.Function):
    """rows = embedding[idx] as fp32 (the residual stream's dtype in train.py). Backward hands the rows'
    gradient to `sink(idx, grad)` and returns nothing to autograd."""

    @staticmethod
    def forward(ctx, anchor, w16, idx, sink):
        ctx.sink = sink
        ctx.save_for_backward(idx)
        return F.embedding(idx, w16).float()

    @staticmethod
    @once_differentiable
    def backward(ctx, dx):
        if dx is not None:
            ctx.sink(ctx.saved_tensors[0], dx)
        return None, None, None, None


class _HeadWeightFn(torch.autograd.Function):
    """The embedding in the head's matmul dtype, as a tensor that requires a gradient, so that chunked_ce
    builds the embedding gradient. Whatever arrives in backward is dropped: the trainer reads the fp32
    gradient from chunked_ce's own stash instead (see the module docstring)."""

    @staticmethod
    def forward(ctx, anchor, w16, dtype):
        return w16.to(dtype) if dtype != w16.dtype else w16.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        return None, None, None


class _PackedEmbedding(nn.Module):
    """Stands where `model.embed` was. Holds no tensor of its own: rows and the head weight come from the
    trainer's PackedFP16State."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner                  # a plain object, not a module: not registered, not saved

    @property
    def weight(self):
        o = self._owner
        dt = torch.get_autocast_dtype(o.device.type) if torch.is_autocast_enabled(o.device.type) else torch.float32
        if torch.is_grad_enabled():
            return _HeadWeightFn.apply(o._anchor, o.emb.w, dt)
        return o.emb.w.to(dt)

    def forward(self, idx):
        o = self._owner
        if torch.is_grad_enabled():
            return _LookupFn.apply(o._anchor, o.emb.w, idx, o._on_embed_grad)
        return F.embedding(idx, o.emb.w).float()


# ----------------------------------------------------------------------------------------------
# When to spend a second backward pass on the clip
# ----------------------------------------------------------------------------------------------

GNORM_LIMIT = 1e18     # RealTrainer stops on a larger or non-finite gradient norm (see _check_gnorm)

class ClipSchedule:
    """Decides, before each step, whether the step needs two backward passes.

    mode "global": the exact global-norm clip.
      passes "auto"  start with two passes. After `patience` consecutive two-pass steps whose norm was at
                     most `margin * clip`, switch to one pass. In one pass the norm is still measured; a
                     step whose norm exceeds `clip` was applied unclipped, is recorded in `missed`, and the
                     schedule returns to two passes with `patience` doubled (up to `max_patience`).
      passes "two"   always two passes (always exact).
      passes "one"   always one pass: never clips, counts what it missed.
    mode "none": no clipping, one pass, the norm is only logged.
    """

    def __init__(self, clip=1.0, mode="global", passes="auto", patience=100, margin=0.8, max_patience=1600):
        assert mode in ("global", "none") and passes in ("auto", "two", "one")
        self.clip, self.mode, self.passes = float(clip), mode, passes
        self.patience, self.patience0, self.margin, self.max_patience = int(patience), int(patience), margin, max_patience
        self.state = "two"                   # only meaningful for passes == "auto"
        self.calm, self.steps = 0, 0
        self.two_pass_steps, self.clipped_steps = 0, 0
        self.missed, self.switches = [], []  # (step, norm) and (step, "one" | "two")

    def two_pass(self):
        if self.mode != "global" or self.passes == "one":
            return False
        return self.passes == "two" or self.state == "two"

    def update(self, gnorm, was_two):
        """Record one finished step. Returns "to_one", "to_two" or None."""
        step, self.steps = self.steps, self.steps + 1
        over = gnorm > self.clip
        event = None
        if was_two:
            self.two_pass_steps += 1
            self.clipped_steps += int(over)
            if self.passes == "auto":
                self.calm = self.calm + 1 if gnorm <= self.margin * self.clip else 0
                if self.calm >= self.patience:
                    self.state, self.calm, event = "one", 0, "to_one"
        elif self.mode == "global" and over:
            self.missed.append((step, float(gnorm)))
            if self.passes == "auto":
                self.state, self.calm, event = "two", 0, "to_two"
                self.patience = min(self.patience * 2, self.max_patience)
        if event:
            self.switches.append((step, event[3:]))
        return event

    def state_dict(self):
        return {k: (list(v) if isinstance(v, list) else v) for k, v in vars(self).items()}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            setattr(self, k, list(v) if isinstance(v, list) else v)


# ----------------------------------------------------------------------------------------------
# The trainer
# ----------------------------------------------------------------------------------------------

class _Entry:
    __slots__ = ("name", "prefix", "module", "state", "lr_mult", "slot")


class RealTrainer:
    """Owns the training state of a TernaryLM in packed form and steps it. Not an nn.Module.

    model        a freshly built (or loaded) TernaryLM with float weights, on the CPU or already on `device`.
                 It is converted in place, one matrix at a time, and must not be used directly afterwards:
                 its BitLinear weights are gone and `model.embed` is replaced.
    seed         seeds the generator every stochastic rounding draws from (kept in checkpoints).
    amp          bf16 autocast for the forward pass, as train.py does on every device.
    The remaining arguments are the recipe; the defaults are the candidate layout and train.py's defaults.
    """

    def __init__(self, model: TernaryLM, device="cpu", seed=0, *, lat_bits=8, lat_beta1=0.9, beta2=0.95,
                 eps=1e-8, regrid_tol=0.05, m_round="sr", emb_m_round="sr", scale_dtype="bf16",
                 grad_clip=1.0, clip_mode="global", clip_passes="auto", clip_patience=100, clip_margin=0.8,
                 gate_lr_mult=1.0, gate_layers=(1, 2, 3), chunk=1024, pack=True, fuse=True, amp=True,
                 tern_chunk=None, emb_chunk=1 << 20):
        cfg = model.cfg
        assert cfg.quant == "ternary", "the real path trains ternary models only"
        assert cfg.tie_embeddings and model.lm_head is None, "the real path covers the tied embedding only"
        self.hyper = dict(seed=seed, lat_bits=lat_bits, lat_beta1=lat_beta1, beta2=beta2, eps=eps,
                          regrid_tol=regrid_tol, m_round=m_round, emb_m_round=emb_m_round, scale_dtype=scale_dtype,
                          grad_clip=grad_clip, clip_mode=clip_mode, clip_passes=clip_passes,
                          clip_patience=clip_patience, clip_margin=clip_margin, gate_lr_mult=gate_lr_mult,
                          gate_layers=tuple(gate_layers), chunk=chunk, pack=pack, fuse=fuse, amp=amp,
                          tern_chunk=tern_chunk, emb_chunk=emb_chunk)
        self.model, self.cfg = model, cfg
        self.device = torch.device(device)
        self.chunk, self.pack, self.fuse, self.amp = chunk, pack, fuse, amp
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        sdt = _DTYPES[scale_dtype]

        # train.py's order of parameters: the order clip_grad_norm_ stacks the per-tensor norms in
        self.order = [n for n, _ in model.named_parameters()]
        slot = {n: i for i, n in enumerate(self.order)}
        gate_names = ({f"blocks.{int(i)}.ffn.gate_up.weight" for i in gate_layers} if gate_lr_mult != 1.0 else set())

        self.layers, self._by_module = [], {}
        for prefix, m in model.named_modules():
            if not isinstance(m, BitLinear):
                continue
            e = _Entry()
            e.name, e.prefix, e.module, e.slot = prefix + ".weight", prefix, m, slot[prefix + ".weight"]
            e.lr_mult = gate_lr_mult if e.name in gate_names else 1.0
            # one matrix at a time: the fp32 latent is moved, placed on its grid, and released
            e.state = PackedTernaryState.from_latent(
                m.weight.detach().to(self.device), lat_bits=lat_bits, betas=(lat_beta1, beta2), eps=eps,
                regrid_tol=regrid_tol, m_round=m_round, scale_dtype=sdt, generator=self.gen, chunk=tern_chunk)
            m.weight = None                                    # the float latent is gone from here on
            self.layers.append(e)
            self._by_module[m] = e
        self.emb = PackedFP16State.from_tensor(
            model.embed.weight.detach().to(self.device), betas=(0.9, beta2), eps=eps, m_round=emb_m_round,
            scale_dtype=sdt, generator=self.gen, chunk=emb_chunk)
        self._emb_slot = slot["embed.weight"]
        model.embed = _PackedEmbedding(self)
        model.to(self.device)                                  # gains, biases, rope and Hadamard buffers
        model.train()

        # what is left on ordinary AdamW: norm gains and biases. train.py puts them in its no-decay group.
        self.small = [(n, p, slot[n]) for n, p in model.named_parameters()]
        assert all(p.dim() < 2 for _, p, _ in self.small), "an unconverted matrix is left in the model"
        self.opt = torch.optim.AdamW([{"params": [p for _, p, _ in self.small], "weight_decay": 0.0}],
                                     lr=1e-3, betas=(0.9, beta2), eps=eps, fused=True)
        self.clip = ClipSchedule(grad_clip, clip_mode, clip_passes, clip_patience, clip_margin)
        self._anchor = torch.zeros((), device=self.device, requires_grad=True)   # makes the two taps differentiable
        self._phase, self._coef, self._de, self._held = None, None, None, None
        self._norms, self._lr, self._wd = [], 0.0, 0.0
        self.cb_order = []                                     # ternary matrices in the order backward reaches them
        self.steps_done = 0
        self.gen_restored = True                               # False after loading a checkpoint from the other kind of device
        self.rebuild_ternary = True                            # see _ternary_source

    # -- sizes ----------------------------------------------------------------------------------

    def counts(self):
        return {"ternary": sum(e.state.numel for e in self.layers), "embed_head": self.emb.numel,
                "other_fp": sum(p.numel() for _, p, _ in self.small)}

    def stored_bytes(self):
        """Bytes held between steps, from the tensors' real sizes. `small` counts the fp32 gains and biases
        with their two fp32 AdamW moments."""
        tern = sum(e.state.nbytes() for e in self.layers)
        small = 3 * sum(p.numel() * p.element_size() for _, p, _ in self.small)
        return {"ternary": tern, "embedding": self.emb.nbytes(), "small": small,
                "total": tern + self.emb.nbytes() + small,
                "per_ternary_weight": tern / max(1, sum(e.state.numel for e in self.layers)),
                "per_embedding_weight": self.emb.nbytes() / self.emb.numel}

    @property
    def regrids(self):
        return sum(e.state.regrids for e in self.layers)

    # -- the hooks lean_forward calls -----------------------------------------------------------

    def _ternary_source(self, m):
        """The layer's weight as a TernaryCodes handle on the state's own codes: no int8 ternary tensor is
        formed, and none is kept until the layer's backward, which rebuilds the weight from the same codes.
        They are still the forward's then: a layer's codes, s and am change only in its own update, which runs
        from its weight-gradient callback, after its backward has used the weight (also in both passes of the
        exact clip; the first pass updates nothing). The check enforces it. rebuild_ternary=False: the old way,
        an int8 ternary tensor per layer, kept by autograd from forward to backward."""
        st = self._by_module[m].state
        if not self.rebuild_ternary:
            return st.ternary(), st.scale()
        scale, zm1 = st.scale(), st.ternary_threshold()
        ref = None
        if _CHECK_RECON:
            ref = (st.ternary(), scale, zm1)
            assert torch.equal(ternary_from_codes(st.codes, zm1), ref[0].float()), \
                "TBT_CHECK_RECON: the forward's weight from the codes differs from ternary()"
        return TernaryCodes(st.codes, zm1, partial(_codes_unchanged, st, st.codes, st.t, ref)), scale

    def _on_weight_grad(self, m, g):
        """Called from inside layer m's backward with its fresh fp32 [out, in] gradient."""
        e = self._by_module[m]
        if self._phase == "hold":
            self._held[e.name] = g
            self.cb_order.append(e.name)
            return
        if self._norms[e.slot] is None:                        # pass 2 after a measure pass needs no norm
            self._norms[e.slot] = _vnorm(g)
        if self._phase == "apply":
            if self._coef is not None:
                g.mul_(self._coef)
            e.state.step(g, self._lr * e.lr_mult, self._wd, consume_grad=True)
        # g is dropped here: nothing else refers to it

    def _on_embed_grad(self, idx, dx):
        """Called from the lookup's backward, the last node of the pass, with the gradient of the looked-up
        rows. self._de is the head's fp32 gradient for the whole embedding, stashed by chunked_ce."""
        de, d = self._de, dx.shape[-1]
        flat, rows = idx.reshape(-1), dx.reshape(-1, d).float()
        if self._phase == "measure":
            # The stash must stay untouched until the second pass has read it (autograd checks), so the
            # sum is formed on a copy, measured and dropped. The copy is one fp32 embedding, alive at the
            # very end of the pass, when every layer's temporaries are gone: the same footprint the pass
            # already had at its start, where chunked_ce's backward holds a scaled copy of the stash.
            # (Combining only the touched rows on the side avoids the copy but gives the norm to 1e-7
            # instead of to the bit, which showed up as last-bit differences from clip_grad_norm_.)
            self._norms[self._emb_slot] = _vnorm(_add_rows(de.clone(), flat, rows))
            return
        _add_rows(de, flat, rows)                              # dense head gradient + sparse lookup gradient
        if self._phase == "hold":
            self._held["embed.weight"] = de
            return
        if self._norms[self._emb_slot] is None:                # one pass: the norm of the sum itself
            self._norms[self._emb_slot] = _vnorm(de)
        if self._coef is not None:
            de.mul_(self._coef)
        self.emb.step(de, self._lr, 0.0, consume_grad=True)    # train.py: the embedding is in the no-decay group

    # -- one step -------------------------------------------------------------------------------

    def _forward(self, x, y):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            loss = lean_forward(self.model, x, y, chunk=self.chunk, pack=self.pack, fuse=self.fuse,
                                ternary_source=self._ternary_source, on_weight_grad=self._on_weight_grad)
        fn = loss.grad_fn
        assert type(fn).__name__ == "_ChunkedCEFnBackward", "lean_forward no longer ends in chunked_ce"
        de = fn.saved_tensors[1]
        assert de is not None and tuple(de.shape) == self.emb.shape and de.dtype == torch.float32
        self._de = de
        return loss

    def _check_gnorm(self, gnorm, applied):
        """Stop on a gradient that would put inf or NaN into the optimizer state. Above about 1.8e19 one element's
        square overflows the fp32 second moment, so norms above GNORM_LIMIT are refused as well."""
        if math.isfinite(gnorm) and gnorm <= GNORM_LIMIT:
            return
        done = ("weights were already updated inside backward on this step; resume from the last checkpoint"
                if applied else "nothing was updated on this step")
        raise FloatingPointError(f"gradient norm {gnorm!r} at step {self.steps_done} is not finite or above "
                                 f"{GNORM_LIMIT:g}; {done}")

    def _total_norm(self):
        # exactly what clip_grad_norm_ computes: the norm of the stacked per-tensor norms, in parameter order
        return _vnorm(torch.stack([n for n in self._norms if n is not None]))

    def _small_norms(self):
        for _, p, slot in self.small:
            if p.grad is not None:
                self._norms[slot] = _vnorm(p.grad)

    def step(self, x, y, lr, wd):
        """One training step on one batch. lr and wd are this step's values from the schedule.
        Returns {"loss", "gnorm", "passes", "clipped", "missed", "event"}."""
        two = self.clip.two_pass()
        self._lr, self._wd, self._coef = lr, wd, None
        self._norms = [None] * len(self.order)
        for g in self.opt.param_groups:
            g["lr"] = lr
        loss = self._forward(x, y)
        clipped = False
        if two:
            self._phase = "measure"
            loss.backward(retain_graph=True)                   # every weight gradient is measured and dropped
            self._small_norms()
            total = self._total_norm()
            coef = (self.clip.clip / (total + 1e-6)).clamp(max=1.0)
            gnorm = total.item()                               # one host sync; the schedule needs the number
            self._check_gnorm(gnorm, applied=False)            # before the apply pass: the state is untouched
            clipped = bool(coef < 1.0)
            self._coef = coef if clipped else None
            for _, p, _ in self.small:
                p.grad = None
            self._phase = "apply"
            loss.backward()                                    # same graph, same gradients; now applied
            if clipped:
                for _, p, _ in self.small:
                    if p.grad is not None:
                        p.grad.mul_(coef)
        else:
            self._phase = "apply"
            loss.backward()
            self._small_norms()
            gnorm = self._total_norm().item()
            self._check_gnorm(gnorm, applied=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        out = {"loss": loss.item(), "gnorm": gnorm, "passes": 2 if two else 1, "clipped": clipped,
               "missed": (not two) and self.clip.mode == "global" and gnorm > self.clip.clip}
        del loss
        self._de, self._phase, self._coef = None, None, None
        out["event"] = self.clip.update(gnorm, two)
        self.steps_done += 1
        return out

    # -- gradients held in memory: for tests and diagnostics only ---------------------------------

    def gradients(self, x, y):
        """(loss, {parameter name: fp32 gradient}) for every parameter, all held at once. This is what the
        fused step avoids; it exists so tests can compare against clip_grad_norm_ and plain autograd."""
        self._phase, self._held, self.cb_order = "hold", {}, []
        loss = self._forward(x, y)
        loss.backward()
        held, self._held, self._de, self._phase = self._held, None, None, None
        for n, p, _ in self.small:
            held[n], p.grad = p.grad, None
        return loss.item(), held

    def apply_gradients(self, grads, lr, wd):
        """Step every state from held gradients, in the order the fused step reaches them (so the random
        draws line up): ternary matrices as backward meets them, then the embedding, then gains and biases."""
        by_name = {e.name: e for e in self.layers}
        for name in self.cb_order:
            e = by_name[name]
            e.state.step(grads[name], lr * e.lr_mult, wd, consume_grad=True)
        self.emb.step(grads["embed.weight"], lr, 0.0, consume_grad=True)
        for g in self.opt.param_groups:
            g["lr"] = lr
        for n, p, _ in self.small:
            p.grad = grads[n]
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.steps_done += 1

    # -- evaluation: the arithmetic of PackedBitLinear, straight from the packed states ------------

    @torch.no_grad()
    def eval_terns(self):
        """int8 ternary codes of every layer (1 byte per weight), to reuse across eval batches."""
        return {e.module: e.state.ternary() for e in self.layers}

    def _eval_layer(self, m, x, tern):
        """PackedBitLinear.forward, operation for operation (integer-valued matmul, then the scales)."""
        dtype = x.dtype
        x = m.norm(x).float()
        if m.use_hadamard:
            x = apply_hadamard(x, m.h)
        if m.act_bits < 16:
            xq, xs = act_quant(x, m.act_bits)
        else:
            xq, xs = x, torch.ones_like(x[..., :1])
        y = F.linear(xq, tern.to(torch.float32)) * (xs * self._by_module[m].state.scale())
        if m.bias is not None:
            y = y + m.bias.float()
        return y.to(dtype)

    @torch.no_grad()
    def eval_forward(self, idx, targets=None, terns=None, fired=None):
        """Eval-mode forward. Returns the logits, or the mean loss if targets are given (computed chunk by
        chunk, so no tokens x vocabulary tensor is built). `fired[i]` collects which FFN units of block i
        were nonzero on any token (train.py's dead-unit count)."""
        model = self.model
        terns = self.eval_terns() if terns is None else terns
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            x = model.embed(idx)
            t = idx.shape[1]
            cos, sin = model.rope_cos[:t], model.rope_sin[:t]
            for i, blk in enumerate(model.blocks):
                at, ff = blk.attn, blk.ffn
                b, t, c = x.shape
                q, k, v = self._eval_layer(at.qkv, x, terns[at.qkv]).split(c, dim=-1)
                q, k, v = (z.view(b, t, at.n_heads, at.head_dim).transpose(1, 2) for z in (q, k, v))
                q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + self._eval_layer(at.o, y.transpose(1, 2).reshape(b, t, c), terns[at.o])
                g, u = self._eval_layer(ff.gate_up, x, terns[ff.gate_up]).split(ff.ffn_dim, dim=-1)
                h = (F.relu(g).square() if ff.act == "relu2" else F.silu(g)) * u
                if fired is not None:
                    fired[i].logical_or_((h != 0).flatten(0, -2).any(0))
                x = x + self._eval_layer(ff.down, h, terns[ff.down])
            x = model.norm(x)
            w = model.embed.weight
            if targets is None:
                return F.linear(x, w)
            return chunked_ce(x, w, targets, self.chunk)

    @torch.no_grad()
    def evaluate(self, batches):
        """Mean eval loss over an iterable of (x, y)."""
        terns, losses = self.eval_terns(), []
        for x, y in batches:
            losses.append(self.eval_forward(x, y, terns=terns).item())
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def dead_units(self, batches):
        """Per block, the share of FFN units whose down-projection input is exactly 0 on every token."""
        terns = self.eval_terns()
        fired = [torch.zeros(blk.ffn.ffn_dim, dtype=torch.bool, device=self.device) for blk in self.model.blocks]
        for x, _ in batches:
            self.eval_forward(x, terns=terns, fired=fired)
        return [round(1.0 - f.float().mean().item(), 4) for f in fired]

    @torch.no_grad()
    def weight_stats(self):
        """train.py's weight_stats and zero share, from the codes. One matrix is dequantized at a time."""
        kinds = {"qkv": "attn.qkv", "o": "attn.o", "gate_up": "ffn.gate_up", "down": "ffn.down"}
        acc = {k: [] for k in kinds}
        zero, edge = [], []
        for e in self.layers:
            st = e.state
            zero.append((st.ternary() == 0).float().mean().item())
            edge.append((st._absidx() == st.n - 1).float().mean().item())
            w = st.latent().abs_().flatten()
            med = w.median().clamp_min(1e-12)
            for k, suffix in kinds.items():
                if e.prefix.endswith(suffix):
                    acc[k].append((w.mean().item(), (w.max() / med).item(), (w > 10 * med).float().mean().item()))
            del w
        mean = lambda v: sum(v) / max(1, len(v))  # noqa: E731
        ws = {k: [round(mean([a[0] for a in v]), 6), round(mean([a[1] for a in v]), 2), round(mean([a[2] for a in v]), 5)]
              for k, v in acc.items() if v}
        return {"wstats": ws, "zero_frac": mean(zero), "lat_edge": mean(edge), "regrids": self.regrids}

    # -- checkpoint -----------------------------------------------------------------------------

    def state_dict(self):
        return {"format": "tbt-real-v1", "cfg": self.cfg.to_dict(), "hyper": dict(self.hyper),
                "tern": {e.name: e.state.state_dict() for e in self.layers}, "emb": self.emb.state_dict(),
                "small": {n: p.detach() for n, p, _ in self.small}, "opt": self.opt.state_dict(),
                "gen": self.gen.get_state(), "gen_device": self.device.type, "clip": self.clip.state_dict(),
                "cb_order": list(self.cb_order), "steps_done": self.steps_done}

    def save(self, path, **extra):
        torch.save({**self.state_dict(), **extra}, path)

    @torch.no_grad()
    def load_state_dict(self, sd):
        """Take over a checkpoint dict. The packed states adopt the dict's tensors as they are (no second
        copy of the state exists during a load), so a dict must go into one trainer only and not be used
        afterwards: load another trainer from a fresh `torch.load` or a `copy.deepcopy` of it. The same
        holds for `state_dict()`, which returns the live tensors."""
        assert sd.get("format") == "tbt-real-v1", sd.get("format")
        for e in self.layers:
            e.state.load_state_dict(sd["tern"][e.name])
        self.emb.load_state_dict(sd["emb"])
        for n, p, _ in self.small:
            p.copy_(sd["small"][n])
        # a copy: the optimizer keeps the very tensors it is handed, and a dict loaded into two trainers
        # (or still held by the caller) must not share AdamW moments with either. Gains and biases only.
        self.opt.load_state_dict(copy.deepcopy(sd["opt"]))
        self.clip.load_state_dict(sd["clip"])
        self.cb_order, self.steps_done = list(sd["cb_order"]), sd["steps_done"]
        self._load_generator(sd)

    def _load_generator(self, sd):
        """Restore the rounding generator. A generator's state is a CPU byte tensor on every device, and
        `torch.load(map_location="cuda")` moves it to the GPU, where `set_state` refuses it; so it goes back
        to the CPU first. A CPU generator and a CUDA generator are different algorithms with states of
        different sizes: a checkpoint written on one kind of device and loaded on the other (to export a
        GPU run on the CPU, say) cannot continue the same random stream. Then the generator is seeded anew
        from the seed and the step count, `gen_restored` is False, and the weights are still exactly the
        saved ones; only the rounding draws of later steps differ from the uninterrupted run's."""
        state = sd["gen"].cpu()
        same_kind = sd.get("gen_device", self.device.type) == self.device.type
        if same_kind and state.numel() == self.gen.get_state().numel():
            self.gen.set_state(state)
            self.gen_restored = True
        else:
            self.gen.manual_seed(int(self.hyper["seed"]) + 1_000_003 * (int(sd["steps_done"]) + 1))
            self.gen_restored = False

    @classmethod
    def load(cls, ckpt, device="cpu", **override):
        """Rebuild a trainer from a checkpoint (a path or the loaded dict). `override` replaces recipe
        arguments that do not change the stored layout (clip settings, chunk sizes, amp)."""
        sd = torch.load(ckpt, map_location=device, weights_only=False) if isinstance(ckpt, (str, bytes)) or hasattr(ckpt, "__fspath__") else ckpt
        hyper = {**sd["hyper"], **override}
        seed = hyper.pop("seed")
        tr = cls(TernaryLM(Config.from_dict(sd["cfg"])), device=device, seed=seed, **hyper)
        tr.load_state_dict(sd)
        return tr

    # -- export to the packed inference format (tbt-packed2-v1, what export.py writes) -------------

    @torch.no_grad()
    def packed_state_dict(self):
        """The state dict of `build_packed(cfg, ...)`: 2-bit codes and one scale per matrix, fp32 gains and
        biases, the embedding in fp16 (which is how export.py stores it, and here loses nothing)."""
        sd = {"embed.weight": self.emb.w.detach().cpu().clone()}
        for e in self.layers:
            m, st = e.module, e.state
            sd[e.prefix + ".norm.weight"] = m.norm.weight.detach().float().cpu().clone()
            sd[e.prefix + ".packed"] = pack_ternary(st.ternary()).cpu()
            sd[e.prefix + ".w_scale"] = st.scale().float().cpu().clone()
            if m.bias is not None:
                sd[e.prefix + ".bias"] = m.bias.detach().float().cpu().clone()
        sd["norm.weight"] = self.model.norm.weight.detach().float().cpu().clone()
        return sd

    def set_fast(self, fast=True):
        """Switch every packed state (ternary matrices and the embedding) to the fused optimizer kernel, or
        back. On CUDA with Triton a step is then one kernel launch per tensor; its random numbers come from
        the kernel's own generator, so a fast run is to the reference what another seed is. Without CUDA,
        Triton or bf16/fp32 block scales the step stays plain PyTorch in its deferred form: same rules, but
        not bit-equal to a run without it. `state._use_kernel()` says whether the kernel actually runs. Not
        stored in checkpoints: call it again after `load`. Allowed between steps."""
        for e in self.layers:
            e.state.fast = bool(fast)
        self.emb.fast = bool(fast)

    def export(self, path, meta=None):
        torch.save({"cfg": self.cfg.to_dict(), "model": self.packed_state_dict(), "meta": meta,
                    "format": "tbt-packed2-v1"}, path)

    @torch.no_grad()
    def verify_export(self, path, idx):
        """Load an exported file the way generate.py does and compare its logits with this trainer's
        eval-mode logits on `idx`. Returns (largest absolute difference, top-1 agreement)."""
        packed = load_exported(path, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            b = packed(idx)[0]
        a = self.eval_forward(idx)
        return (a.float() - b.float()).abs().max().item(), (a.argmax(-1) == b.argmax(-1)).float().mean().item()


class LaggedClipTrainer(RealTrainer):
    """RealTrainer with one backward pass on every step after the first `exact_steps` ("lagged clip").

    RealTrainer clips the gradient exactly: while the clip can bind it runs backward twice (measure, then apply
    scaled), which costs about 1.3x to 1.6x per step. Here the clip factor for a step comes from the largest norm
    of the previous `lag` steps instead, so one pass is enough:

        coef_t = min(1, clip / max(norm_{t-1}, ..., norm_{t-lag}))

    The true norm of step t is still measured (it is the next steps' reference) and reported. The first
    `exact_steps` steps use the exact two-pass clip, because the norm moves fastest at the very start. What is
    given up: a step whose norm jumps above the recent maximum is scaled by the older, smaller norm's factor; such
    steps are counted in `spikes` (norm above 1.5x the reference and above the limit). Its effect on the quality
    of a language model over a full run has not been measured.

    The low-precision state, the arithmetic of the update and the checkpoint format are RealTrainer's, unchanged.
    The recent norms are not stored in checkpoints: after `load`, the first step is an exact two-pass step again.
    Requires clip_mode "global" and lag >= 1.
    """
    exact_steps = 20
    lag = 3

    def _lag_init(self):
        if not hasattr(self, "_recent"):
            assert self.clip.mode == "global", "the lagged clip needs clip_mode 'global'"
            self._recent, self.spikes, self.lagged_steps = deque(maxlen=self.lag), 0, 0

    def step(self, x, y, lr, wd):
        self._lag_init()
        if self.steps_done < self.exact_steps or not self._recent:
            two = self.clip.passes
            self.clip.passes = "two"
            try:
                out = super().step(x, y, lr, wd)
            finally:
                self.clip.passes = two
            self._recent.append(out["gnorm"])
            out["event"] = None
            return out
        ref = max(self._recent)
        c = min(1.0, self.clip.clip / (ref + 1e-6))
        self._lr, self._wd = lr, wd
        self._coef = torch.tensor(c, device=self.device) if c < 1.0 else None
        self._norms = [None] * len(self.order)
        for g in self.opt.param_groups:
            g["lr"] = lr
        loss = self._forward(x, y)
        self._phase = "apply"
        loss.backward()                       # every norm is taken before the scaling, see _on_weight_grad
        self._small_norms()
        gnorm = self._total_norm().item()
        self._check_gnorm(gnorm, applied=True)
        if c < 1.0:
            for _, p, _ in self.small:
                if p.grad is not None:
                    p.grad.mul_(c)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        spike = gnorm > 1.5 * ref and gnorm > self.clip.clip
        self.spikes += int(spike)
        self.lagged_steps += 1
        out = {"loss": loss.item(), "gnorm": gnorm, "passes": 1, "clipped": c < 1.0, "missed": spike, "event": None}
        del loss
        self._de, self._phase, self._coef = None, None, None
        self._recent.append(gnorm)
        self.steps_done += 1
        return out


@torch.no_grad()
def load_exported(path, device="cpu"):
    """An exported tbt-packed2-v1 file -> a packed inference TernaryLM in eval mode (as generate.py loads it)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("format", "").startswith("tbt-packed2"), ck.get("format")
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
    return build_packed(Config.from_dict(ck["cfg"]), sd).to(device).eval()


# ----------------------------------------------------------------------------------------------
# Looking for float copies of the weights
# ----------------------------------------------------------------------------------------------

def float_tensor_scan(min_numel, allowed=()):
    """Every live floating-point tensor Python can reach with at least `min_numel` elements, except those
    sharing storage with a tensor in `allowed`. Returns a list of (shape, dtype, bytes).

    It walks the garbage collector's object list, so it sees every tensor that has a Python object: module
    parameters and buffers, optimizer state, anything a variable, list, dict or closure refers to. A tensor
    held only from C++ (inside an autograd graph that is still alive) has no Python object and is not
    seen; between steps the trainer keeps no graph."""
    gc.collect()
    ok = {t.untyped_storage().data_ptr() for t in allowed if t is not None and t.numel()}
    out, seen = [], set()
    for o in gc.get_objects():
        if not issubclass(type(o), torch.Tensor):              # type(), not isinstance: no attribute lookups on strangers
            continue
        try:
            if not o.is_floating_point() or o.numel() < min_numel:
                continue
            ptr = o.untyped_storage().data_ptr()
        except Exception:
            continue
        if ptr in ok or (ptr, o.numel()) in seen:
            continue
        seen.add((ptr, o.numel()))
        out.append((tuple(o.shape), str(o.dtype).replace("torch.", ""), o.numel() * o.element_size()))
    return out
