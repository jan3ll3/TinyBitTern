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
  lean.py's `chunked_ce` computes the head's gradient for the embedding during the forward call (fp32,
  [vocab, d]). Autograd casts any gradient to the dtype of the tensor it belongs to, so an fp16 (or, under
  autocast, bf16) embedding tensor would receive that fp32 gradient rounded to 16 bits. To avoid both that
  and an fp32 copy of the embedding, the trainer
    - gives the head the stored fp16 weight itself (under autocast), which needs no gradient; on CUDA chunked_ce
      runs the head's matmuls in fp16 on it (no 16-bit copy of the embedding per step), elsewhere it makes the
      matmul-dtype copy it always made;
    - takes the head's fp32 gradient through chunked_ce's `on_embed_grad` callback (`_take_head_grad`): it is
      not stashed in the loss node, and the loss node's backward makes no scaled copy of it. With the fp16 head
      the gradient comes unscaled with the 1/n of the mean beside it, and that factor goes into the embedding's
      update (its `prescale`), so no pass over the [vocab, d] gradient applies it;
    - looks the input rows up through `_LookupFn`, whose backward is the last node of the backward pass and
      adds the rows' gradients into that buffer, then steps the embedding state.
  lean_forward's `reduction=` and `weight_grad_sink=` arguments exist for this trainer (accumulation and the
  fused sums); see there.

Gradient sums (0.1.2): with `accum > 1` every gradient waits in a per-tensor sum (tbt/accum.py) until the last
micro-batch, and a looped core's layers sum their per-use gradients until their last use; see `RealTrainer`.

Nothing in this file edits tbt/model.py, tbt/quant.py, tbt/lean.py or tbt/packed_opt.py.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import itertools
import math
import os
import sys
from collections import deque
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .accum import BITS as ACCUM_BITS, GradAccumulator
from .lean import TernaryCodes, chunked_ce, lean_forward, ternary_from_codes
from .model import Config, TernaryLM, _apply_rope, attend, build_packed
from .packed_opt import DriftBank, PackedFP16State, PackedTernaryState, rows_f32
from . import tern_kernels as _TK
from .quant import (BitLinear, _codes_matmul, _hadamard_matrix, _int_linear, act_quant, apply_hadamard, hadamard_block_size,
                    pack_ternary)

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
_ACCUM_SEED = 0x5EED_ACC
# _codes_matmul (the exact int8 x int8 -> int32 matmul of eval and inference) lives in tbt.quant, shared with
# PackedBitLinear so that verify_export compares the same arithmetic.


# ----------------------------------------------------------------------------------------------
# Process memory (the CPU stand-in for torch.cuda.max_memory_allocated)
# ----------------------------------------------------------------------------------------------

def process_memory():
    """{"current": bytes, "peak": bytes} of this process: private commit on Windows (what the process has
    allocated, whether or not it is in RAM), resident size elsewhere ("current" from /proc/self/statm where it
    exists, else the peak). The peak is a high-water mark for the whole life of the process and cannot be reset."""
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak *= 1 if sys.platform == "darwin" else 1024        # bytes on macOS, KiB on Linux and the BSDs
        current = peak
        try:
            with open("/proc/self/statm") as f:
                current = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError, AttributeError):
            pass
        return {"current": current, "peak": peak}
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
        return rows_f32(w16, idx)                # one gather to fp32 on CUDA (K6)

    @staticmethod
    @once_differentiable
    def backward(ctx, dx):
        if dx is not None:
            ctx.sink(ctx.saved_tensors[0], dx)
        return None, None, None, None


class _PackedEmbedding(nn.Module):
    """Stands where `model.embed` was. Holds no tensor of its own: rows and the head weight come from the
    trainer's PackedFP16State. The head weight needs no gradient: in training the trainer takes the head's
    fp32 embedding gradient from chunked_ce's callback (see the module docstring)."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner                  # a plain object, not a module: not registered, not saved

    @property
    def weight(self):
        """The stored fp16 weight itself under autocast (the head's matmuls cast it where they must, and in training
        use it in fp16 as it is, K5: no 16-bit copy of the whole embedding per step); an fp32 copy otherwise."""
        o = self._owner
        return o.emb.w if torch.is_autocast_enabled(o.device.type) else o.emb.w.float()

    def forward(self, idx):
        o = self._owner
        if torch.is_grad_enabled():
            return _LookupFn.apply(o._anchor, o.emb.w, idx, o._on_embed_grad)
        return rows_f32(o.emb.w, idx)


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
    The schedule decides whether a step is EXACT (its clip factor comes from its own norm); how many backward
    passes an exact step takes is the trainer's (two, or one with RealTrainer.one_pass_clip or accumulation).

    Counters (cumulative, kept in checkpoints):
      exact_steps           steps clipped exactly by their own norm
      two_pass_steps        of those, the ones that ran two backward passes
      one_pass_exact_steps  of those, the ones that ran in one pass (held gradients, or accumulated sums)
      inexact_steps         one-pass steps without the exact clip (applied before the norm was known)
      clipped_steps         exact steps whose norm was over the threshold (the factor was below 1)
      missed                (step, norm) of the inexact steps whose norm was over the threshold
    A checkpoint from before these counters had only two_pass_steps, which then counted every exact step: it is read
    as exact_steps, and as two_pass_steps (it cannot tell the two kinds apart).
    """

    def __init__(self, clip=1.0, mode="global", passes="auto", patience=100, margin=0.8, max_patience=1600):
        assert mode in ("global", "none") and passes in ("auto", "two", "one")
        self.clip, self.mode, self.passes = float(clip), mode, passes
        self.patience, self.patience0, self.margin, self.max_patience = int(patience), int(patience), margin, max_patience
        self.state = "two"                   # only meaningful for passes == "auto"
        self.calm, self.steps = 0, 0
        self.exact_steps, self.two_pass_steps, self.one_pass_exact_steps = 0, 0, 0
        self.inexact_steps, self.clipped_steps = 0, 0
        self.missed, self.switches = [], []  # (step, norm) and (step, "one" | "two")

    def two_pass(self):
        if self.mode != "global" or self.passes == "one":
            return False
        return self.passes == "two" or self.state == "two"

    def update(self, gnorm, was_two, passes=None):
        """Record one finished step. was_two: the step was exact (the schedule asked for it); passes: the backward
        passes it ran (default 2 for an exact step, 1 otherwise). Returns "to_one", "to_two" or None."""
        step, self.steps = self.steps, self.steps + 1
        over = gnorm > self.clip
        event = None
        if was_two:
            self.exact_steps += 1
            if (passes or 2) == 2:
                self.two_pass_steps += 1
            else:
                self.one_pass_exact_steps += 1
            self.clipped_steps += int(over)
            if self.passes == "auto":
                self.calm = self.calm + 1 if gnorm <= self.margin * self.clip else 0
                if self.calm >= self.patience:
                    self.state, self.calm, event = "one", 0, "to_one"
        elif self.mode == "global" and over:
            self.inexact_steps += 1
            self.missed.append((step, float(gnorm)))
            if self.passes == "auto":
                self.state, self.calm, event = "two", 0, "to_two"
                self.patience = min(self.patience * 2, self.max_patience)
        elif self.mode == "global":
            self.inexact_steps += 1
        if event:
            self.switches.append((step, event[3:]))
        return event

    def record_exact(self, clipped):
        """Record one update clipped exactly from its gradient sums (accumulation, see RealTrainer): an exact step in
        one backward pass per micro-batch. The "auto" schedule does not move."""
        self.steps += 1
        if self.mode == "global":
            self.exact_steps += 1
            self.one_pass_exact_steps += 1
            self.clipped_steps += int(clipped)

    SETTINGS = ("clip", "mode", "passes", "margin")       # the recipe's part; the rest is the schedule's progress

    def state_dict(self):
        return {k: (list(v) if isinstance(v, list) else v) for k, v in vars(self).items()}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            setattr(self, k, list(v) if isinstance(v, list) else v)
        if "exact_steps" not in sd:          # before 0.1.2's counters: two_pass_steps counted every exact step
            self.exact_steps = int(sd.get("two_pass_steps", 0))
            self.one_pass_exact_steps = 0
            self.inexact_steps = max(0, int(sd.get("steps", 0)) - self.exact_steps)


# ----------------------------------------------------------------------------------------------
# The trainer
# ----------------------------------------------------------------------------------------------

def _skeleton(cfg):
    """The TernaryLM that RealTrainer.load fills from a checkpoint, without the float model a fresh TernaryLM is
    (4 bytes per weight on the host, randomly initialised, then quantized, only to be overwritten). Its ternary
    matrices and its embedding are meta tensors: no memory and no initialisation (the trainer gives each state a
    placeholder, see RealTrainer._latent). Norm gains and biases are allocated and left uninitialised: the
    checkpoint's are copied into them. The buffers a checkpoint does not hold are built as TernaryLM builds them:
    the rope tables (made on the CPU explicitly, so the meta device does not reach them) and the Hadamard
    matrices (rebuilt here). Any other buffer left on the meta device is an error, not a silent wrong value."""
    with torch.device("meta"):
        model = TernaryLM(cfg)
    return _fill_skeleton(model, "RealTrainer.load")


def _fill_skeleton(model, who):
    """A model built on the meta device -> the skeleton a trainer is loaded into (see _skeleton): ternary matrices and
    the embedding stay meta, other parameters are allocated uninitialised, Hadamard buffers are rebuilt."""
    big = {id(model.embed.weight)} | {id(m.weight) for m in model.modules() if isinstance(m, BitLinear)}
    for mod in model.modules():
        for k, p in list(mod._parameters.items()):
            if p is not None and p.is_meta and id(p) not in big:
                setattr(mod, k, nn.Parameter(torch.empty(p.shape, dtype=p.dtype), requires_grad=p.requires_grad))
        for k, b in list(mod._buffers.items()):
            if b is None or not b.is_meta:
                continue
            if not (isinstance(mod, BitLinear) and k == "h"):
                raise RuntimeError(f"{who}: buffer {k!r} of {type(mod).__name__} is not in a checkpoint "
                                   "and _skeleton does not know how to build it")
            mod.h = _hadamard_matrix(hadamard_block_size(mod.in_features))
    return model


def _check_format(sd):
    """A ValueError (not an assert, which python -O drops) unless sd is a RealTrainer checkpoint dict."""
    fmt = sd.get("format") if isinstance(sd, dict) else None
    if fmt != "tbt-real-v1":
        raise ValueError(f"not a RealTrainer checkpoint (format {fmt!r})")


class _Entry:
    __slots__ = ("name", "prefix", "module", "state", "lr_mult", "slot", "uses")


class RealTrainer:
    """Owns the training state of a TernaryLM in packed form and steps it. Not an nn.Module.

    model        a freshly built (or loaded) TernaryLM with float weights, on the CPU or already on `device`.
                 It is converted in place, one matrix at a time, and must not be used directly afterwards:
                 its BitLinear weights are gone and `model.embed` is replaced.
    seed         seeds the generator every stochastic rounding draws from (kept in checkpoints).
    amp          bf16 autocast for the forward pass, as train.py does on every device.
    accum        micro-batches per update (0.1.2). With accum > 1, `step` takes `accum` micro-batches; each one's
                 gradients are added into per-tensor sums (`GradAccumulator`), and after the last one every state
                 steps once from its sum, clipped exactly by the sum's global norm (one backward pass per
                 micro-batch; the clip schedule's two-pass mode is not needed and not used, and each such update
                 counts in the schedule as an exact step, see ClipSchedule.record_exact).
    accum_bits   precision of those sums, and of the sums a looped core's layers need within one backward pass:
                 32 (exact), 16, 8 or 4 bits (see tbt/accum.py). Held only during a step.
    one_pass_clip  a step the clip schedule wants exact runs as ONE backward pass instead of two (G5a of the low-bit
                 plan): each layer's weight gradient is held as the matmul gives it (bf16 under autocast; a looped
                 layer's as its sum), the global norm is taken from them as the measure pass takes it, and then every
                 state steps with the clip factor. The update is the two-pass update to the bit; the cost is the held
                 gradients during the step (2 bytes per ternary weight under autocast) instead of a second backward
                 pass. Applies to the exact steps of clip_passes="auto" and of the lagged clip; clip_passes="two"
                 keeps two backward passes, as asked. False: the two-pass exact clip everywhere.
    The remaining arguments are the recipe; the defaults are the candidate layout and train.py's defaults.

    A looped core (Config.loop_iters > 1) needs no argument: its layers' per-use gradients are summed (in
    `accum_bits`) during backward, and each layer steps once, after its last use.
    """

    def __init__(self, model: TernaryLM, device="cpu", seed=0, *, lat_bits=8, lat_beta1=0.9, beta2=0.95,
                 eps=1e-8, regrid_tol=0.05, m_round="sr", emb_m_round="sr", scale_dtype="bf16",
                 grad_clip=1.0, clip_mode="global", clip_passes="auto", clip_patience=100, clip_margin=0.8,
                 gate_lr_mult=1.0, gate_layers=(1, 2, 3), chunk=1024, pack=True, fuse=True, amp=True,
                 tern_chunk=None, emb_chunk=1 << 20, accum=1, accum_bits=32, one_pass_clip=True):
        cfg = model.cfg
        assert cfg.quant == "ternary", "the real path trains ternary models only"
        assert cfg.tie_embeddings and model.lm_head is None, "the real path covers the tied embedding only"
        if int(accum) < 1:
            raise ValueError("accum must be at least 1")
        if int(accum_bits) not in ACCUM_BITS:
            raise ValueError(f"accum_bits must be one of {ACCUM_BITS}")
        self.accum, self.accum_bits = int(accum), int(accum_bits)
        self.one_pass_clip = bool(one_pass_clip)          # G5a, see the class docstring
        self._literal_two = clip_passes == "two"           # asked for two backward passes: they are what it gets
        self.hyper = dict(seed=seed, lat_bits=lat_bits, lat_beta1=lat_beta1, beta2=beta2, eps=eps,
                          regrid_tol=regrid_tol, m_round=m_round, emb_m_round=emb_m_round, scale_dtype=scale_dtype,
                          grad_clip=grad_clip, clip_mode=clip_mode, clip_passes=clip_passes,
                          clip_patience=clip_patience, clip_margin=clip_margin, gate_lr_mult=gate_lr_mult,
                          gate_layers=tuple(gate_layers), chunk=chunk, pack=pack, fuse=fuse, amp=amp,
                          tern_chunk=tern_chunk, emb_chunk=emb_chunk, accum=self.accum, accum_bits=self.accum_bits,
                          one_pass_clip=self.one_pass_clip)
        self.model, self.cfg = model, cfg
        self.device = torch.device(device)
        self.chunk, self.pack, self.fuse, self.amp = chunk, pack, fuse, amp
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        # The gradient sums' stochastic rounding draws from a stream of its own, so that (a) the optimizer's draws
        # do not depend on accum_bits and (b) the two-pass clip can replay it: the measure pass and the apply pass
        # then round a looped layer's sum identically, and the norm measured is the norm of what is applied.
        self.accum_gen = torch.Generator(device=self.device)
        self.accum_gen.manual_seed(seed + _ACCUM_SEED)
        sdt = _DTYPES[scale_dtype]

        # train.py's order of parameters: the order clip_grad_norm_ stacks the per-tensor norms in
        self.order = [n for n, _ in model.named_parameters()]
        slot = {n: i for i, n in enumerate(self.order)}
        gate_names = ({f"blocks.{int(i)}.ffn.gate_up.weight" for i in gate_layers} if gate_lr_mult != 1.0 else set())

        self.layers, self._by_module = [], {}
        block_uses = cfg.block_uses()
        for prefix, m in model.named_modules():
            if not isinstance(m, BitLinear):
                continue
            e = _Entry()
            e.name, e.prefix, e.module, e.slot = prefix + ".weight", prefix, m, slot[prefix + ".weight"]
            e.uses = block_uses[int(prefix.split(".")[1])] if prefix.startswith("blocks.") else 1
            e.lr_mult = gate_lr_mult if e.name in gate_names else 1.0
            # one matrix at a time: the fp32 latent is moved, placed on its grid, and released
            e.state = PackedTernaryState.from_latent(
                self._latent(m.weight), lat_bits=lat_bits, betas=(lat_beta1, beta2), eps=eps,
                regrid_tol=regrid_tol, m_round=m_round, scale_dtype=sdt, generator=self.gen, chunk=tern_chunk)
            m.weight = None                                    # the float latent is gone from here on
            self.layers.append(e)
            self._by_module[m] = e
        # the fused steps' drift sums reach the host in one copy per step (G9): see _publish_drift
        self._drift_bank = DriftBank(len(self.layers), self.device) if self.device.type == "cuda" else None
        for i, e in enumerate(self.layers):
            if self._drift_bank is not None:
                e.state.attach_drift_bank(self._drift_bank, i)
        self.emb = PackedFP16State.from_tensor(
            self._latent(model.embed.weight), betas=(0.9, beta2), eps=eps, m_round=emb_m_round,
            scale_dtype=sdt, generator=self.gen, chunk=emb_chunk)
        self._emb_slot = slot["embed.weight"]
        model.embed = _PackedEmbedding(self)
        model.to(self.device)                                  # gains, biases, rope and Hadamard buffers
        model.train()

        # what is left on ordinary AdamW: norm gains and biases. train.py puts them in its no-decay group.
        self.small = [(n, p, slot[n]) for n, p in model.named_parameters()]
        assert all(p.dim() < 2 or n in getattr(self, 'extra_fp', ()) for n, p, _ in self.small), "an unconverted matrix is left in the model"
        self.opt = torch.optim.AdamW([{"params": [p for _, p, _ in self.small], "weight_decay": 0.0}],
                                     lr=1e-3, betas=(0.9, beta2), eps=eps, fused=True)
        self.clip = ClipSchedule(grad_clip, clip_mode, clip_passes, clip_patience, clip_margin)
        self._anchor = torch.zeros((), device=self.device, requires_grad=True)   # makes the lookup (_LookupFn) differentiable
        self._held = None
        self._clear_step()
        self._block_uses = block_uses                          # what e.uses was set from (see _sync_uses)
        self._norms, self._lr, self._wd = [], 0.0, 0.0
        self._sums, self._uses_seen = {}, {}                   # per-tensor gradient sums held during a step
        self.cb_order = []                                     # ternary matrices in the order backward reaches them
        self.steps_done = 0
        self.tokens_seen = 0                                   # target positions of every update so far (0.1.2)
        self.micro_batches_seen = 0                            # forward/backward passes over a batch so far
        self.gen_restored = True                               # False after loading a checkpoint from the other kind of device
        self.rebuild_ternary = True                            # see _ternary_source

    def _latent(self, w):
        """A float matrix of the model, on the device. A meta tensor (the skeleton `load` builds) gives zeros: a
        placeholder, one matrix at a time, that load_state_dict replaces before anything reads it."""
        return torch.zeros(w.shape, device=self.device) if w.is_meta else w.detach().to(self.device)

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

    def accum_bytes(self):
        """Largest storage the gradient sums take during a step, exactly as allocated (block padding included; they
        exist only during a step). Not included: each add's bounded workspace (tbt.accum.workspace_bytes) and the
        gradient each optimizer step consumes. With accum > 1: every ternary matrix and the embedding. Otherwise: the
        looped core's matrices, whose sums live from their first use's gradient to their last."""
        from .accum import storage_bytes
        if self.accum > 1:
            sizes = [e.state.numel for e in self.layers] + [self.emb.numel]
        else:
            sizes = [e.state.numel for e in self.layers if e.uses > 1]
        return sum(storage_bytes(n, self.accum_bits) for n in sizes)

    def step_memory(self):
        """What a step holds beyond the persistent state (bytes, each an upper bound over the step; they do not all
        peak at once): the gradient sums (accum_bytes), the weight gradients the one-pass exact clip holds until the
        norm is known (every ternary matrix in the matmul dtype: 2 bytes per weight under autocast, else 4; zero on
        steps that are not exact), the head's fp32 gradient of the embedding (vocab x d x 4, held through backward),
        and the largest fp32 gradient an optimizer step on the plain PyTorch path forms (the fused kernels form none).
        Activations and the allocator's reservations come on top; train_real.py logs peak allocated and reserved."""
        one_pass = (self.one_pass_clip and self.clip.mode == "global" and not self._literal_two and self.accum == 1
                    and self.clip.passes != "one")
        held = sum(e.state.numel for e in self.layers if e.uses == 1) * (2 if self.amp else 4) if one_pass else 0
        fused = all(e.state._use_kernel() for e in self.layers)
        return {"persistent_state": self.stored_bytes()["total"], "gradient_sums": self.accum_bytes(),
                "one_pass_held_gradients": held, "embedding_gradient_fp32": 4 * self.emb.numel,
                "optimizer_fp32_transient": 0 if fused else 4 * max(e.state.numel for e in self.layers)}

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

    def _sum_for(self, name, shape):
        acc = self._sums.get(name)
        if acc is None:
            # The kernels' random key depends on the update and the tensor only, so the two passes of an exact clip
            # (and a resumed run) round the same adds identically; the PyTorch path replays accum_gen instead.
            key = hashlib.blake2b(f"{int(self.hyper['seed'])}/{self.steps_done}/{name}".encode(), digest_size=8)
            acc = self._sums[name] = GradAccumulator(shape, self.accum_bits, self.device, self.accum_gen,
                                                     seed=(int.from_bytes(key.digest(), "little") % 2 ** 62) | 2 ** 62)
        return acc

    def _weight_grad_sink(self, m):
        """The sum layer m's backward may add its weight gradient into directly (see lean_forward), or None."""
        e = self._by_module[m]
        if self._phase == "accum" or e.uses > 1:
            return self._sum_for(e.name, e.state.shape)
        return None

    def _on_weight_grad(self, m, g):
        """Called from inside layer m's backward with its fresh [out, in] gradient, in the matmul's dtype (bf16 under
        autocast), once per use of the layer in the forward pass (a looped core's layers are called several times).
        It is not widened to fp32: the packed step reads bf16 as it is, takes the norm and the clip factor in the
        same kernel (G1), and the gradient sums add bf16 as they add fp32."""
        e = self._by_module[m]
        if self._phase == "accum":                             # micro-batch accumulation: everything waits for the end
            if g is not None:                                  # None: already added in the matmul (_weight_grad_sink)
                self._sum_for(e.name, g.shape).add(g)
            return
        if e.uses > 1:                                         # a looped layer: sum its uses, act on the last one
            seen = self._uses_seen.get(e.name, 0) + 1
            acc = self._sum_for(e.name, e.state.shape)
            if g is not None:
                acc.add(g)
            del g
            if seen < e.uses:
                self._uses_seen[e.name] = seen
                return
            self._uses_seen.pop(e.name, None)
            # the sum itself, not take()'s fp32 copy: the step reads it in its storage format (G7), the measure
            # pass takes its norm in place (at 32 bits the bits of _vnorm(take()); below, the kernel's own order)
            g = self._sums.pop(e.name)
        if self._phase == "hold":
            self._held[e.name] = g.take() if isinstance(g, GradAccumulator) else g.float()   # fp32, for tests
            self.cb_order.append(e.name)
            return
        if self._phase == "sum1":                              # one-pass exact clip: held as it is until the norm
            self._held1[e.name] = g
            return
        need = self._norms[e.slot] is None                     # pass 2 after a measure pass needs no norm
        if self._phase == "apply":
            # the norm (before the clip factor) and the factor itself are taken inside the step: no scaled copy,
            # no separate pass over g (bit-identical update; the norm sums in another order on the kernel path)
            n = e.state.step(g, self._lr * e.lr_mult, self._wd, consume_grad=True, coef=self._coef, norm=need)
            if need:
                self._norms[e.slot] = n
        elif need:
            if isinstance(g, GradAccumulator):
                self._norms[e.slot] = g.norm()
                g.free()
            else:
                self._norms[e.slot] = _vnorm(g, dtype=torch.float32)   # bf16 read as is; the bits of _vnorm(g.float())
        # g is dropped here: nothing else refers to it

    def _on_embed_grad(self, idx, dx):
        """Called from the lookup's backward, the last node of the pass, with the gradient of the looked-up
        rows. self._de is the head's fp32 gradient for the whole embedding, handed over by chunked_ce, times
        self._de_scale when that is not None (the head ran in fp16 and left the 1/n of the mean to this
        callback, K5: it goes into the update's coefficient and the norm here, so no pass over de applies it)."""
        de, sc, d = self._de, self._de_scale, dx.shape[-1]
        flat, rows = idx.reshape(-1), dx.reshape(-1, d).float()
        if sc is not None:
            rows = rows / sc                                   # the rows join the unscaled sum: [tokens, d], small
        if self._phase == "accum":
            self._sum_for("embed.weight", de.shape).add(_add_rows(de, flat, rows), alpha=1.0 if sc is None else sc)
            return
        if self._phase == "sum1":                              # one-pass clip: the head's fp32 gradient is the sum
            self._de1 = (_add_rows(de, flat, rows), sc)
            return
        if self._phase == "measure":
            # The trainer owns the head's gradient (nothing in the graph reads it again), so the sum is formed in
            # place, measured, and kept for the apply pass, whose lookup backward delivers the same rows again
            # (same graph, same gradients) and adds nothing: no second fp32 embedding is formed for the measure.
            # An unscaled sum is scaled here, in place (one pass, on two-pass steps only), so that the exact clip
            # measures and applies the very tensor gradients() would hold (test_real.py section 3, bit for bit).
            _add_rows(de, flat, rows)
            if sc is not None:
                de.mul_(sc)
                self._de_scale = None
            self._norms[self._emb_slot] = _vnorm(de)
            self._de_summed = True
            return
        if not self._de_summed:
            _add_rows(de, flat, rows)                          # dense head gradient + sparse lookup gradient
        if self._phase == "hold":
            self._held["embed.weight"] = de if sc is None else de.mul_(sc)
            return
        need = self._norms[self._emb_slot] is None             # one pass: the norm of the sum itself
        # train.py: the embedding is in the no-decay group. The head's 1/n (prescale), the norm and the clip factor
        # are taken in the step's kernel (G2, K5): no pass over de for any of them, and the same roundings as
        # scaling, measuring and clipping it one after the other.
        n = self.emb.step(de, self._lr, 0.0, consume_grad=True, coef=self._coef, norm=need, prescale=sc)
        if need:
            self._norms[self._emb_slot] = n

    # -- one step -------------------------------------------------------------------------------

    def _take_head_grad(self, de, scale=None):
        """chunked_ce's on_embed_grad: the head's fp32 [vocab, d] gradient of the loss (times `scale` when that is
        not None, see chunked_ce), now the trainer's."""
        self._de, self._de_scale = de, scale

    _take_head_grad.takes_scale = True

    def _forward(self, x, y, reduction="mean"):
        self._de, self._de_scale, self._de_summed = None, None, False
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            loss = lean_forward(self.model, x, y, chunk=self.chunk, pack=self.pack, fuse=self.fuse,
                                ternary_source=self._ternary_source, on_weight_grad=self._on_weight_grad,
                                on_embed_grad=self._take_head_grad, reduction=reduction,
                                weight_grad_sink=self._weight_grad_sink)
        assert type(loss.grad_fn).__name__ == "_ChunkedCEFnBackward", "lean_forward no longer ends in chunked_ce"
        de = self._de
        assert de is not None and tuple(de.shape) == self.emb.shape and de.dtype == torch.float32
        return loss

    def _check_gnorm(self, gnorm, applied):
        """Stop on a gradient that would put inf or NaN into the optimizer state. Above about 1.8e19 one element's
        square overflows the fp32 second moment, so norms above GNORM_LIMIT are refused as well."""
        if math.isfinite(gnorm) and gnorm <= GNORM_LIMIT:
            return
        # nothing of the refused step may linger: not the sums, not the gains' and biases' .grad (the next step's
        # backward would add onto them), not the head's gradient
        self._drop_sums()
        self._clear_step()
        done =("weights were already updated inside backward on this step; resume from the last checkpoint"
                if applied else "nothing was updated on this step")
        raise FloatingPointError(f"gradient norm {gnorm!r} at step {self.steps_done} is not finite or above "
                                 f"{GNORM_LIMIT:g}; {done}")

    def _total_norm(self):
        # exactly what clip_grad_norm_ computes: the norm of the stacked per-tensor norms, in parameter order
        return _vnorm(torch.stack([n for n in self._norms if n is not None]))

    def _small_norms(self):
        # One vector_norm per tensor, not torch._foreach_norm: on CUDA the batched kernel adds the squares in another
        # order, and the exact clip's norm is clip_grad_norm_(foreach=False)'s to the bit (test_real.py section 3).
        for _, p, slot in self.small:
            if p.grad is not None:
                self._norms[slot] = _vnorm(p.grad)

    def _scale_small_grads(self, c):
        """Multiply every gain's and bias's .grad by c (a number or a 0-dim tensor), one multi-tensor launch."""
        grads = [p.grad for _, p, _ in self.small if p.grad is not None]
        if grads:
            torch._foreach_mul_(grads, c)

    def _publish_drift(self):
        """After a step's updates: the fused steps' drift sums to the host, one copy and one event for all of them."""
        if self._drift_bank is not None:
            self._drift_bank.publish()

    def _count_tokens(self, n, micro=1):
        if self.tokens_seen is not None:                       # None: loaded from a checkpoint that did not count
            self.tokens_seen += int(n)
        self.micro_batches_seen += int(micro)

    def _micro_batches(self, x, y):
        """The `accum` micro-batches of one update, as an iterator of (x, y): two lists of tensors (taken pairwise;
        exactly `accum` of them), one batch (split along its first dimension into `accum` equal parts), or, with y
        None, an iterable of (x, y) pairs, from which exactly `accum` are taken one at a time, so that the caller
        can build each micro-batch when it is needed (an endless iterator is fine; one that ends early is an
        error, raised before anything is updated)."""
        if y is None:
            return itertools.islice(iter(x), self.accum)
        if isinstance(x, (list, tuple)):
            if not len(x) == len(y) == self.accum:
                raise ValueError(f"an update takes {self.accum} micro-batches, got {len(x)} inputs and {len(y)} targets")
            return iter(list(zip(x, y)))
        if x.shape[0] % self.accum:
            raise ValueError(f"a batch of {x.shape[0]} does not split into {self.accum} micro-batches")
        return iter(list(zip(x.chunk(self.accum), y.chunk(self.accum))))

    def _drop_sums(self):
        self._sums, self._uses_seen = {}, {}
        for _, p, _ in self.small:
            p.grad = None

    def _clear_step(self):
        """Forget what a step holds between its passes: the head's fp32 [vocab, d] gradient, the phase, the clip
        factor. Called at the end of every step and on every way out of one (a refused step, or an error such as
        an out-of-memory raised in backward), so that nothing the size of the embedding outlives the step."""
        self._de, self._de_scale, self._de_summed, self._phase, self._coef = None, None, False, None, None
        self._de1, self._held1 = None, {}

    def _abandon_step(self):
        """A step left by an exception: drop the sums, the gains' and biases' .grad and the step's buffers."""
        self._drop_sums()
        self._clear_step()

    def _sync_uses(self):
        """Each layer's use count from the live config. The forward runs `cfg.block_order()` as it is now, and
        `loop_iters` may be changed between steps (Config: inference may run the core a different number of
        times); a stale count would leave a looped layer unstepped (fewer uses) or step it mid-graph (more)."""
        uses = self.cfg.block_uses()
        if uses != self._block_uses:
            for e in self.layers:
                e.uses = uses[int(e.prefix.split(".")[1])] if e.prefix.startswith("blocks.") else 1
            self._block_uses = uses

    def _step_accum(self, x, y, lr, wd):
        """One update from `accum` micro-batches (see the class docstring). Each micro-batch's loss is the SUM over
        its valid targets (those not equal to -100, chunked_ce's ignore_index), so every gradient that enters the sums
        is a sum too, and a micro-batch with no valid target adds exactly nothing; after the last one everything is
        divided by the total number of valid targets. That is the gradient of the mean loss over every target of the
        update, as one batch would give it, whatever the sizes of the micro-batches and however they are masked. An
        update with no valid target at all is refused (ValueError) before anything is updated. The counts stay on the
        device: the update reads back from it once, at the end. The order of the steps (and so of the random draws)
        is the order backward first reached each matrix, then the embedding, then gains and biases."""
        micro = self._micro_batches(x, y)
        self._lr, self._wd, self._coef = lr, wd, None
        self._drop_sums()
        accum_state = self.accum_gen.get_state()               # a refused update leaves the sums' stream as it was
        for g in self.opt.param_groups:
            g["lr"] = lr
        loss_sum = total = None
        n_micro = n_tok = 0
        self._phase = "accum"
        try:
            for xi, yi in micro:
                w = (yi != -100).sum().to(torch.float32)
                loss = self._forward(xi, yi, reduction="sum")
                loss.backward()                                # gains and biases: autograd sums their .grad
                loss_sum, total = (loss.detach(), w) if total is None else (loss_sum + loss.detach(), total + w)
                del loss
                self._de = None
                n_micro += 1
                n_tok += yi.numel()
            if n_micro < self.accum:
                raise ValueError(f"an update takes {self.accum} micro-batches; the iterator gave {n_micro}")
        except BaseException:
            loss = None                                        # the graph goes now, not when the caller drops the error
            self._abandon_step()                               # nothing was updated; the trainer stays usable
            self.accum_gen.set_state(accum_state)
            raise
        finally:
            self._phase = None
        try:
            return self._apply_accum(loss_sum, total, n_micro, n_tok, accum_state, lr, wd)
        except BaseException:
            self._abandon_step()
            raise

    def _apply_accum(self, loss_sum, total, n_micro, n_tok, accum_state, lr, wd):
        """The second half of _step_accum: the norm of the summed gradient, the clip and every state's step."""
        inv = 1.0 / total.clamp(min=1.0)
        self._norms = [None] * len(self.order)
        by_name = {e.name: e for e in self.layers}
        for name, acc in self._sums.items():
            self._norms[self._emb_slot if name == "embed.weight" else by_name[name].slot] = acc.norm() * inv
        self._scale_small_grads(inv)
        self._small_norms()
        total_norm = self._total_norm()
        loss_val, gnorm, n_valid = torch.stack((loss_sum * inv, total_norm, total)).tolist()   # the one host read
        if n_valid == 0:
            self._drop_sums()
            self.accum_gen.set_state(accum_state)
            raise ValueError(f"step {self.steps_done}: the update has no target tokens (every target is -100); "
                             "nothing was updated")
        try:
            self._check_gnorm(gnorm, applied=False)            # drops the sums if it refuses
        except FloatingPointError:
            self.accum_gen.set_state(accum_state)
            raise
        scale, clipped = inv, False
        if self.clip.mode == "global":
            coef = (self.clip.clip / (total_norm + 1e-6)).clamp(max=1.0)
            clipped = gnorm + 1e-6 > self.clip.clip                # coef < 1, from the number already read
            if clipped:
                self._coef = coef
                scale = inv * coef
        self.cb_order = [n for n in self._sums if n != "embed.weight"]
        # Each state steps from its sum as stored (G7): the fused kernel decodes the 32/16/8/4-bit sum in registers
        # and applies the scale there (G1), the very values take() would have written as an fp32 tensor, so the
        # update is bit-identical with no [out, in] fp32 copy; the plain paths take() it.
        for name in self.cb_order:
            e = by_name[name]
            e.state.step(self._sums.pop(name), lr * e.lr_mult, wd, consume_grad=True, coef=scale)
        acc = self._sums.pop("embed.weight", None)
        if acc is not None:
            self.emb.step(acc, lr, 0.0, consume_grad=True, coef=scale)
            del acc
        if self._coef is not None:
            self._scale_small_grads(self._coef)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._publish_drift()
        self._sums, self._coef = {}, None
        self.clip.record_exact(clipped)
        self.steps_done += 1
        self._count_tokens(n_tok, n_micro)
        return {"loss": loss_val, "gnorm": gnorm, "passes": 1, "clipped": clipped, "missed": False,
                "event": None, "micro_batches": n_micro, "exact": True}

    def _step_one_pass(self, x, y, lr, wd):
        """An exact-clip step in one backward pass (see one_pass_clip): every weight gradient held as it comes, the
        norm from them as the measure pass takes it, then every state's step with the clip factor."""
        self._drop_sums()
        self._lr, self._wd, self._coef = lr, wd, None
        self._norms = [None] * len(self.order)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self._de1, self._held1 = None, {}
        self._phase = "sum1"
        loss = None
        try:
            loss = self._forward(x, y)
            loss.backward()
        except BaseException:
            loss = None
            self._de1, self._held1 = None, {}
            self._abandon_step()
            raise
        finally:
            self._phase = None
        held, self._held1 = self._held1, {}
        try:
            by_name = {e.name: e for e in self.layers}
            for name, g in held.items():
                self._norms[by_name[name].slot] = (g.norm() if isinstance(g, GradAccumulator)
                                                   else _vnorm(g, dtype=torch.float32))
            de, sc = self._de1 if self._de1 is not None else (None, None)
            self._de1 = None
            if de is not None:                                 # as the measure pass: scaled in place, then measured
                if sc is not None:
                    de.mul_(sc)
                self._norms[self._emb_slot] = _vnorm(de)
            self._small_norms()
            total = self._total_norm()
            coef = (self.clip.clip / (total + 1e-6)).clamp(max=1.0)
            gnorm, loss_val = torch.stack((total, loss.detach().float())).tolist()      # the one host read
            del loss
            self._check_gnorm(gnorm, applied=False)            # nothing was updated
            clipped = bool(coef < 1.0)
            self._coef = coef if clipped else None
            self.cb_order = list(held)
            for name in self.cb_order:
                e = by_name[name]
                e.state.step(held.pop(name), lr * e.lr_mult, wd, consume_grad=True, coef=self._coef)
            if de is not None:
                self.emb.step(de, lr, 0.0, consume_grad=True, coef=self._coef)
                del de
            if clipped:
                self._scale_small_grads(coef)
        except BaseException:
            held.clear()
            self._abandon_step()
            raise
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._publish_drift()
        self._clear_step()
        out = {"loss": loss_val, "gnorm": gnorm, "passes": 1, "clipped": clipped, "missed": False, "exact": True}
        out["event"] = self.clip.update(gnorm, True, passes=1)  # an exact step, in one backward pass
        self.steps_done += 1
        self._count_tokens(y.numel())
        return out

    def step(self, x, y, lr, wd):
        """One training step on one batch (with accum > 1: on `accum` micro-batches, see _step_accum). lr and wd
        are this step's values from the schedule. Returns {"loss", "gnorm", "passes", "clipped", "missed", "event", "exact"}
        ("exact": the clip factor came from this step's own norm: two passes, or one with one_pass_clip)."""
        self._sync_uses()
        if self.accum > 1:
            return self._step_accum(x, y, lr, wd)
        if self.one_pass_clip and self.clip.mode == "global" and not self._literal_two and self.clip.two_pass():
            return self._step_one_pass(x, y, lr, wd)
        self._drop_sums()                                      # no gain or bias brings a .grad into the step
        two = self.clip.two_pass()
        accum_state = self.accum_gen.get_state() if two else None
        self._lr, self._wd, self._coef = lr, wd, None
        self._norms = [None] * len(self.order)
        for g in self.opt.param_groups:
            g["lr"] = lr
        loss = None
        try:
            loss = self._forward(x, y)
            clipped = False
            if two:
                self._phase = "measure"
                loss.backward(retain_graph=True)               # every weight gradient is measured and dropped
                self._small_norms()
                total = self._total_norm()
                coef = (self.clip.clip / (total + 1e-6)).clamp(max=1.0)
                # one host sync for the norm (the schedule needs the number) and the loss (known since the forward)
                gnorm, loss_val = torch.stack((total, loss.detach().float())).tolist()
                self._check_gnorm(gnorm, applied=False)        # before the apply pass: the state is untouched
                clipped = bool(coef < 1.0)
                self._coef = coef if clipped else None
                for _, p, _ in self.small:
                    p.grad = None
                self._sums, self._uses_seen = {}, {}
                self.accum_gen.set_state(accum_state)          # the looped layers' sums round as in the measure pass
                self._phase = "apply"
                loss.backward()                                # same graph, same gradients; now applied
                if clipped:
                    self._scale_small_grads(coef)
            else:
                self._phase = "apply"
                loss.backward()
                self._small_norms()
                gnorm, loss_val = torch.stack((self._total_norm(), loss.detach().float())).tolist()   # one host read
                self._check_gnorm(gnorm, applied=True)
        except BaseException:
            loss = None                                        # the graph goes now, not when the caller drops the error
            if two and self._phase != "apply":
                self.accum_gen.set_state(accum_state)          # nothing was applied: nor is the sums' stream moved
            self._abandon_step()
            raise
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._publish_drift()
        out = {"loss": loss_val, "gnorm": gnorm, "passes": 2 if two else 1, "clipped": clipped,
               "missed": (not two) and self.clip.mode == "global" and gnorm > self.clip.clip, "exact": two}
        del loss
        self._clear_step()
        out["event"] = self.clip.update(gnorm, two)
        self.steps_done += 1
        self._count_tokens(y.numel())
        return out

    # -- gradients held in memory: for tests and diagnostics only ---------------------------------

    def gradients(self, x, y):
        """(loss, {parameter name: fp32 gradient}) for every parameter, all held at once. This is what the
        fused step avoids; it exists so tests can compare against clip_grad_norm_ and plain autograd."""
        self._sync_uses()
        self._phase, self._held, self.cb_order = "hold", {}, []
        self._sums, self._uses_seen = {}, {}
        try:
            loss = self._forward(x, y)
            loss.backward()
            held = self._held
        finally:
            self._held = None
            self._clear_step()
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
        self._publish_drift()
        self.steps_done += 1

    # -- evaluation: the arithmetic of PackedBitLinear, straight from the packed states ------------

    @torch.no_grad()
    def eval_terns(self):
        """What each layer's eval matmul reads, to reuse across eval batches. On CUDA with Triton, for layers with
        activation codes (act_bits <= 8): (latent codes, threshold), the state's own int8 codes, decoded in the
        integer kernel's registers (tbt/tern_kernels.py), so evaluation holds no copy of any weight. Otherwise the
        int8 ternary codes (1 byte per weight)."""
        out = {}
        for e in self.layers:
            st = e.state
            if (e.module.act_bits <= 8 and st.codes.dtype == torch.int8 and self.device.type == "cuda"
                    and _TK.available(self.device)):
                out[e.module] = (st.codes, st.ternary_threshold())
            else:
                out[e.module] = st.ternary()
        return out

    def _eval_layer(self, m, x, tern):
        """PackedBitLinear.forward's arithmetic (exact integer matmul, then the scales), so the same numbers; the
        matmul itself runs on int8 codes where it can (_codes_matmul) instead of fp32 copies of them."""
        dtype = x.dtype
        x = m.norm(x).float()
        if m.use_hadamard:
            x = apply_hadamard(x, m.h)
        if m.act_bits < 16:
            xq, xs = act_quant(x, m.act_bits)
        else:
            xq, xs = x, torch.ones_like(x[..., :1])
        # integer-valued operands, multiplied exactly (int8 x int8 -> int32 where it can run, else in fp32 with
        # autocast off); under autocast the rotation above hands over bf16 codes, which both hold exactly
        if isinstance(tern, tuple):      # latent codes + threshold: the integer kernel, the same arithmetic
            y = _TK.tern_matmul(xq.to(torch.int8), tern[0], xs, self._by_module[m].state.scale(), tern[1],
                                out_dtype=torch.float32)
        else:
            y = _codes_matmul(xq, tern, m.act_bits) * (xs * self._by_module[m].state.scale())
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
            cos, sin = model.rope(t)
            for i in self.cfg.block_order():
                blk = model.blocks[i]
                at, ff = blk.attn, blk.ffn
                b, t, c = x.shape
                q, k, v = at.split(self._eval_layer(at.qkv, x, terns[at.qkv]))
                q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
                y = attend(q, k, v, at.window)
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
            if st.codes.dtype == torch.int8:
                # |latent| = (|j + 0.5| - 0.5 + 0.5) * s with one s per tensor: every statistic below follows from
                # a histogram of the level index, which reads 1 byte per weight and forms no float copy. Max, the
                # (lower) median, the share above 10 x median, the zeros and the edge are exact; the mean sums
                # the same values in another order.
                h = torch.bincount(st._absidx().flatten(), minlength=st.n)[:st.n].double()
                cnt = h.sum()
                lev = (torch.arange(st.n, device=h.device, dtype=torch.float32) + 0.5) * st.s.float()  # |latent| per index
                cum = h.cumsum(0)
                k = (int(cnt.item()) - 1) // 2                                   # torch.median: the lower middle
                med = lev[int(torch.searchsorted(cum, torch.tensor(k + 1.0, dtype=cum.dtype, device=cum.device)))]
                med = med.clamp_min(1e-12)
                top = lev[int((h > 0).nonzero().max())]
                zero.append(float(h[: int(st.ternary_threshold()) + 1].sum() / cnt))
                edge.append(float(h[st.n - 1] / cnt))
                stats = (float((h * lev.double()).sum() / cnt), (top / med).item(), float(h[lev > 10 * med].sum() / cnt))
            else:
                zero.append((st.ternary() == 0).float().mean().item())
                edge.append((st._absidx() == st.n - 1).float().mean().item())
                w = st.latent().abs_().flatten()
                med = w.median().clamp_min(1e-12)
                stats = (w.mean().item(), (w.max() / med).item(), (w > 10 * med).float().mean().item())
                del w
            for k_, suffix in kinds.items():
                if e.prefix.endswith(suffix):
                    acc[k_].append(stats)
        mean = lambda v: sum(v) / max(1, len(v))  # noqa: E731
        ws = {k: [round(mean([a[0] for a in v]), 6), round(mean([a[1] for a in v]), 2), round(mean([a[2] for a in v]), 5)]
              for k, v in acc.items() if v}
        return {"wstats": ws, "zero_frac": mean(zero), "lat_edge": mean(edge), "regrids": self.regrids}

    # -- checkpoint -----------------------------------------------------------------------------

    def state_dict(self):
        return {"format": "tbt-real-v1", "cfg": self.cfg.to_dict(), "hyper": dict(self.hyper),
                "tern": {e.name: e.state.state_dict() for e in self.layers}, "emb": self.emb.state_dict(),
                "small": {n: p.detach() for n, p, _ in self.small}, "opt": self.opt.state_dict(),
                "gen": self.gen.get_state(), "accum_gen": self.accum_gen.get_state(), "gen_device": self.device.type, "clip": self.clip.state_dict(),
                "cb_order": list(self.cb_order), "steps_done": self.steps_done,
                "tokens_seen": self.tokens_seen, "micro_batches_seen": self.micro_batches_seen}

    def save(self, path, **extra):
        torch.save({**self.state_dict(), **extra}, path)

    @torch.no_grad()
    def load_state_dict(self, sd):
        """Take over a checkpoint dict. The packed states adopt the dict's tensors (moved to the device one
        at a time, each replacing the trainer's own), so a dict must go into one trainer only and not be used
        afterwards: load another trainer from a fresh `torch.load` or a `copy.deepcopy` of it. The same
        holds for `state_dict()`, which returns the live tensors. A dict loaded to the CPU (as `load` does)
        keeps the device from holding a second copy of the state during the load; one loaded straight to the
        device holds it twice until the load is done. The clip settings stay this trainer's; the clip
        schedule's progress comes from the checkpoint."""
        _check_format(sd)
        for e in self.layers:
            e.state.load_state_dict(sd["tern"][e.name])
        self.emb.load_state_dict(sd["emb"])
        for n, p, _ in self.small:
            p.copy_(sd["small"][n])
        # a copy: the optimizer keeps the very tensors it is handed, and a dict loaded into two trainers
        # (or still held by the caller) must not share AdamW moments with either. Gains and biases only.
        self.opt.load_state_dict(copy.deepcopy(sd["opt"]))
        # The schedule's progress comes from the checkpoint; its settings stay this trainer's (self.hyper, which
        # `load(**override)` may have changed), so that hyper and the schedule never disagree.
        c = self.clip
        keep, patience0 = {k: getattr(c, k) for k in c.SETTINGS}, c.patience0
        c.load_state_dict(sd["clip"])
        for k, v in keep.items():
            setattr(c, k, v)
        if c.patience0 != patience0:                           # a new patience starts over; an unchanged one keeps
            c.patience = c.patience0 = patience0               # its doublings
        self.cb_order, self.steps_done = list(sd["cb_order"]), sd["steps_done"]
        self.tokens_seen = sd.get("tokens_seen")               # None from a 0.1.1 checkpoint: the caller may estimate
        # an older checkpoint did not count micro-batches: its updates times its accumulation count
        self.micro_batches_seen = int(sd.get("micro_batches_seen", int(sd["steps_done"]) * int(sd["hyper"].get("accum", 1))))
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
        # the gradient sums' stream (0.1.2; absent from 0.1.1 checkpoints): restored the same way
        acc = sd.get("accum_gen")
        if acc is not None and same_kind and acc.cpu().numel() == self.accum_gen.get_state().numel():
            self.accum_gen.set_state(acc.cpu())
        else:
            self.accum_gen.manual_seed(int(self.hyper["seed"]) + _ACCUM_SEED + 1_000_003 * (int(sd["steps_done"]) + 1))

    @classmethod
    def load(cls, ckpt, device="cpu", **override):
        """Rebuild a trainer from a checkpoint (a path or the loaded dict). `override` replaces recipe
        arguments that do not change the stored layout (clip settings, chunk sizes, amp). A path is read to the
        CPU with `weights_only=True` (no pickled code runs), and the tensors move to `device` one at a time;
        a caller that loads the dict itself should do the same (see load_state_dict). No float model is built:
        the trainer starts from a skeleton (see _skeleton) whose states are placeholders until the checkpoint's
        tensors replace them."""
        if isinstance(ckpt, (str, bytes)) or hasattr(ckpt, "__fspath__"):
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        else:
            sd = ckpt
        _check_format(sd)
        hyper = {**sd["hyper"], **override}
        seed = hyper.pop("seed")
        tr = cls(_skeleton(Config.from_dict(sd["cfg"])), device=device, seed=seed, **hyper)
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
        if self.accum > 1:                    # the sums are held: the clip is exact in one pass anyway
            return RealTrainer.step(self, x, y, lr, wd)
        self._lag_init()
        self._sync_uses()
        self._drop_sums()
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
        loss = None
        try:
            loss = self._forward(x, y)
            self._phase = "apply"
            loss.backward()                   # every norm is taken before the scaling, see _on_weight_grad
            self._small_norms()
            # the norm and the loss in one host read (G9: each .item() is a synchronize of its own)
            gnorm, loss_val = torch.stack((self._total_norm(), loss.detach().float())).tolist()
            self._check_gnorm(gnorm, applied=True)
        except BaseException:
            loss = None
            self._abandon_step()
            raise
        if c < 1.0:
            self._scale_small_grads(c)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._publish_drift()
        spike = gnorm > 1.5 * ref and gnorm > self.clip.clip
        self.spikes += int(spike)
        self.lagged_steps += 1
        out = {"loss": loss_val, "gnorm": gnorm, "passes": 1, "clipped": c < 1.0, "missed": spike, "event": None,
               "exact": False}
        del loss
        self._clear_step()
        self._recent.append(gnorm)
        self.steps_done += 1
        self._count_tokens(y.numel())
        return out


@torch.no_grad()
def load_exported(path, device="cpu"):
    """An exported tbt-packed2-v1 file -> a packed inference TernaryLM in eval mode (as generate.py loads it:
    `weights_only=True`, so no pickled code in the file runs)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not str(ck.get("format", "")).startswith("tbt-packed2"):
        raise ValueError(f"not a packed export (format {ck.get('format')!r})")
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
