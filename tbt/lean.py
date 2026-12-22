"""Lean backward passes: the same gradients as autograd, with far less kept alive between forward and backward.

Autograd keeps, for every BitLinear, two fp32 intermediates of the RMSNorm and the float input of the
matmul, and for the loss a tokens x vocabulary fp32 matrix. The functions here keep instead:

  lean_bitlinear   a reference to the layer input (not a copy), the activation codes as int8 (optionally two
                   4-bit codes per byte) and two fp32 scalars per token (quantizer scale, inverse rms).
                   Everything else the backward needs, including the RMSNorm derivative, is recomputed.
  relu2_gate       relu(gate)^2 * up, keeping only references to gate and up.
  lean_rmsnorm     the final norm, keeping a reference to its input and one scalar per token.
  chunked_ce       tied head + cross-entropy, chunk by chunk. The gradients for h and for the embedding are
                   computed during the forward call and stashed, so no tokens x vocabulary tensor outlives
                   one chunk.
  lean_forward     a whole TernaryLM forward through these pieces, using the model's own parameters.
                   With recompute=True each block keeps only its input and is run a second time when backward
                   reaches it, so the per-layer values above exist for one block at a time.

The arithmetic is the training path of `BitLinear` / `TernaryLM`, in the same dtypes and the same order.
Nothing here is lossy. (One exception, by choice: a weight gradient that lean_forward's `weight_grad_sink` adds
inside the matmul kernel is summed from the fp32 products, not from the bf16-rounded output of the GEMM autograd
runs; it is the more precise of the two, but not the same bits.)

Weight gradient. `lean_bitlinear` takes the ternary codes and the layer scale as inputs, so they can come
from a float latent today and from packed codes later. The weight gradient goes to exactly one place:
  on_weight_grad(grad)   if a callback is given: it receives the [out, in] gradient in the dtype the matmul ran in
                         (bf16 under bf16 autocast, else fp32; None if the callback carries a `dw_sink` that already
                         took it, see lean_forward's weight_grad_sink), returns nothing, and autograd gets no weight
                         gradient (the tensor is freed when the callback returns). Not widened to fp32 here: that
                         copy (4 bytes per weight written, then read again by the consumer) is what a packed
                         optimizer step that reads bf16 directly avoids (tbt/packed_opt.py, G1 of the low-bit plan);
                         widening bf16 to fp32 is exact, so a consumer that wants fp32 loses nothing by doing it;
  latent.grad            otherwise, if the float latent is passed (straight-through, as in BitLinear);
  nowhere                otherwise (the GEMM is skipped).

`ste_arith`. BitLinear builds its matmul operands with a straight-through expression, x + (q*s - x), which
in floating point is not exactly q*s: it can be one ulp off. With `ste_arith=True` (the default whenever the
float latent is passed) the forward evaluates the same expressions, so the layer output is bit-identical
to BitLinear's on the same device. With `ste_arith=False` (the only choice once there is no float latent)
the operands are the exact products codes * scale; the output then differs from BitLinear's in the last bit.
"""
from __future__ import annotations

import gc
import os
import types
import warnings
from functools import partial

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import fused_kernels as _FK
from . import int_backward as _IB
from . import tern_kernels as _TK
from .model import TernaryLM, _apply_rope, attend
from .quant import EPS as QUANT_EPS
from .quant import BitLinear, act_quant, apply_hadamard, ste, ternary_quant

__all__ = ["ternary_codes", "pack_nibbles", "unpack_nibbles", "lean_bitlinear", "lean_layer", "relu2_gate",
           "lean_rmsnorm", "chunked_ce", "lean_forward", "saved_for_backward", "configure", "fast_info"]


# ----------------------------------------------------------------------------
# Switches, and the compiled ("fast") path
# ----------------------------------------------------------------------------
# fast       run the pure-tensor arithmetic of the layer, the final norm and the head chunk through
#            torch.compile, so each elementwise chain becomes a few fused kernels. The autograd functions,
#            what they keep, and the callbacks stay as they are. Off by default.
# recompute  the default of lean_forward(recompute=...).
# Both can be set from the environment (TBT_LEAN_FAST=1, TBT_LEAN_RECOMPUTE=1, TBT_LEAN_BACKEND=inductor)
# so that a caller that does not pass them, such as tbt/real.py, picks them up unchanged.

def _env_on(name):
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "off")


# verify     the compiled code is not trusted blindly: on this machine the GPU backend of torch.compile produced
#            wrong 4-bit codes for one layer configuration (measured 2026-11-22).
#            "first" (default): the first time a compiled function sees a combination of input shapes and
#            dtypes, the default arithmetic is run on the same inputs and the two results are compared; if
#            they differ by more than rounding, that function is switched back to the default arithmetic for
#            good, with a warning. "always": every call is compared (diagnosis; about twice the time).
#            "off": never. TBT_LEAN_VERIFY sets it from the environment.

# ffn_unsplit  hand the down layer the unsplit gate_up output (G4 of the low-bit plan; see _gate_up). Off by default:
#             it saves autograd's SplitBackward concatenation (2.5 GB per backward pass at 490M), but the compiled
#             backward then returns one [tokens, 2 x ffn] gradient, and inductor does not fuse the two halves' stores
#             into the norm-backward reduction as it does for two separate outputs: it writes an fp32 dx and makes a
#             second pass. Measured at 490M (RTX 5060 Ti, one down layer, 4,096 tokens): backward 2.50 ms split
#             (SplitBackward included) against 2.8-3.2 ms unsplit (cat, a written-into buffer, or a pointwise cat all
#             alike), and the whole step 20 ms slower. Worth switching on with a hand-written norm-backward kernel
#             (K2) that stores both halves itself. TBT_LEAN_FFN_UNSPLIT=1 sets it from the environment.
_CFG = {"fast": _env_on("TBT_LEAN_FAST"), "recompute": _env_on("TBT_LEAN_RECOMPUTE"),
        "int_mm": os.environ.get("TBT_LEAN_INT_MM", "1").strip().lower() not in ("0", "false", "no", "off"),
        "attn": os.environ.get("TBT_LEAN_ATTN", "default").strip().lower() or "default",
        "fused_prep": os.environ.get("TBT_LEAN_FUSED_PREP", "1").strip().lower() not in ("0", "false", "no", "off"),
        "grad_mm": os.environ.get("TBT_LEAN_GRAD_MM", "bf16").strip().lower() or "bf16",
        "fused_ffn_bwd": os.environ.get("TBT_LEAN_FUSED_FFN_BWD", "1").strip().lower() not in ("0", "false", "no",
                                                                                              "off"),
        "rebuild": None,                                 # set below from TBT_LEAN_REBUILD (see rebuild_sites)
        "rebuild_blocks": None,
        "ffn_unsplit": _env_on("TBT_LEAN_FFN_UNSPLIT"),
        "backend": os.environ.get("TBT_LEAN_BACKEND", "inductor"),
        "verify": os.environ.get("TBT_LEAN_VERIFY", "first").strip().lower() or "first"}
assert _CFG["verify"] in ("first", "always", "off"), "TBT_LEAN_VERIFY must be first, always or off"

REBUILD_SITES = ("attention", "resid", "ffn")
_SITE_ALIASES = {"attention": "attention", "attn": "attention", "qkv": "attention", "resid": "resid",
                 "residual": "resid", "ffn": "ffn", "gate_up": "ffn"}


def rebuild_sites(spec):
    """A rebuild policy -> the frozenset of sites rebuilt in backward instead of kept (see _block_forward):
      attention  q, k, v (the qkv output), and the attention forward replayed for its backward
      resid      the fp32 mid-block residual x + o(y)
      ffn        gate and up (the gate_up output)
    spec: True / "full" / "on" / "1" / "all" (every site), False / "none" / "off" / "0", or site names joined by
    commas ("ffn,resid"). Each site keeps its own record and rebuilds the same bits; they are independent."""
    if spec is None or spec is True:
        return frozenset(REBUILD_SITES)
    if spec is False:
        return frozenset()
    if isinstance(spec, str):
        v = spec.strip().lower()
        if v in ("1", "true", "on", "yes", "full", "all"):
            return frozenset(REBUILD_SITES)
        if v in ("0", "false", "off", "no", "none", ""):
            return frozenset()
        spec = [x for x in v.replace("+", ",").split(",") if x.strip()]
    out = set()
    for x in spec:
        k = _SITE_ALIASES.get(str(x).strip().lower())
        if k is None:
            raise ValueError(f"unknown rebuild site {x!r}: use {', '.join(REBUILD_SITES)}, full or none")
        out.add(k)
    return frozenset(out)


def rebuild_block_set(spec):
    """None / "all" (every block) or block indices: an iterable, or a string like "0-9,15" (physical indices)."""
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ("", "all")):
        return None
    if isinstance(spec, str):
        out = set()
        for part in spec.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-")
                out.update(range(int(a), int(b) + 1))
            elif part:
                out.add(int(part))
        return frozenset(out)
    return frozenset(int(i) for i in spec)


_CFG["rebuild"] = rebuild_sites(os.environ.get("TBT_LEAN_REBUILD", "full"))
_CFG["rebuild_blocks"] = rebuild_block_set(os.environ.get("TBT_LEAN_REBUILD_BLOCKS"))
_COMPILED, _FAILED, _SEEN, _CHECKS = {}, {}, {}, {}
_TOL32, _TOL16 = 1e-3, 5e-2     # compiled against default on identical inputs: fp32, and through bf16 matmuls
_FLIP_MAX = 2e-3                # fraction of 4-bit codes that may differ (values exactly on a rounding boundary)


def configure(*, fast=None, recompute=None, backend=None, verify=None, ffn_unsplit=None, int_mm=None, rebuild=None,
              rebuild_blocks=False, attn=None, fused_prep=None, fused_ffn_bwd=None, grad_mm=None):
    """Set the module-level defaults; returns the settings in force. A call made while a graph from an
    earlier forward is still alive does not change that graph: each function remembers its own setting.
    int_mm  the training forward multiplies integer codes in the ternary kernel (tbt/tern_kernels.py) where it
            applies (CUDA, act_bits <= 8, int8 codes, no float latent): default on; TBT_LEAN_INT_MM=0 turns it off.
    rebuild with int_mm and fused inputs, the sites (rebuild_sites) whose activations are rebuilt bit for bit in
            backward from codes the layers keep anyway, instead of being kept: q, k, v ("attention"), the fp32
            mid-block residual ("resid"), gate and up ("ffn"). Default every site (TBT_LEAN_REBUILD=full); "none"
            (or 0 / False) keeps them all; "ffn,resid" and so on choose.
    rebuild_blocks  the blocks the policy applies to (rebuild_block_set: None = all, or indices); the others keep
            everything. TBT_LEAN_REBUILD_BLOCKS.
    attn    the causal attention kernel of the training forward (and of the attention rebuild's replay): "default"
            (PyTorch's choice: the memory-efficient kernel on this build), "cudnn" (cuDNN attention: the same exact
            softmax attention, 20% faster at 490M on an RTX 5060 Ti, other rounding), "efficient", "math".
            Falls back to PyTorch's choice where the kernel does not run. TBT_LEAN_ATTN.
    fused_prep  the integer forward's input preparation (layer input, inverse rms, norm, activation codes) as one
            hand-written kernel per token (tbt/fused_kernels.py: one read of the input) instead of torch.compile's
            code (three): 1.9-2.9x faster, checked against the plain arithmetic like a compiled function. Default
            on; TBT_LEAN_FUSED_PREP=0 turns it off.
    fused_ffn_bwd  the FFN down layer's backward after its matmuls (norm backward and relu(gate)^2 * up backward) as
            one hand-written kernel per token (tbt/fused_kernels.relu2_norm_backward) that writes the gradient of
            the unsplit gate_up output directly, so the down layer takes that output unsplit (as ffn_unsplit) and
            autograd has no concatenation to do. Compiled fast path, CUDA, autocast, integer forward. Default on;
            TBT_LEAN_FUSED_FFN_BWD=0 turns it off.
    grad_mm EXPERIMENTAL, changes the arithmetic: the backward's matmuls on int8 gradient codes (tbt/int_backward.py):
            "bf16" (default: the reference), "int8_dx" (dX = dY W from block-scaled int8 dY), "int8_dw" (dW from
            int8 dY * s and the forward's activation codes), "int8" (both). Compiled fast path on CUDA, layers with
            kept codes; elsewhere bf16. TBT_LEAN_GRAD_MM."""
    if fused_prep is not None:
        _CFG["fused_prep"] = bool(fused_prep)
    if fused_ffn_bwd is not None:
        _CFG["fused_ffn_bwd"] = bool(fused_ffn_bwd)
    if grad_mm is not None:
        assert grad_mm in GRAD_MM, f"grad_mm must be one of {GRAD_MM}"
        _CFG["grad_mm"] = grad_mm
    if attn is not None:
        assert attn in _ATTN, f"attn must be one of {sorted(_ATTN)}"
        _CFG["attn"] = attn
    if rebuild is not None:
        _CFG["rebuild"] = rebuild_sites(rebuild)
    if rebuild_blocks is not False:
        _CFG["rebuild_blocks"] = rebuild_block_set(rebuild_blocks)
    if int_mm is not None:
        _CFG["int_mm"] = bool(int_mm)
    if fast is not None:
        _CFG["fast"] = bool(fast)
    if ffn_unsplit is not None:
        _CFG["ffn_unsplit"] = bool(ffn_unsplit)
    if recompute is not None:
        _CFG["recompute"] = bool(recompute)
    if backend is not None:
        _CFG["backend"] = backend
    if verify is not None:
        assert verify in ("first", "always", "off"), verify
        _CFG["verify"] = verify
    return dict(_CFG)


def fast_info():
    """What the fast path has done so far.
    compiled  the keys of the compiled functions
    failed    {key: reason} for functions that run the default arithmetic instead: the compiler raised, or the
              compiled result differed from the default arithmetic on the same inputs
    checks    {key: (comparisons made, largest difference seen)}; for a layer forward the difference is the
              largest of the relative differences and the fraction of 4-bit codes that differ."""
    return {"compiled": sorted(str(k) for k in _COMPILED), "failed": {str(k): v for k, v in _FAILED.items()},
            "checks": {str(k): tuple(v) for k, v in _CHECKS.items()}}


def _rel(a, b):
    if a.numel() == 0:
        return 0.0
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-30)).item()


def _tol(*values):
    return _TOL16 if any(torch.is_tensor(v) and v.dtype == torch.bfloat16 for v in values) else _TOL32


def _check_floats(out, ref, args):
    """Compare what a compiled function returned with the default arithmetic on the same inputs.
    Returns (largest relative difference, None or the reason they do not agree)."""
    out = out if isinstance(out, tuple) else (out,)
    ref = ref if isinstance(ref, tuple) else (ref,)
    tol = _tol(*args, *out)
    worst = 0.0
    for i, (o, r) in enumerate(zip(out, ref)):
        if o is None and r is None:
            continue
        if o is None or r is None or o.shape != r.shape or o.dtype != r.dtype:
            return worst, f"output {i} has another shape or dtype"
        if not bool(torch.isfinite(r.float()).all()):
            continue                    # e.g. the loss with no valid target: nothing to compare against
        e = _rel(o, r)
        if not e <= tol:                # also catches nan
            return max(worst, e if e == e else float("inf")), f"output {i} differs by {e:.1e} (bound {tol:.0e})"
        worst = max(worst, e)
    return worst, None


def _check_layer_forward(out, ref, args):
    """The same for the layer forward (y, codes, s), args as _fast_layer_core. Codes may differ on a few values
    that sit on a rounding boundary, by one step; the output is then compared on the tokens whose codes all agree."""
    (y, codes, s), (y0, c0, s0) = out, ref
    worst, why = _check_floats((s,), (s0,), ())
    if why:
        return worst, "quantizer scale: " + why
    if y.shape != y0.shape or y.dtype != y0.dtype or (codes is None) != (c0 is None):
        return worst, "the output has another shape or dtype"
    keep = None
    if c0 is not None:
        if codes.shape != c0.shape or codes.dtype != c0.dtype:
            return worst, "the kept codes have another shape or dtype"
        nin = args[1].shape[0]
        q, q0 = (unpack_nibbles(codes, nin), unpack_nibbles(c0, nin)) if c0.dtype == torch.uint8 else (codes, c0)
        d = (q.int() - q0.int()).abs()
        flips, big = (d > 0).float().mean().item(), (d > 1).float().mean().item()
        worst = max(worst, flips)
        if flips > _FLIP_MAX or big > 1e-5:
            return worst, f"{flips:.1e} of the kept activation codes differ ({big:.1e} by more than one step)"
        keep = (d == 0).all(-1)
    tol = _tol(y, *args)
    if keep is None:
        e = _rel(y, y0)
    elif bool(keep.any()):
        e = ((y.float() - y0.float())[keep].abs().max() / y0.float().abs().max().clamp(min=1e-30)).item()
    else:
        e = 0.0
    if not e <= tol:
        return max(worst, e if e == e else float("inf")), f"the layer output differs by {e:.1e} (bound {tol:.0e})"
    return max(worst, e), None


def _fast(fn, *key, check=None, mutated=(), ref=None, impl=None):
    """A torch.compile'd copy of the pure function `fn` for this key (layer kind, widths, dtypes, options).

    Every key gets its own copy of the function's code object, and with it its own compile cache, so that
    many layer shapes do not run into torch.compile's per-function recompile limit. If compiling or running
    the compiled code raises, a warning is given once and the plain function is used for that key.
    check     (out, ref, args) -> (difference, None or reason): compares the compiled result with the plain
              function's on the same inputs, when the `verify` setting asks for it (see the top of this file).
              A disagreement switches this key to the plain function for good, and the plain result is returned.
    mutated   positions of arguments that `fn` writes into; they are compared too.
    ref       the plain function to compare with and to fall back to, when `fn` is not itself the default
              arithmetic but a formulation of it written for the compiler (same signature).
    impl      a hand-written implementation of `fn` (same signature) to run instead of compiling it: checked and
              guarded the same way."""
    key = (fn.__name__, "impl" if impl is not None else _CFG["backend"]) + key
    plain = fn if ref is None else ref
    c = _COMPILED.get(key)
    if c is not None:
        return c
    if key in _FAILED:
        return plain
    if impl is not None:
        compiled = impl
    else:
        clone = types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
        compiled = torch.compile(clone, backend=_CFG["backend"])
    seen = _SEEN.setdefault(key, set())

    def guarded(*args):
        if key in _FAILED:
            return plain(*args)
        verify, sig = check is not None and _CFG["verify"] != "off", None
        if verify and _CFG["verify"] == "first":
            sig = tuple((tuple(a.shape), a.dtype) if torch.is_tensor(a) else a for a in args)
            verify = sig not in seen
        ref_args = args
        if verify and mutated:          # the plain function gets its own copy of what the call writes into
            ref_args = tuple(a.clone() if i in mutated and a is not None else a for i, a in enumerate(args))
        try:
            out = compiled(*args)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # noqa: BLE001  a compiler that is missing or fails must not stop training
            _FAILED[key] = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            warnings.warn(f"tbt.lean fast path: {fn.__name__} {key[2:]} runs uncompiled ({_FAILED[key]})", stacklevel=2)
            return plain(*args)
        if verify:
            ref = plain(*ref_args)
            as_tuple = lambda v: v if isinstance(v, tuple) else (v,)  # noqa: E731
            worst, why = check(as_tuple(out) + tuple(args[i] for i in mutated),
                               as_tuple(ref) + tuple(ref_args[i] for i in mutated), args)
            st = _CHECKS.setdefault(key, [0, 0.0])
            st[0] += 1
            st[1] = max(st[1], worst)
            if why is not None:
                _FAILED[key] = "differs from the default arithmetic: " + why
                warnings.warn(f"tbt.lean fast path: {fn.__name__} {key[2:]} runs uncompiled ({_FAILED[key]})", stacklevel=2)
                for i in mutated:
                    if args[i] is not None:
                        args[i].copy_(ref_args[i])
                return ref
            if sig is not None:
                seen.add(sig)
            del ref, ref_args
            gc.collect()                # compiling and the comparison leave reference cycles that hold GPU tensors
                                        # (measured: 0.4 to 1.9 GiB held at rest until Python's collector happened to run)
        return out

    _COMPILED[key] = guarded
    return guarded


# ----------------------------------------------------------------------------
# Codes
# ----------------------------------------------------------------------------

@torch.no_grad()
def ternary_codes(weight: torch.Tensor):
    """Float latent -> (int8 codes in {-1, 0, 1}, fp32 scale), exactly as `ternary_quant` computes them."""
    q, s = ternary_quant(weight.float())
    return q.to(torch.int8), s


def pack_nibbles(q: torch.Tensor) -> torch.Tensor:
    """int8 codes in [-8, 7], shape [..., K] -> uint8 [..., ceil(K/2)], low nibble first."""
    u = (q + 8).to(torch.uint8)
    if u.shape[-1] % 2:
        u = torch.cat([u, u.new_zeros(*u.shape[:-1], 1)], dim=-1)
    u = u.reshape(*u.shape[:-1], -1, 2)
    return u[..., 0] | (u[..., 1] << 4)


def unpack_nibbles(p: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_nibbles: uint8 [..., ceil(K/2)] -> int8 [..., K]."""
    q = torch.stack((p & 15, p >> 4), dim=-1).reshape(*p.shape[:-1], -1)[..., :k]
    return q.to(torch.int8) - 8


# ----------------------------------------------------------------------------
# RMSNorm pieces (arithmetic in fp32, exactly as tbt.quant.RMSNorm)
# ----------------------------------------------------------------------------

def _norm_forward(x, gain, eps, out_dtype=None):
    """out_dtype: the dtype of the output (default x's). The final norm gives the head's matmul dtype (bf16 under
    autocast) so that the head does not read the fp32 output and cast it chunk by chunk: the same bits, rounded
    once here (K4)."""
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    n = (xf * r) * gain.float()
    dt = x.dtype if out_dtype is None else out_dtype
    # No cast when it would be a no-op: a custom function whose forward returns the result of a no-op
    # .to() gets all-zero gradients under torch.compile (measured, PyTorch 2.11, aot_eager).
    return (n if n.dtype == dt else n.to(dt)), r


def _norm_backward(dn, x, gain, r, need_x, need_gain, own):
    """dn: fp32 gradient w.r.t. the norm output. `own` says dn is a temporary this code may overwrite.
    Same operations, in the same order, as autograd runs for RMSNorm.forward."""
    xf = x.float()                       # aliases x when x is fp32: never written to
    dgain = None
    if need_gain:
        t = xf * r                       # the normalized input, recomputed
        dgain = t.mul_(dn).sum(dim=tuple(range(dn.dim() - 1)))
        del t
    if not need_x:
        return None, dgain
    u = dn.mul_(gain.float()) if own else dn * gain.float()
    dr = (u * xf).sum(-1, keepdim=True)                      # gradient w.r.t. the inverse rms
    c = ((-0.5 * dr) * r.pow(3)) / x.shape[-1] * 2           # rsqrt, mean, pow(2)
    dx = u.mul_(r)
    dx.add_(xf * c)
    return dx.to(x.dtype), dgain


# ----------------------------------------------------------------------------
# One ternary layer
# ----------------------------------------------------------------------------

# relu2_gate whose square ran in fp32 although gate is not fp32: under CUDA autocast, where pow is on the fp32 list
# (CPU autocast leaves it in bf16). The forward resolves "relu2_gate" to this (_relu2_pre), so that the backward,
# which runs with autocast off, recomputes the layer input and the square in the dtype the forward used.
_RELU2_F32 = "relu2_gate:fp32"


def _autocast_squares_fp32(a):
    """True if relu(a).square() runs in fp32 here although a is not fp32 (the caller's autocast upcasts pow). Asked on
    an empty slice: no kernel runs."""
    return (a.dtype != torch.float32 and torch.is_autocast_enabled(a.device.type)
            and F.relu(a[..., :0]).square().dtype == torch.float32)


def _relu2_pre(a):
    return _RELU2_F32 if _autocast_squares_fp32(a) else "relu2_gate"


def _mul_into(t, o):
    """t * o, written into t (a fresh temporary of the caller's) when that has the out-of-place result's dtype and
    shape: the same bits, one full-width temporary fewer."""
    if torch.promote_types(t.dtype, o.dtype) == t.dtype and torch.broadcast_shapes(t.shape, o.shape) == t.shape:
        return t.mul_(o)
    return t * o


def _gate_up(a, b):
    """(gate, up): given as two tensors, or (b None) as the unsplit gate_up output [..., 2F], sliced here. Passing
    the unsplit output lets backward return one gradient for it, so autograd has no SplitBackward to concatenate the
    two halves (G4: 2.5 GB per pass at 490M); the halves are views, nothing is copied."""
    return a.chunk(2, dim=-1) if b is None else (a, b)


def _layer_input(pre, a, b):
    """The tensor BitLinear would receive, from what the function was given."""
    if pre is None:
        return a
    if pre == "merge_heads":             # a: attention output [B, H, T, head_dim]
        bsz, h, t, hd = a.shape
        return a.transpose(1, 2).reshape(bsz, t, h * hd)
    if pre in ("relu2_gate", _RELU2_F32):
        a, b = _gate_up(a, b)
    if pre == "relu2_gate":              # a: gate, b: up
        return F.relu(a).square() * b
    if pre == _RELU2_F32:                # the same bits as relu2_gate under the autocast that resolved to this
        # a is not fp32 here, so .float() is a fresh copy: square and product in place, one fp32 tensor, not three
        return _mul_into(F.relu(a).float().square_(), b)
    raise ValueError(pre)


def _input_backward(pre, a, b, dx, need_a, need_b):
    """The gradients for the layer's inputs (a, b) from dx, the gradient of the layer input. For the unsplit gate_up
    output (b None): one gradient of a's shape, the two halves concatenated."""
    if dx is None:
        return None, None
    if pre is None:
        return dx, None
    if pre == "merge_heads":
        bsz, h, t, hd = a.shape
        return dx.view(bsz, t, h, hd).transpose(1, 2), None
    if b is None:                        # the unsplit gate_up output: one gradient, both halves side by side
        gate, up = _gate_up(a, None)
        if not need_a:
            return None, None
        dg, du = _input_backward(pre, gate, up, dx, True, True)
        return torch.cat((dg, du), dim=-1), None
    rg = F.relu(a)
    da = _mul_into(dx * b, 2 * rg) if need_a else None
    if not need_b:
        db = None
    elif pre == _RELU2_F32:              # the exact fp32 square, then one rounding, as autograd under that autocast
        db = rg.float().square_().mul_(dx)
    else:
        db = dx * rg.square()
    # in the input dtypes here rather than by autograd afterwards (the same rounding; fused on the compiled path)
    if da is not None and da.dtype != a.dtype:
        da = da.to(a.dtype)
    if db is not None and db.dtype != b.dtype:
        db = db.to(b.dtype)
    return da, db


class TernaryCodes:
    """A ternary weight given by the latent level codes it is derived from, instead of an int8 copy.

    codes  the integer latent codes j (int8/int16, the latent is (j + 0.5) * s): the optimizer state's own
           tensor, not a copy.
    zm1    0-dim tensor in codes' dtype: (number of levels that round to 0) - 1, see ternary_from_codes.
    check  optional callable() run by the layer's backward before it reads `codes` again; it raises if the
           codes are no longer the ones the forward used (they are updated in place, which autograd does not
           see).
    Passed as `tern` to lean_bitlinear / lean_layer (or returned by a `ternary_source`), the layer builds its
    float weight from the codes in forward and again in backward, and keeps no ternary tensor in between."""

    __slots__ = ("codes", "zm1", "check")

    def __init__(self, codes, zm1, check=None):
        self.codes, self.zm1, self.check = codes, zm1, check

    @property
    def shape(self):
        return self.codes.shape


def ternary_from_codes(j, zm1):
    """The ternary values {-1, 0, 1} as fp32 from latent codes j and threshold zm1 (both integer, same dtype):
    sign(j + 0.5) where |j + 0.5| - 0.5 > zm1, else +0. Integer comparisons only, so exact by construction;
    the zero is +0 (as tern.float() gives), not -0."""
    neg = j < 0
    nz = torch.where(neg, -1 - j, j) > zm1
    return (nz & ~neg).float() - (nz & neg).float()


def _int_linear_ok(q, tern, latent, act_bits):
    """True if the layer's matmul can run on integer codes in the ternary kernel: CUDA with Triton, activation
    codes of at most 8 bits, an int8 weight (latent codes or ternary values) and no float latent (whose
    straight-through arithmetic the bf16 matmul reproduces)."""
    return (_CFG["int_mm"] and q is not None and latent is None and act_bits <= 8 and q.is_cuda
            and tern.dtype == torch.int8 and _TK.available(q.device))


@torch.compiler.disable
def _tern_linear(q8, tern, s, wscale, zm1, bias, dtype):
    """The layer output from integer codes: (q8 @ t^T) * s * wscale (+ bias), t decoded from tern in registers
    (tbt/tern_kernels.py). Outside any compiled graph: the graph before it ends with the int8 codes and scales."""
    return _TK.tern_matmul(q8, tern, s, wscale, zm1, None if bias is None else bias.float(), out_dtype=dtype)


def _eff_weight(tern, wscale, latent, zm1=None):
    w = (tern.float() if zm1 is None else ternary_from_codes(tern, zm1)) * wscale
    return w if latent is None else ste(w, latent.float())


def _layer_forward(x, gain, bias, tern, wscale, latent, had, act_bits, eps, zm1=None):
    """BitLinear.forward, training path. `latent` is given only for ste_arith. Runs under the caller's autocast.
    zm1 given: `tern` holds latent codes (see TernaryCodes)."""
    n, r = _norm_forward(x, gain, eps)
    if had is not None:
        n = apply_hadamard(n, had)
    dtype = n.dtype
    nf = n.float()
    q = s = None
    if act_bits < 16:
        q, s = act_quant(nf, act_bits)
        if _int_linear_ok(q, tern, latent, act_bits):
            return _tern_linear(q.to(torch.int8), tern, s, wscale, zm1, bias, _out_dtype(n)), q, s, r
        nf = ste(q * s, nf) if latent is not None else q * s
    w = _eff_weight(tern, wscale, latent, zm1)
    y = F.linear(nf.to(dtype), w.to(dtype), None if bias is None else bias.to(dtype))
    return y, q, s, r


def _layer_backward(dy, x, gain, need_bias, tern, wscale, latent, had, codes, s, r, pack,
                    need_x, need_gain, need_w, zm1=None, dw_f32=True):
    """dw_f32: widen the weight gradient to fp32 (for the float latent's .grad); False leaves it in the matmul dtype
    for an on_weight_grad callback (see the module docstring)."""
    cd = dy.dtype                        # dtype the matmul ran in (bf16 under autocast)
    nin = x.shape[-1]
    dy2 = dy.reshape(-1, dy.shape[-1])
    dbias = dy2.sum(0).float() if need_bias else None

    dw = None
    if need_w:
        if codes is not None:            # the matmul input, rebuilt from the codes: q * s
            q = unpack_nibbles(codes, nin) if pack else codes
            xin = (q.float() * s).to(cd)
        else:                            # no activation quantizer: rebuild the normed, rotated input
            xin = ((x.float() * r) * gain.float()).to(x.dtype)
            if had is not None:
                b = had.shape[0]
                xin = (xin.to(cd).reshape(*xin.shape[:-1], nin // b, b) @ had.to(cd)).reshape(x.shape)
            xin = xin.float().to(cd)
        dw = dy2.t().mm(xin.reshape(-1, nin))                # straight-through: this is the latent's gradient
        if dw_f32:
            dw = dw.float()
        del xin

    if not (need_x or need_gain):
        return None, None, dbias, dw
    g = dy2.mm(_eff_weight(tern, wscale, latent, zm1).to(cd)).reshape(x.shape)   # straight-through to the quantizer input
    if had is not None:
        b = had.shape[0]
        g = (g.reshape(*g.shape[:-1], nin // b, b) @ had.to(cd).t()).reshape(x.shape)
    dn = g.float()
    del g
    dx, dgain = _norm_backward(dn, x, gain, r, need_x, need_gain, own=True)
    return dx, dgain, dbias, dw


def _pack_float(q):
    """pack_nibbles(q.to(int8)) for float codes in [-8, 7], in float arithmetic with one cast at the end.
    The bytes are the same. The compiled layer uses this form: the integer form, (q + 8) | ((q' + 8) << 4)
    on int8, came out of torch.compile's GPU backend without the +8 on the low nibble in one configuration."""
    u = q + 8.0
    if u.shape[-1] % 2:
        u = torch.cat([u, u.new_zeros(*u.shape[:-1], 1)], dim=-1)
    u = u.reshape(*u.shape[:-1], -1, 2)
    return (u[..., 0] + 16.0 * u[..., 1]).to(torch.uint8)


def _round_bf16(x):
    """fp32 -> the nearest bfloat16 value (ties to even), still held in fp32: x.to(bfloat16).float() spelled in
    integer arithmetic on the bits. torch.compile removes the cast pair as a no-op ("pointless_convert") and
    with it the rounding the default arithmetic performs. A NaN stays a NaN except for payloads above 0x7FFF8000."""
    i = x.contiguous().view(torch.int32)
    i = (i + 0x7FFF + ((i >> 16) & 1)) & -65536
    return i.view(torch.float32)


def _default_layer_forward(a, b, gain, bias, tern, wscale, arith, had, pre, act_bits, eps, pack, zm1=None):
    """What _LeanLayerFn.forward computes on the default path: output, kept codes, quantizer scale, inverse rms."""
    y, q, s, r = _layer_forward(_layer_input(pre, a, b), gain, bias, tern, wscale, arith, had, act_bits, eps, zm1)
    codes = None
    if q is not None:
        codes = q.to(torch.int8)
        if pack:
            codes = pack_nibbles(codes)
    return y, codes, s, r


def _fast_layer_core(x, gain, bias, tern, wscale, arith, had, r, qmax, eps, act_bits, pack, zm1=None):
    """The layer forward after the inverse rms `r`, written so that torch.compile's GPU code gives the same bits
    as _layer_forward (checked in test_lean.py; where an expression differs from _layer_forward, this is why):
      r      is an input. The fast path (_fast_layer_core_in) computes it in the same compiled function, so its
             sum adds in another order than the default one and r may differ in the last bit; that is the one
             place where the fast forward is not bit-identical (see _check_layer_forward_in);
      n      is rounded to bf16 by _round_bf16 when x is bf16 (see there);
      qmax   is a tensor input, not the constant 7: the compiler turns a division by a constant into a
             multiplication by its reciprocal, which changes the last bit of the quantizer scale;
      codes  are packed in float arithmetic (_pack_float).
    Returns y, codes, s."""
    low = x.dtype != torch.float32
    dtype = x.dtype
    n = (x.float() * r) * gain.float()
    if low:
        n = _round_bf16(n)
    if had is not None:
        n = apply_hadamard(n.to(dtype) if low else n, had)       # bf16 under autocast, as in _layer_forward
        dtype = n.dtype
        n = n.float()
    q = s = None
    nf = n
    if act_bits < 16:
        s = n.abs().amax(dim=-1, keepdim=True).clamp(min=QUANT_EPS) / qmax
        q = (n / s).round().clamp(-(2 ** (act_bits - 1)), 2 ** (act_bits - 1) - 1)
        nf = ste(q * s, n) if arith is not None else q * s
    w = _eff_weight(tern, wscale, arith, zm1)
    y = F.linear(nf.to(dtype), w.to(dtype), None if bias is None else bias.to(dtype))
    codes = None
    if q is not None:
        codes = _pack_float(q) if pack else q.to(torch.int8)
    return y, codes, s


def _core_layer_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack,
                         need_bias, need_a, need_b, need_gain, need_w, dw_f32=True, zm1=None):
    """Everything _LeanLayerFn.backward computes, as one pure function. The weight gradient is returned,
    not handed to the callback: the callback stays outside the compiled code."""
    x = _layer_input(pre, a, b)
    dx, dgain, dbias, dw = _layer_backward(dy, x, gain, need_bias, tern, wscale, arith, had, codes, s, r, pack,
                                           need_a or need_b, need_gain, need_w, zm1, dw_f32)
    da, db = _input_backward(pre, a, b, dx, need_a, need_b)
    return da, db, dgain, dbias, dw


def _core_layer_matmuls(dy, tern, wscale, codes, s, pack, nin, need_w, dw_f32, zm1=None, need_x=True):
    """The two matmuls of _layer_backward for a layer with kept codes, no Hadamard and no float latent:
    gm = dy @ W (in dy's dtype; None without need_x) and, if need_w, dw = dy^T @ (codes * s). The same operations
    as there."""
    cd = dy.dtype
    dy2 = dy.reshape(-1, dy.shape[-1])
    dw = None
    if need_w:
        q = unpack_nibbles(codes, nin) if pack else codes
        xin = (q.float() * s).to(cd)
        dw = dy2.t().mm(xin.reshape(-1, nin))
        if dw_f32:
            dw = dw.float()
    gm = dy2.mm(_eff_weight(tern, wscale, None, zm1).to(cd)) if need_x else None
    return gm, dw


def _fused_down_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack,
                         need_bias, need_a, need_b, need_gain, need_w, dw_f32=True, zm1=None):
    """_core_layer_backward for the FFN down layer on the unsplit gate_up output a (b None, pre relu2_gate:fp32):
    the matmuls compiled (_core_layer_matmuls), the rest in tbt/fused_kernels.relu2_norm_backward, which writes the
    gradient of a in one piece. Same signature and outputs as _core_layer_backward."""
    nin = gain.shape[0]
    extra = () if zm1 is None else ("from_codes", str(tern.dtype))
    mm = _fast(_core_layer_matmuls, "down", str(dy.dtype), tuple(tern.shape), pack, need_w, dw_f32, *extra)
    gm, dw = mm(dy, tern, wscale, codes, s, pack, nin, need_w, dw_f32) if zm1 is None else \
        mm(dy, tern, wscale, codes, s, pack, nin, need_w, dw_f32, zm1)
    dbias = dy.reshape(-1, dy.shape[-1]).sum(0).float() if need_bias else None
    da = dgain = None
    if need_a or need_gain:
        da, dgain = _FK.relu2_norm_backward(gm.reshape(*a.shape[:-1], nin), a, r, gain, need_gain)
        if not need_a:
            da = None
    return da, None, dgain, dbias, dw


GRAD_MM = ("bf16", "int8_dx", "int8_dw", "int8")


def _core_layer_post(gm, a, b, gain, r, pre, need_a, need_b, need_gain):
    """_layer_backward after its dX matmul (no Hadamard), and _input_backward: the norm backward from gm = dy @ W,
    then the gradients of the layer's inputs. The same operations as there."""
    x = _layer_input(pre, a, b)
    dn = gm.reshape(x.shape).float()
    dx, dgain = _norm_backward(dn, x, gain, r, need_a or need_b, need_gain, own=True)
    da, db = _input_backward(pre, a, b, dx, need_a, need_b)
    return da, db, dgain


def _int_grad_ok(dy, a, b, tern, arith, had, codes, pre):
    """The int8 backward (grad_mm) covers this layer: CUDA, kept codes, no Hadamard, no float latent, latent codes
    (zm1) or an int8 ternary weight, shapes the kernels take."""
    if _CFG["grad_mm"] == "bf16" or codes is None or arith is not None or had is not None:
        return False
    if not (dy.is_cuda and _IB.available(dy.device) and tern.dtype == torch.int8):
        return False
    o, i = tern.shape
    return _IB.supported(dy.numel() // dy.shape[-1], o, i)


def _int_layer_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack,
                        need_bias, need_a, need_b, need_gain, need_w, dw_f32=True, zm1=None):
    """_core_layer_backward with the matmuls _CFG["grad_mm"] names on int8 gradient codes (tbt/int_backward.py),
    the others as compiled bf16 (_core_layer_matmuls); then the norm and input backward (the fused FFN kernel for
    the down layer's unsplit input, else _core_layer_post compiled). Same signature and outputs."""
    mode = _CFG["grad_mm"]
    nin = gain.shape[0]
    need_x = need_a or need_b or need_gain
    int_x, int_w = need_x and mode in ("int8_dx", "int8"), need_w and mode in ("int8_dw", "int8")
    gm = dw = None
    dw_dtype = torch.float32 if dw_f32 else dy.dtype
    if int_x or int_w:
        tern_t = None
        if int_x:
            tern_t = (_TK.decode_ternary_t(tern, zm1.reshape(())) if zm1 is not None    # decoded and transposed in
                      else tern.t().contiguous())                                       # one pass: the same bytes
        gm, dw = _IB.layer_grads(dy, codes, s, pack, nin, tern_t, wscale, int_x, int_w, dw_dtype)
    if (need_x and not int_x) or (need_w and not int_w):
        extra = () if zm1 is None else ("from_codes", str(tern.dtype))
        bx, bw = need_x and not int_x, need_w and not int_w
        mm = _fast(_core_layer_matmuls, "split", str(dy.dtype), tuple(tern.shape), pack, bw, dw_f32, bx, *extra)
        g2, w2 = (mm(dy, tern, wscale, codes, s, pack, nin, bw, dw_f32, None, bx) if zm1 is None
                  else mm(dy, tern, wscale, codes, s, pack, nin, bw, dw_f32, zm1, bx))
        gm, dw = (g2 if bx else gm), (w2 if bw else dw)
    dbias = dy.reshape(-1, dy.shape[-1]).sum(0).float() if need_bias else None
    da = db = dgain = None
    if need_x:
        if _fused_down_ok(a, b, tern, arith, had, codes, pre):
            da, dgain = _FK.relu2_norm_backward(gm.reshape(*a.shape[:-1], nin), a, r, gain, need_gain)
            da = da if need_a else None
        else:
            post = _fast(_core_layer_post, pre, str(a.dtype), a.dim(), nin, b is None, need_a, need_b, need_gain)
            da, db, dgain = post(gm, a, b, gain, r, pre, need_a, need_b, need_gain)
    return da, db, dgain, dbias, dw


def _fused_down_ok(a, b, tern, arith, had, codes, pre):
    return (_CFG["fused_ffn_bwd"] and pre == _RELU2_F32 and b is None and arith is None and had is None
            and codes is not None and a.is_cuda and _FK.available(a.device) and a.dtype != torch.float32)


def _layer_key(pre, a, tern, opts_rest, b=None):
    return (pre, str(a.dtype), a.dim(), tuple(tern.shape), pre in ("relu2_gate", _RELU2_F32) and b is None) + opts_rest


_QMAX = {}


def _fast_input(pre, a, b):
    """_layer_input written for the compiler. relu2_gate on bf16 without autocast: eager rounds the square and the
    product to bf16 one after the other; the compiler would keep both in fp32. A product of two bf16 values is exact
    in fp32, so rounding it with _round_bf16 gives the eager bits. (Under autocast, square() runs in fp32 and the
    product is fp32 in eager too; the compiler then gives the same bits from _layer_input as it is.)"""
    if pre == "relu2_gate":
        a, b = _gate_up(a, b)
    if (pre == "relu2_gate" and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
            and not torch.is_autocast_enabled(a.device.type)):
        sq = _round_bf16(F.relu(a).float().square())
        return _round_bf16(sq * b.float()).to(torch.bfloat16)
    return _layer_input(pre, a, b)


def _fast_layer_core_in(a, b, gain, bias, tern, wscale, arith, had, qmax, eps, act_bits, pack, pre, zm1=None):
    """Input preparation (head merge, FFN product), the inverse rms, and _fast_layer_core, as one function for the
    compiler, so that none of them runs as separate eager kernels with full-width temporaries. Returns y, codes,
    s, r. Differs from the default arithmetic only in r: the compiled mean adds in another order, so r can move by
    an ulp and a 4-bit code that sits on a rounding boundary can move by one step (bounded by _FLIP_MAX)."""
    x = _fast_input(pre, a, b)
    r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    y, codes, s = _fast_layer_core(x, gain, bias, tern, wscale, arith, had, r, qmax, eps, act_bits, pack, zm1)
    return y, codes, s, r


def _fast_layer_prep_in(a, b, gain, had, qmax, eps, act_bits, pack, pre):
    """_fast_layer_core_in up to the activation codes, for the integer matmul (tbt/tern_kernels.py), which runs
    after this compiled function on what it returns: int8 codes q8 [..., K], the kept codes (packed if `pack`),
    the quantizer scale s and the inverse rms r. Nothing in fp32 or bf16 of width K leaves the function."""
    x = _fast_input(pre, a, b)
    r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return _prep_given_r(x, r, gain, had, qmax, act_bits, pack)


def _prep_given_r(x, r, gain, had, qmax, act_bits, pack):
    """_fast_layer_prep_in after the inverse rms."""
    low = x.dtype != torch.float32
    n = (x.float() * r) * gain.float()
    if low:
        n = _round_bf16(n)
    if had is not None:
        n = apply_hadamard(n.to(x.dtype) if low else n, had).float()
    s = n.abs().amax(dim=-1, keepdim=True).clamp(min=QUANT_EPS) / qmax
    q = (n / s).round().clamp(-(2 ** (act_bits - 1)), 2 ** (act_bits - 1) - 1)
    q8 = q.to(torch.int8)
    return q8, (_pack_float(q) if pack else q8), s, r


def _fused_prep_ok(a, b, had, pre, pack):
    """tbt/fused_kernels.norm_quant covers this layer input: CUDA, no Hadamard, the input kinds it reads, an even
    width when packing, and relu2_gate only in its fp32 (autocast) form."""
    if not (_CFG["fused_prep"] and had is None and a.is_cuda and _FK.available(a.device) and pre in _FK.MODES):
        return False
    if pre == "relu2_gate":
        return False                     # bf16 products rounded step by step (_fast_input): not in the kernel
    k = a.shape[1] * a.shape[3] if pre == "merge_heads" else (a.shape[-1] // 2 if pre and b is None else a.shape[-1])
    return not (pack and k % 2)


def _fused_prep(a, b, gain, had, qmax, eps, act_bits, pack, pre):
    """_fast_layer_prep_in as one hand-written kernel per token (tbt/fused_kernels.py)."""
    return _FK.norm_quant(a, b, gain, qmax, eps, act_bits, pack, pre)


def _check_layer_prep(out, ref, args):
    """Compiled _fast_layer_prep_in against itself uncompiled, with the bounds _check_layer_forward_in uses for the
    compiled forward: (1) r to the fp32 bound; (2) scale and codes against the uncompiled arithmetic run from the
    compiled r (scale to the fp32 bound, at most _FLIP_MAX of the codes one step apart: compiled division and fusion
    can move a value that sits on a rounding boundary); (3) the same bound on the codes against the plain run."""
    a, b, gain, had, qmax, eps, act_bits, pack, pre = args
    worst, why = _check_floats(out[3:], ref[3:], ())
    if why:
        return worst, "inverse rms: " + why
    given = ref if torch.equal(out[3], ref[3]) else _prep_given_r(_fast_input(pre, a, b), out[3], gain, had, qmax,
                                                                     act_bits, pack)
    for other, what in ((given, "the uncompiled arithmetic from the compiled inverse rms"), (ref, "the plain run")):
        if other is given:
            w2, why = _check_floats(out[2:3], other[2:3], ())
            worst = max(worst, w2)
            if why:
                return worst, f"scale against {what}: {why}"
        d = (out[0].int() - other[0].int()).abs()
        flips, big = (d > 0).float().mean().item(), (d > 1).float().mean().item()
        worst = max(worst, flips)
        if flips > _FLIP_MAX or big > 1e-5:
            return worst, f"{flips:.1e} of the activation codes differ from {what} ({big:.1e} by more than one step)"
    return worst, None


def _ref_layer_core_in(a, b, gain, bias, tern, wscale, arith, had, qmax, eps, act_bits, pack, pre, zm1=None):
    """The default arithmetic with the signature of _fast_layer_core_in."""
    return _default_layer_forward(a, b, gain, bias, tern, wscale, arith, had, pre, act_bits, eps, pack, zm1)


def _layer_forward_given_r(x, gain, bias, tern, wscale, arith, had, r, act_bits, pack, zm1=None):
    """_default_layer_forward after the inverse rms, with r given: the same operations as _norm_forward and
    _layer_forward from there on. Returns y, codes, s."""
    n = (x.float() * r) * gain.float()
    n = n if n.dtype == x.dtype else n.to(x.dtype)
    if had is not None:
        n = apply_hadamard(n, had)
    dtype = n.dtype
    nf = n.float()
    q = s = None
    if act_bits < 16:
        q, s = act_quant(nf, act_bits)
        nf = ste(q * s, nf) if arith is not None else q * s
    if _int_linear_ok(q, tern, arith, act_bits):
        y = _tern_linear(q.to(torch.int8), tern, s, wscale, zm1, bias, _out_dtype(n))
    else:
        w = _eff_weight(tern, wscale, arith, zm1)
        y = F.linear(nf.to(dtype), w.to(dtype), None if bias is None else bias.to(dtype))
    codes = None
    if q is not None:
        codes = q.to(torch.int8)
        if pack:
            codes = pack_nibbles(codes)
    return y, codes, s


def _check_layer_forward_in(out, ref, args):
    """The check for _fast_layer_core_in (args as there). The compiled inverse rms is summed in another order than
    the default one, so it may differ in the last bits; with a bf16 layer input one such bit can move the bf16
    rounding of a token's largest normed value, and so the quantizer scale by one bf16 step (~4e-3), more than the
    fp32 bound. So: (1) r against the default r (fp32 bound); (2) y, codes, s against the default arithmetic run
    from the compiled r, with the bounds of _check_layer_forward (this is what catches a wrong compiled kernel);
    (3) the codes against those of the plain default arithmetic: at most _FLIP_MAX may differ, by one step."""
    a, b, gain, bias, tern, wscale, arith, had, qmax, eps, act_bits, pack, pre = args[:13]
    zm1 = args[13] if len(args) > 13 else None
    worst, why = _check_floats(out[3:], ref[3:], ())
    if why:
        return worst, "inverse rms: " + why
    if torch.equal(out[3], ref[3]):
        ref_r = ref[:3]
    else:
        ref_r = _layer_forward_given_r(_layer_input(pre, a, b), gain, bias, tern, wscale, arith, had, out[3],
                                       act_bits, pack, zm1)
    w2, why = _check_layer_forward(out[:3], ref_r, (a, gain))
    worst = max(worst, w2)
    if why or out[1] is None:
        return worst, why
    nin = gain.shape[0]
    q, q0 = ((unpack_nibbles(out[1], nin), unpack_nibbles(ref[1], nin)) if ref[1].dtype == torch.uint8
             else (out[1], ref[1]))
    d = (q.int() - q0.int()).abs()
    flips, big = (d > 0).float().mean().item(), (d > 1).float().mean().item()
    worst = max(worst, flips)
    if flips > _FLIP_MAX or big > 1e-5:
        return worst, f"{flips:.1e} of the kept activation codes differ from the default arithmetic ({big:.1e} by more than one step)"
    return worst, None


def _out_dtype(a):
    """The dtype the layer's matmul output has in _layer_forward: bf16 under autocast, else the input's."""
    dev = a.device.type
    if torch.is_autocast_enabled(dev):
        return torch.get_autocast_dtype(dev)
    return a.dtype


def _fast_layer_forward(a, b, gain, bias, tern, wscale, arith, had, pre, act_bits, eps, pack, zm1=None):
    """The layer forward on the fast path: output, kept codes, quantizer scale, inverse rms.
    One compiled function, _fast_layer_core_in, forms the layer input (head merge, FFN product), the inverse rms
    and everything after them."""
    if a.dtype not in (torch.float32, torch.bfloat16) or (b is not None and b.dtype != a.dtype):
        return _default_layer_forward(a, b, gain, bias, tern, wscale, arith, had, pre, act_bits, eps, pack, zm1)
    qmax = _QMAX.get((act_bits, a.device))
    if qmax is None:
        qmax = _QMAX[(act_bits, a.device)] = torch.tensor(float(2 ** (min(act_bits, 16) - 1) - 1), device=a.device)
    extra = () if zm1 is None else ("from_codes", str(tern.dtype))
    if arith is None and act_bits <= 8 and _CFG["int_mm"] and a.is_cuda and tern.dtype == torch.int8 \
            and _TK.available(a.device):
        # integer matmul: the compiled function ends at the int8 codes, the ternary kernel multiplies them
        impl = _fused_prep if _fused_prep_ok(a, b, had, pre, pack) else None
        prep = _fast(_fast_layer_prep_in, *_layer_key(pre, a, tern, (act_bits, pack, had is None, "int"), b),
                     check=_check_layer_prep, impl=impl)
        q8, codes, s, r = prep(a, b, gain, had, qmax, eps, act_bits, pack, pre)
        return _tern_linear(q8, tern, s, wscale, zm1, bias, _out_dtype(a)), codes, s, r
    core = _fast(_fast_layer_core_in, *_layer_key(pre, a, tern, (act_bits, pack, bias is None, arith is None,
                                                                 had is None) + extra, b),
                 check=_check_layer_forward_in, ref=_ref_layer_core_in)
    args = (a, b, gain, bias, tern, wscale, arith, had, qmax, eps, act_bits, pack, pre)
    return core(*args) if zm1 is None else core(*args, zm1)


def _fast_layer_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack, flags, zm1=None):
    """_core_layer_backward through torch.compile; the head merge and its inverse stay outside, as above."""
    # Detached: a kept input still has requires_grad, a rebuilt one (_OutputRecipe) does not, and torch.compile
    # guards on the flag, so the two would run two compiled graphs, fused differently (fp32 gradients a rounding
    # step apart). Nothing is recorded in this backward, so detaching changes no value.
    a = a.detach() if a is not None else None
    b = b.detach() if b is not None else None
    merged = pre == "merge_heads"
    x, cpre = (_layer_input(pre, a, None), None) if merged else (a, pre)
    extra = () if zm1 is None else ("from_codes", str(tern.dtype))
    if _int_grad_ok(dy, x, b, tern, arith, had, codes, cpre):
        # experimental, other arithmetic by design: not compared with the bf16 backward (see configure)
        core = _fast(_core_layer_backward, *_layer_key(cpre, x, tern, (str(dy.dtype), pack, _CFG["grad_mm"])
                                                       + flags + extra, b), impl=_int_layer_backward)
    else:
        impl = _fused_down_backward if _fused_down_ok(x, b, tern, arith, had, codes, cpre) else None
        core = _fast(_core_layer_backward, *_layer_key(cpre, x, tern, (str(dy.dtype), pack, codes is None,
                                                                       arith is None, had is None) + flags + extra, b),
                     check=_check_floats, impl=impl)
    args = (dy, x, b, gain, tern, wscale, arith, had, codes, s, r, cpre, pack, *flags)
    da, db, dgain, dbias, dw = core(*args) if zm1 is None else core(*args, zm1)
    if merged and da is not None:
        bsz, h, t, hd = a.shape
        da = da.reshape(bsz, t, h, hd).transpose(1, 2)
    return da, db, dgain, dbias, dw


def _weight_grad_sink(callback, dy, codes, s, pack):
    """For a callback carrying a `dw_sink` (see lean_forward's weight_grad_sink): a function that adds the layer's
    weight gradient dy^T @ (codes * s) straight into the sum the sink names, or None if it cannot (no sum, no kept
    codes, or a case the kernel does not cover). A sum of another shape than the layer's [out, in] is an error: the
    kernel takes its sizes from the sum and would read past dy and the codes."""
    ask = getattr(callback, "dw_sink", None)
    if ask is None or codes is None:
        return None
    acc = ask()
    if acc is None:
        return None
    dy2 = dy.reshape(-1, dy.shape[-1])
    c2 = codes.reshape(-1, codes.shape[-1])
    want = (dy2.shape[1], c2.shape[1] * (2 if pack else 1))
    got = tuple(getattr(acc, "shape", ()))
    if got != want and not (pack and len(got) == 2 and got[0] == want[0] and got[1] == want[1] - 1):
        raise ValueError(f"weight_grad_sink returned a sum of shape {got} for a layer of shape {want}")
    s1 = s.reshape(-1)
    if s1.numel() != dy2.shape[0] or not acc.can_add_matmul(dy2, c2, pack):
        return None
    return partial(acc.add_matmul, dy2, c2, s1, pack)


class _OutputRecipe:
    """What rebuilds a lean layer's output exactly from what that layer keeps anyway (L4 of the low-bit plan): its
    activation codes, quantizer scale, ternary weight (or latent-code handle), layer scale and bias. Filled by the
    gate_up layer's forward when its matmul ran on integer codes (tern_kernels.tern_matmul: an exact integer sum,
    then one fp32 scaling), so a rebuild gives the same bits. The down layer keeps this record instead of gate and
    up, the FFN's widest kept activations (2 x ffn_dim x 2 bytes per token), and rebuilds them in its backward.
    The o layer fills one too: the gate_up layer then keeps it with a reference to the block input (which the qkv
    layer keeps anyway) instead of the fp32 mid-block residual x + o(y), and rebuilds that sum in its backward."""

    __slots__ = ("codes", "s", "tern", "src", "zm1", "wscale", "bias", "pack", "k", "dtype", "split", "site")

    def __init__(self, site=None):
        self.codes, self.site = None, site               # site: the rebuild site (REBUILD_SITES), for profiling

    def fill(self, codes, s, tern, src, zm1, wscale, bias, pack, k, dtype):
        self.codes, self.s, self.tern, self.src, self.zm1 = codes, s, tern, src, zm1
        self.wscale, self.bias, self.pack, self.k, self.dtype = wscale, bias, pack, k, dtype

    def rebuild(self):
        tern, zm1 = self.tern, self.zm1
        if self.src is not None:
            if self.src.check is not None:
                self.src.check()
            tern, zm1 = self.src.codes, self.src.zm1
        q8 = unpack_nibbles(self.codes, self.k) if self.pack else self.codes
        return _tern_linear(q8, tern, self.s, self.wscale, zm1, self.bias, self.dtype)


def _int_path(a, tern, arith, act_bits):
    """True if the layer forward multiplies integer codes (see _int_linear_ok), from its inputs."""
    return (_CFG["int_mm"] and arith is None and act_bits <= 8 and a.is_cuda and tern.dtype == torch.int8
            and _TK.available(a.device))


_KEEP8 = os.environ.get("TBT_KEEP_INT8", "").strip().lower()      # "", "64" (per 64 values) or "row"


def _keep8_ok(t):
    """Keep this float layer input as int8 codes + fp32 scales (TBT_KEEP_INT8) instead of by reference."""
    return (bool(_KEEP8) and t is not None and t.is_cuda and t.dtype in (torch.float32, torch.bfloat16)
            and t.shape[-1] % 64 == 0 and t.numel() >= 1 << 16)


def _q8(t):
    """t -> (int8 codes, fp32 scale per block): symmetric, round to nearest, block 64 along the last dim ("row": the
    whole last dim). Cached on the tensor, so that two layers keeping the same input share one copy."""
    c = getattr(t, "_tbt_q8", None)
    if c is not None and c[2] == t._version:
        return c[0], c[1]
    if _KEEP8 == "row" and t.is_contiguous() and _FK.available(t.device):     # one pass, Triton
        q, sc = _FK.row_q8(t.detach())
        t._tbt_q8 = (q, sc, t._version)
        return q, sc
    blk = t.shape[-1] if _KEEP8 == "row" else 64
    x = t.detach().reshape(-1, blk).float()
    sc = x.abs().amax(1, keepdim=True).clamp_min(1e-30) / 127
    q = torch.round(x / sc).to(torch.int8)
    t._tbt_q8 = (q, sc, t._version)
    return q, sc


def _dq8(q, sc, shape, dtype):
    if sc.dim() == 1:                    # the Triton path's per-row scales
        return _FK.row_dq8(q, sc, dtype)
    return (q.float() * sc).reshape(shape).to(dtype)


class _LeanLayerFn(torch.autograd.Function):
    """inputs: a, b, gain, bias, tern, wscale, latent, had, opts.  Saved: a, b (references), codes, s, r.
    `tern` may be a TernaryCodes: then no ternary tensor is formed or saved; the forward and the backward
    build the float weight from the latent codes (the handle is kept on ctx, its check runs before backward
    reads the codes again)."""

    @staticmethod
    def forward(ctx, a, b, gain, bias, tern, wscale, latent, had, opts):
        pre, act_bits, eps, pack, ste_arith, callback, fast = opts[:7]
        recipe = opts[7] if len(opts) > 7 else None      # ("fill" | "use", _OutputRecipe), see _OutputRecipe
        opts = opts[:7]
        if pre == "relu2_gate":
            pre = _relu2_pre(a)
            opts = (pre,) + tuple(opts[1:])
        arith = latent if ste_arith else None
        run = _fast_layer_forward if fast else _default_layer_forward
        src = zm1 = None
        if isinstance(tern, TernaryCodes):
            src, tern, zm1 = tern, tern.codes, tern.zm1
        y, codes, s, r = run(a, b, gain, bias, tern, wscale, arith, had, pre, act_bits, eps, pack, zm1)
        ctx.opts = opts
        ctx.has_bias = bias is not None
        ctx.src = src
        ctx.recipe = None
        fill = recipe[1] if recipe is not None and recipe[0] == "fill" else (
            recipe[3] if recipe is not None and recipe[0] == "resid" else None)
        if fill is not None and codes is not None and _int_path(a, tern, arith, act_bits):
            fill.fill(codes, s, None if src is not None else tern, src, zm1, wscale, bias, pack, gain.shape[0],
                           y.dtype)
        keep_a, keep_b = a, b
        if (recipe is not None and recipe[0] == "use" and recipe[1].codes is not None and b is not None
                and a.shape == b.shape):                 # gate and up are rebuilt in backward, not kept
            ctx.recipe, ctx.split = recipe[1], a.shape[-1]
            keep_a = keep_b = None
        elif recipe is not None and recipe[0] == "use" and recipe[1].codes is not None and b is None:
            ctx.recipe, ctx.split = recipe[1], 0         # the unsplit gate_up output, rebuilt whole
            keep_a = None
        elif recipe is not None and recipe[0] == "resid" and recipe[2].codes is not None and b is None:
            ctx.recipe, ctx.split = recipe[2], None      # a = x0 + o(y): rebuilt in backward from x0 and o's codes
            keep_a = recipe[1]
        ctx.q8, q8 = None, ()
        if fast and keep_b is None and not str(opts[0]).startswith("relu2") and _keep8_ok(keep_a):
            ctx.q8, q8, keep_a = (keep_a.shape, keep_a.dtype), _q8(keep_a), None
        ctx.save_for_backward(keep_a, keep_b, gain, None if src is not None else tern, wscale, arith, had, codes, s, r,
                              *q8)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        if dy is None:
            return (None,) * 9
        saved = ctx.saved_tensors
        a, b, gain, tern, wscale, arith, had, codes, s, r = saved[:10]
        if ctx.q8 is not None:           # kept as int8 (TBT_KEEP_INT8)
            a = _dq8(saved[10], saved[11], *ctx.q8)
        pre, act_bits, eps, pack, ste_arith, callback, fast = ctx.opts
        need = ctx.needs_input_grad
        if ctx.recipe is not None:       # rebuilt from another layer's codes (same bits), see _OutputRecipe
            if ctx.split is None:        # the mid-block residual: block input + o layer output, as the forward added
                a = a + ctx.recipe.rebuild()
            elif ctx.split == 0:         # the unsplit gate_up output, from the gate_up layer's codes
                a = ctx.recipe.rebuild()
            else:                        # gate and up, from the gate_up layer's codes
                a, b = ctx.recipe.rebuild().split(ctx.split, dim=-1)
            # the record stays: a second backward over a retained graph rebuilds again (it holds only references
            # to codes the layers keep anyway)
        zm1, src = None, ctx.src
        if src is not None:              # rebuild the weight from the codes, which must be the forward's
            if src.check is not None:
                src.check()
            tern, zm1 = src.codes, src.zm1
        # With a callback the latent never receives the gradient (it is passed for ste_arith only), so a sink may take it
        sink = (_weight_grad_sink(callback, dy, codes, s, pack)
                if not (fast and _CFG["grad_mm"] in ("int8_dw", "int8")) else None)   # int8 dW: via the callback
        need_w = (callback is not None or need[6]) and sink is None
        dw_f32 = callback is None          # the latent's .grad is fp32; a callback takes the matmul's dtype (G1)
        if fast:
            flags = (ctx.has_bias and need[3], need[0], need[1], need[2], need_w, dw_f32)
            with torch.autocast(dy.device.type, enabled=False):
                da, db, dgain, dbias, dw = _fast_layer_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r,
                                                                pre, pack, flags, zm1)
                if sink is not None:
                    sink()
                if callback is not None:
                    callback(dw)
                    dw = None
            return da, db, dgain, dbias, None, None, dw, None, None
        with torch.autocast(dy.device.type, enabled=False):
            x = _layer_input(pre, a, b)
            dx, dgain, dbias, dw = _layer_backward(
                dy, x, gain, ctx.has_bias and need[3], tern, wscale, arith, had, codes, s, r, pack,
                need_x=need[0] or need[1], need_gain=need[2], need_w=need_w, zm1=zm1, dw_f32=dw_f32)
            del x
            if sink is not None:
                sink()
            if callback is not None:
                callback(dw)
                dw = None
            da, db = _input_backward(pre, a, b, dx, need[0], need[1])
        return da, db, dgain, dbias, None, None, dw, None, None


def lean_bitlinear(x, tern, scale, gain, bias=None, *, hadamard=None, act_bits=4, eps=1e-6, latent=None,
                   on_weight_grad=None, pack=False, ste_arith=None, pre=None, fast=None, recipe=None):
    """One ternary layer: RMSNorm(gain) -> [block-Hadamard] -> per-token absmax quantizer -> ternary matmul -> [bias].

    x          layer input [..., in]. With pre="merge_heads": the attention output [B, H, T, head_dim], merged
               inside (the copy is not kept). With pre="relu2_gate": a tuple (gate, up), or the unsplit gate_up
               output [..., 2 * in] (then backward returns one gradient for it, see _gate_up); the layer input
               relu(gate)^2 * up is formed inside and recomputed in backward (gate and up are kept, not the product).
    tern       [out, in] ternary codes in {-1, 0, 1}, any dtype (int8 keeps the reference small); or a
               TernaryCodes (latent codes + threshold): then no ternary tensor is formed or kept for backward.
    scale     the layer's weight scale (0-dim tensor or float).
    gain       RMSNorm gain [in].        bias  optional [out].
    hadamard   the block-Hadamard matrix (BitLinear.h) or None.
    latent     optional float latent weight: receives the weight gradient, and enables ste_arith.
    on_weight_grad  optional callback(grad) -> None; see the module docstring.
    pack       store two 4-bit codes per byte (act_bits <= 4 only).
    fast       run the layer's arithmetic through torch.compile (None: the module setting, see configure()).
    """
    if fast is None:
        fast = _CFG["fast"]
    if ste_arith is None:
        ste_arith = latent is not None
    assert not (ste_arith and latent is None), "ste_arith needs the float latent"
    assert not (pack and act_bits > 4), "pack=True needs act_bits <= 4"
    assert act_bits <= 8 or act_bits >= 16, "codes are stored as int8"
    a, b = x if (pre == "relu2_gate" and isinstance(x, (tuple, list))) else (x, None)
    if not torch.is_tensor(scale):
        scale = torch.as_tensor(scale, dtype=torch.float32, device=a.device)
    opts = (pre, act_bits, eps, pack, ste_arith, on_weight_grad, fast) + (() if recipe is None else (recipe,))
    sink = latent if (ste_arith or on_weight_grad is None) else None
    if not torch.is_grad_enabled():      # no graph is wanted: the same forward, without building the codes to keep
        arith = sink if ste_arith else None
        zm1 = None
        if isinstance(tern, TernaryCodes):
            tern, zm1 = tern.codes, tern.zm1
        if fast:    # the same compiled function as with a graph, so that a rebuilt block reproduces this forward
            return _fast_layer_forward(a, b, gain, bias, tern, scale, arith, hadamard, pre, act_bits, eps, pack,
                                       zm1)[0]
        return _layer_forward(_layer_input(pre, a, b), gain, bias, tern, scale, arith, hadamard, act_bits, eps,
                              zm1)[0]
    return _LeanLayerFn.apply(a, b, gain, bias, tern, scale, sink, hadamard, opts)


def lean_layer(m: BitLinear, x, *, tern=None, scale=None, on_weight_grad=None, pack=False, ste_arith=None, pre=None,
               fast=None, recipe=None):
    """`lean_bitlinear` with the parameters of an existing BitLinear. If `tern`/`scale` are not given they are
    computed from the float latent, which then also receives the gradient (unless a callback is given)."""
    assert m.quant == "ternary", "lean_layer reproduces the ternary training path only"
    latent = None
    if tern is None:
        tern, scale = ternary_codes(m.weight)
        latent = m.weight
    return lean_bitlinear(x, tern, scale, m.norm.weight, m.bias, hadamard=m.h if m.use_hadamard else None,
                          act_bits=m.act_bits, eps=m.norm.eps, latent=latent, on_weight_grad=on_weight_grad,
                          pack=pack and m.act_bits <= 4, ste_arith=ste_arith, pre=pre, fast=fast, recipe=recipe)


# ----------------------------------------------------------------------------
# FFN nonlinearity and the final norm
# ----------------------------------------------------------------------------

class _Relu2GateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        ctx.pre = _relu2_pre(gate)       # the backward squares in the dtype this forward squared in
        return _layer_input(ctx.pre, gate, up)

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        if d is None:
            return None, None
        gate, up = ctx.saved_tensors
        return _input_backward(ctx.pre, gate, up, d, *ctx.needs_input_grad)


def relu2_gate(gate, up):
    """relu(gate)^2 * up. Keeps references to gate and up only; relu(gate) and its square are recomputed."""
    return _Relu2GateFn.apply(gate, up)


class _LeanNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, eps, fast=False, out_dtype=None):
        fn = _fast(_norm_forward, str(x.dtype), x.shape[-1], str(out_dtype), check=_check_floats) if fast else _norm_forward
        n, r = fn(x, gain, eps, out_dtype)
        ctx.fast = fast
        ctx.save_for_backward(x, gain, r)
        return n

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        if d is None:
            return None, None, None, None, None
        x, gain, r = ctx.saved_tensors
        if ctx.fast:
            need = ctx.needs_input_grad
            core = _fast(_norm_backward, str(x.dtype), x.shape[-1], str(d.dtype), need[0], need[1], check=_check_floats)
            with torch.autocast(d.device.type, enabled=False):
                dx, dgain = core(d.float(), x, gain, r, need[0], need[1], False)
            return dx, dgain, None, None, None
        with torch.autocast(d.device.type, enabled=False):
            # .float() copies only when d is not fp32. Tested by dtype, not `dn is not d`: under torch.compile
            # the identity test is always true and the incoming gradient would be overwritten in place.
            dx, dgain = _norm_backward(d.float(), x, gain, r, ctx.needs_input_grad[0], ctx.needs_input_grad[1],
                                       own=d.dtype != torch.float32)
        return dx, dgain, None, None, None


def lean_rmsnorm(x, gain, eps=1e-6, fast=None, out_dtype=None):
    """RMSNorm keeping a reference to x and the per-token inverse rms (autograd keeps two fp32 copies).
    out_dtype: dtype of the output (default x's); its gradient arrives in that dtype and is widened to fp32 here."""
    return _LeanNormFn.apply(x, gain, eps, bool(_CFG["fast"] if fast is None else fast), out_dtype)


# ----------------------------------------------------------------------------
# Tied head + cross-entropy, chunk by chunk
# ----------------------------------------------------------------------------

def _core_ce_chunk(hc, e, tg, valid, inv_n, need_grad, unscaled):
    """One chunk of the head and loss, as _ChunkedCEFn.forward computes it, as one pure function: returns the
    chunk's summed loss and d loss / d logits in e's dtype (None without need_grad). hc is in e's dtype already.
    The two gradient matmuls run outside (see _ChunkedCEFn.forward: they take an fp32 output dtype there).
    unscaled: dl is softmax - onehot without the 1/n (see _ChunkedCEFn, K5), and the caller applies inv_n."""
    lp = F.log_softmax(F.linear(hc, e).float(), dim=-1)
    idx = tg.clamp(min=0).unsqueeze(1)
    part = (-lp.gather(1, idx).squeeze(1) * valid).sum()
    if not need_grad:
        return part, None
    sc = 1.0 if unscaled else inv_n
    dl = lp.exp() if unscaled else lp.exp() * inv_n
    # the target entry gets -inv_n added: a select instead of scatter_add (same values bit for bit; the compiler can
    # fuse it with the exp and the scaling instead of materialising the whole fp32 [chunk, vocab] buffer for the scatter)
    hit = torch.arange(dl.shape[1], device=dl.device).unsqueeze(0) == idx
    dl = torch.where(hit, dl - sc, dl)
    return part, (dl * valid.unsqueeze(1)).to(e.dtype)


def _ce_chunk_eager(hc, e, tg, valid, inv_n, need_grad, unscaled):
    """_core_ce_chunk in place on one fp32 [chunk, vocab] buffer (the default path)."""
    lp = F.log_softmax(F.linear(hc, e).float(), dim=-1)          # [chunk, vocab] fp32
    idx = tg.clamp(min=0).unsqueeze(1)
    part = (-lp.gather(1, idx).squeeze(1) * valid).sum()
    if not need_grad:
        return part, None
    # d loss / d logits = (softmax - onehot) / n, built in place on the chunk
    lp.exp_()
    if unscaled:
        lp.scatter_add_(1, idx, torch.full(idx.shape, -1.0, dtype=lp.dtype, device=lp.device))
    else:
        lp.mul_(inv_n)
        lp.scatter_add_(1, idx, (-inv_n).expand(idx.shape).to(lp.dtype))
    lp.mul_(valid.unsqueeze(1))                  # ignored targets get no gradient
    return part, lp.to(e.dtype)


def _de_add(de, dl, hc):
    """de += dl^T @ hc, de fp32 [vocab, d]; de None: this is the first chunk. Returns de.
    G3: on CUDA a 16-bit dl accumulates straight into fp32 (mm/addmm with out_dtype, de written in place by the
    matmul's epilogue): no 16-bit [vocab, d] product per chunk to write, read and add, no zero fill, and no rounding of
    each chunk's product to 16 bits (so not the bits of the form below; more precise). The out_dtype kernels are
    CUDA only; elsewhere, and for fp32, as before."""
    if dl.dtype != torch.float32 and dl.is_cuda:
        if de is None:
            return torch.mm(dl.t(), hc, out_dtype=torch.float32)
        return torch.addmm(de, dl.t(), hc, out_dtype=torch.float32, out=de)
    if de is None:
        de = torch.zeros(dl.shape[1], hc.shape[1], dtype=torch.float32, device=dl.device)
    if dl.dtype == torch.float32:
        return de.addmm_(dl.t(), hc)
    return de.add_(dl.t().mm(hc))


class _ChunkedCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, emb, targets, chunk, ignore_index, need_h, need_e, *extra):
        on_embed_grad = extra[0] if extra else None
        fast = len(extra) > 1 and extra[1]
        summed = len(extra) > 2 and extra[2]          # reduction="sum": no division by the number of valid targets
        d = h.shape[-1]
        h2, tg = h.reshape(-1, d), targets.reshape(-1)
        n = tg.numel()
        cd = F.linear(h2[:1], emb[:1]).dtype          # dtype the caller's autocast gives the head matmul
        valid_all = tg != ignore_index
        if summed:                                    # the sum over valid targets: 0 (and zero gradients) if none is valid
            inv_n = torch.ones((), dtype=torch.float32, device=h.device)
        else:
            inv_n = 1.0 / valid_all.sum()             # fp32 0-dim; inf if nothing is valid (loss is nan, as in torch)
        # K5: an fp16 weight (the packed trainer stores the embedding in fp16) under 16-bit autocast is used as it is,
        # the three head matmuls in fp16, instead of a bf16 copy of the whole embedding (258 MB of traffic per step
        # at 490M, and a 129 MB transient). Only for a callback that takes the embedding gradient with a separate
        # scale (`on_embed_grad.takes_scale`): in fp16, (softmax - onehot) / n would be subnormal (1/n = 2.4e-4 at
        # 4,096 tokens), so dl is formed unscaled and 1/n is applied in fp32 after the matmuls: to h's gradient here,
        # and to the embedding's by the callback, which reads it anyway (tbt/real.py folds it into the update).
        takes_scale = on_embed_grad is not None and getattr(on_embed_grad, "takes_scale", False)
        f16 = (takes_scale and need_e and emb.dtype == torch.float16 and cd in (torch.bfloat16, torch.float16)
               and h.is_cuda)
        gd = torch.float16 if f16 else cd             # dtype of the head's matmuls
        with torch.autocast(h.device.type, enabled=False):
            e = emb if emb.dtype == gd else emb.to(gd)
            dh = torch.empty(n, d, dtype=cd, device=h.device) if need_h else None
            de = None
            total = torch.zeros((), dtype=torch.float32, device=h.device)
            core = _fast(_core_ce_chunk, str(h.dtype), str(gd), tuple(emb.shape), need_h or need_e, f16,
                         check=_check_floats) if fast else _ce_chunk_eager
            for i in range(0, n, chunk):
                hc = h2[i:i + chunk].to(gd)
                part, dl = core(hc, e, tg[i:i + chunk], valid_all[i:i + chunk], inv_n, need_h or need_e, f16)
                total += part
                if dl is None:
                    continue
                if need_h:
                    if f16:                           # fp32 out, scaled in fp32, rounded once to dh's dtype
                        dh[i:i + chunk] = torch.mm(dl, e, out_dtype=torch.float32).mul_(inv_n)
                    else:
                        torch.mm(dl, e, out=dh[i:i + chunk])
                if need_e:
                    de = _de_add(de, dl, hc)
                del dl
            if need_e and de is None:                 # no tokens
                de = torch.zeros(emb.shape, dtype=torch.float32, device=h.device)
        ctx.h_shape, ctx.h_dtype = h.shape, h.dtype
        ctx.n_inputs = 7 + len(extra)
        if on_embed_grad is not None and de is not None:
            if takes_scale:                           # the gradient is de * scale (scale None: de itself)
                on_embed_grad(de, inv_n if f16 else None)
            else:
                on_embed_grad(de)                     # handed over: not stashed, and autograd gets none
            de = None
        ctx.save_for_backward(dh, de)
        return total * inv_n

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        rest = (None,) * (ctx.n_inputs - 2)
        if g is None:
            return (None, None) + rest
        dh, de = ctx.saved_tensors
        if dh is not None:
            # K7: when h is in the stash's dtype (the final norm gives the head's dtype, K4) one out-of-place multiply,
            # no widened copy (not in place: a retained graph runs this twice on the same stash)
            dh = dh.reshape(ctx.h_shape)
            dh = dh * g if dh.dtype == ctx.h_dtype else dh.to(ctx.h_dtype).mul_(g)
        if de is not None:
            de = de * g
        return (dh, de) + rest


def chunked_ce(h, embedding_weight, targets, chunk=1024, ignore_index=-100, on_embed_grad=None, fast=None,
               reduction="mean"):
    """mean cross_entropy(h @ embedding_weight.T, targets), `chunk` tokens at a time.

    Equal to F.cross_entropy(F.linear(h, w).float().view(-1, V), targets.view(-1)) as TernaryLM computes it.
    The gradients for h and for the embedding are computed here, during the forward call, and stashed:
    h's in the matmul dtype ([tokens, d]; bf16 under autocast) and the embedding's in fp32 ([vocab, d], the size
    of the gradient autograd would produce anyway). Transient peak: about 10 bytes x chunk x vocab under bf16
    autocast, 8 in fp32. backward only scales the stashed gradients by the incoming scalar.

    on_embed_grad   optional callback(grad) -> None. It is called once, during this forward call (only when
                    gradients are enabled), with the fp32 [vocab, d] gradient of the returned loss with respect
                    to embedding_weight. The callee owns the tensor: it is not stashed in the loss node
                    (`loss.grad_fn.saved_tensors[1]` is then None), backward makes no scaled copy of it, and
                    autograd gets no gradient for embedding_weight from the head. The gradient is that of the
                    loss itself: a caller that scales the loss before backward() scales it too. With the
                    callback, embedding_weight need not require a gradient.
                    A callback with the attribute `takes_scale = True` is called as callback(grad, scale) instead,
                    the gradient being grad * scale (scale a 0-dim fp32 tensor, or None for grad itself). That lets
                    an fp16 embedding_weight under CUDA autocast be used in fp16 as it is (no 16-bit copy of the
                    whole matrix; the head's matmuls in fp16, which is more precise than bf16 here) with the 1/n of
                    the mean left to the callback (see _ChunkedCEFn.forward).
    fast            run each chunk's arithmetic through torch.compile (None: the module setting).
    reduction       "mean" (torch's: nan if no target is valid) or "sum" (the sum over valid targets, and its
                    gradients; 0 and zero gradients if none is valid). Gradient accumulation sums micro-batches
                    this way and divides by the total count of valid targets once, at the end.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', not {reduction!r}")
    # Which gradients to build is decided here, not from ctx.needs_input_grad inside forward. While
    # torch.compile traces, the output of another custom function reports requires_grad=False (measured:
    # lean_rmsnorm -> chunked_ce lost the gradient for h), so under tracing both are always built.
    grad = torch.is_grad_enabled()
    tracing = torch.compiler.is_compiling()
    args = (h, embedding_weight, targets, int(chunk), int(ignore_index),
            grad and (tracing or h.requires_grad),
            grad and (tracing or embedding_weight.requires_grad or on_embed_grad is not None))
    fast = _CFG["fast"] if fast is None else fast
    if reduction == "sum":
        return _ChunkedCEFn.apply(*args, on_embed_grad, bool(fast), True)
    if fast:
        return _ChunkedCEFn.apply(*args, on_embed_grad, True)
    if on_embed_grad is None:            # the call as it always was: seven inputs
        return _ChunkedCEFn.apply(*args)
    return _ChunkedCEFn.apply(*args, on_embed_grad)


# ----------------------------------------------------------------------------
# Whole model
# ----------------------------------------------------------------------------

def _qkv_split(y, n_heads, n_kv):
    """The qkv output [B, T, C + 2 KV D] -> q [B, H, T, D], k and v [B, KV, T, D] (n_kv = n_heads: [B, T, 3C])."""
    bsz, t, w = y.shape
    d = w // (n_heads + 2 * n_kv)
    q, k, v = y.split([n_heads * d, n_kv * d, n_kv * d], dim=-1)
    return (q.view(bsz, t, n_heads, d).transpose(1, 2), k.view(bsz, t, n_kv, d).transpose(1, 2),
            v.view(bsz, t, n_kv, d).transpose(1, 2))


def _core_split_rope(y, cos, sin, n_heads, n_kv=None):
    """The qkv output -> q, k (rotated) and v, [B, heads, T, D]: the same operations _block_forward runs one by
    one, as one pure function so that the compiler can fuse them (no fp32 temporaries per head)."""
    q, k, v = _qkv_split(y, n_heads, n_kv or n_heads)
    return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v.contiguous()


def _core_unrope_merge(gq, gk, gv, cos, sin):
    """Backward of _core_split_rope: the rotation is linear, so its transpose is the rotation by the opposite angle;
    then the three head-shaped gradients go back side by side as the gradient of the qkv output [B, T, 3C]."""
    gq, gk = _apply_rope(gq, cos, -sin), _apply_rope(gk, cos, -sin)
    b, _, t, d = gq.shape
    return torch.cat([z.transpose(1, 2).reshape(b, t, z.shape[1] * d) for z in (gq, gk, gv)], dim=-1)


class _SplitRopeFn(torch.autograd.Function):
    """Split into heads + rotary step with a hand-written backward that saves nothing but cos and sin (which the
    model holds anyway). Autograd's own backward of the same lines keeps the 3x-wide qkv output alive through the
    views it saves; a compiled function differentiated by the compiler saved more still (measured: +1.4 GiB at 53M).
    Numerics: forward identical to the eager lines. Backward: each gradient element is formed in fp32 and rounded
    once to the activation dtype, where autograd rounds its two terms separately and adds them: not bit-identical."""

    @staticmethod
    def forward(ctx, y, cos, sin, n_heads, n_kv=None):
        ctx.cs = (cos, sin)
        n_kv = n_kv or n_heads
        ctx.heads = (n_heads, n_kv, n_kv)
        ctx.kernels = _FK.rope_ok(y, cos, n_heads, n_kv)
        if _FK.rope_ok(y, cos, n_heads, n_kv):
            return _FK.split_rope(y, cos, sin, n_heads, n_kv)       # one kernel, the same bits
        f = _fast(_core_split_rope, str(y.dtype), tuple(y.shape[1:]), n_heads, n_kv, check=_check_floats)
        return f(y, cos, sin, n_heads, n_kv)

    @staticmethod
    @once_differentiable
    def backward(ctx, gq, gk, gv):
        cos, sin = ctx.cs
        ref = next(g for g in (gq, gk, gv) if g is not None)
        gq, gk, gv = (torch.zeros(ref.shape[0], h, *ref.shape[2:], dtype=ref.dtype, device=ref.device) if g is None
                      else g for g, h in zip((gq, gk, gv), ctx.heads))
        if ctx.kernels:
            return _FK.unrope_merge(gq, gk, gv, cos, sin), None, None, None, None
        f = _fast(_core_unrope_merge, str(ref.dtype), tuple(gq.shape[1:]), tuple(gk.shape[1:]), check=_check_floats)
        return f(gq, gk, gv, cos, sin), None, None, None, None


def _block_forward(blk, x, cos, sin, layer, fuse, fast=False, bi=None, attention=None):
    """One transformer block of TernaryLM through the lean pieces. `layer(m, x, pre=None)` runs one BitLinear.
    fast: the split into heads and the rotary step run as one compiled function (same arithmetic). bi: the block's
    physical index, for a rebuild policy limited to some blocks."""
    at, ff = blk.attn, blk.ffn
    bsz, t, c = x.shape
    blocks = _CFG["rebuild_blocks"]
    on = fuse and _CFG["int_mm"] and torch.is_grad_enabled() and (blocks is None or bi is None or bi in blocks)
    sites = _CFG["rebuild"] if on else frozenset()
    qrec = _OutputRecipe("attention") if "attention" in sites else None
    qkv = layer(at.qkv, x) if qrec is None else layer(at.qkv, x, recipe=("fill", qrec))
    n_kv, win = getattr(at, "n_kv_heads", at.n_heads), getattr(at, "window", 0)
    if attention is not None:
        win = attention
    q, k, v = _split_heads_rope(qkv, cos, sin, at.n_heads, fast, n_kv)   # v is a copy: the qkv output can be freed
    del qkv
    if qrec is not None and qrec.codes is not None:
        y = _AttnRebuildFn.apply(q, k, v, partial(_split_heads_rope, cos=cos, sin=sin, n_heads=at.n_heads, fast=fast,
                                                  n_kv=n_kv), qrec, win)
    else:
        y = _sdpa(q, k, v, win)
    del q, k, v
    x0, orec = x, (_OutputRecipe("resid") if "resid" in sites else None)
    if fuse:
        x = x + (layer(at.o, y, pre="merge_heads") if orec is None else
                 layer(at.o, y, pre="merge_heads", recipe=("fill", orec)))
    else:
        x = x + layer(at.o, y.transpose(1, 2).reshape(bsz, t, c))
    del y
    unsplit = ff.act == "relu2" and fuse and (_CFG["ffn_unsplit"] or (
        _CFG["fused_ffn_bwd"] and fast and x.is_cuda and torch.is_grad_enabled() and _CFG["int_mm"]
        and torch.is_autocast_enabled("cuda") and _FK.available(x.device)))
    rec = _OutputRecipe("ffn") if ("ffn" in sites and ff.act == "relu2") else None
    if orec is not None and orec.codes is not None and x.dtype == x0.dtype:
        gu = layer(ff.gate_up, x, recipe=("resid", x0, orec, rec))
    else:
        gu = layer(ff.gate_up, x) if rec is None else layer(ff.gate_up, x, recipe=("fill", rec))
    del x0
    if unsplit:
        # the unsplit output: the down layer's backward returns one gradient for it (no SplitBackward concat, G4)
        assert gu.shape[-1] == 2 * ff.ffn_dim
        return x + (layer(ff.down, gu, pre="relu2_gate") if rec is None
                    else layer(ff.down, gu, pre="relu2_gate", recipe=("use", rec)))
    g, u = gu.split(ff.ffn_dim, dim=-1)
    del gu
    if ff.act != "relu2":
        x = x + layer(ff.down, F.silu(g) * u)            # SwiGLU arm: plain autograd for the nonlinearity
    elif fuse:
        x = x + (layer(ff.down, (g, u), pre="relu2_gate") if rec is None
                 else layer(ff.down, (g, u), pre="relu2_gate", recipe=("use", rec)))
    else:
        x = x + layer(ff.down, relu2_gate(g, u))
    return x


class _AttnRebuildFn(torch.autograd.Function):
    """Causal attention that keeps neither q, k, v nor anything of its own (L4 of the low-bit plan). inputs: q, k, v,
    split, rec. The qkv layer's record `rec` (_OutputRecipe) rebuilds that layer's output bit for bit from the codes
    it keeps anyway; `split(qkv_out)` gives q, k, v again by the very operations the forward ran (split into heads,
    rotary step), and backward reruns the attention forward from them to take its gradient. The attention output
    is the o layer's input, which that layer keeps."""

    @staticmethod
    def forward(ctx, q, k, v, split, rec, window=0):
        dev = q.device.type
        ctx.split, ctx.rec, ctx.window = split, rec, window
        ctx.amp = (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev))
        return _sdpa(q, k, v, window)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        enabled, dtype = ctx.amp
        dev = dy.device.type
        amp = torch.autocast(dev, dtype=dtype) if enabled else torch.autocast(dev, enabled=False)
        with torch.no_grad(), amp:
            q, k, v = ctx.split(ctx.rec.rebuild())
        q, k, v = (z.detach().requires_grad_() for z in (q, k, v))
        with torch.enable_grad(), amp:
            y = _sdpa(q, k, v, ctx.window)
        dq, dk, dv = torch.autograd.grad(y, (q, k, v), dy)
        return dq, dk, dv, None, None, None


_ATTN = {"default": None, "cudnn": "CUDNN_ATTENTION", "efficient": "EFFICIENT_ATTENTION", "math": "MATH"}
_ATTN_FAILED = set()


def _sdpa(q, k, v, window=0):
    """Causal attention with the kernel _CFG["attn"] names (see configure). The forward and the rebuild's replay
    both come here, so they run the same kernel. Grouped kv heads or a window: tbt.model.attend (FlexAttention)."""
    if callable(window):  # The packed attention policy is also replayed in backward.
        return window(q, k, v)
    if window or k.shape[1] != q.shape[1]:
        return attend(q, k, v, window)
    name = _ATTN.get(_CFG["attn"])
    if name is None or not q.is_cuda or name in _ATTN_FAILED:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    try:
        with sdpa_kernel([getattr(SDPBackend, name)]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    except RuntimeError as e:                            # the kernel does not take these inputs: PyTorch's choice
        _ATTN_FAILED.add(name)
        warnings.warn(f"tbt.lean: attention kernel {name} unavailable ({str(e).splitlines()[0][:120]}); "
                      "using PyTorch's choice", stacklevel=2)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def _split_heads_rope(y, cos, sin, n_heads, fast, n_kv=None):
    """The qkv output -> q, k (rotated), v, as _block_forward forms them (fast: _SplitRopeFn, else eager lines)."""
    if fast:
        return _SplitRopeFn.apply(y, cos, sin, n_heads, n_kv)
    q, k, v = _qkv_split(y, n_heads, n_kv or n_heads)
    return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v.contiguous()


class _RecomputeBlockFn(torch.autograd.Function):
    """One block that keeps only its input. inputs: x, run, *params.

    forward   runs `run(x)` (the block) without a graph and saves a reference to x: nothing else is kept.
    backward  runs `run` again from the saved x, this time with a graph, under the autocast setting the
              forward ran in; backpropagates the incoming gradient through that graph (the lean layer
              functions do the work and fire their weight-gradient callbacks there); returns the gradients
              for x and for `params`; and drops the graph. A second backward over a retained outer graph
              builds the block again.
    `params` are the block's parameters that receive a gradient through autograd (gains, biases, and the
    float latents when no callback takes the weight gradient). They are inputs only so that the outer graph
    reaches them; `run` reads them from the modules.

    The second run must reproduce the first. It does when the block's inputs to `run` have not changed in
    between: the saved x (autograd checks it), the parameters, and the ternary codes and scale. A fused
    optimizer step that updates a layer inside that layer's own backward keeps this true, because backward
    reaches the blocks last first and each block is rebuilt before any of its own layers is updated.
    """

    @staticmethod
    def forward(ctx, x, run, *params):
        dev = x.device.type
        ctx.run, ctx.params = run, params
        ctx.amp = (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev))
        ctx.save_for_backward(x)
        return run(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        if dy is None:
            return (None,) * (2 + len(ctx.params))
        (x,) = ctx.saved_tensors
        need = ctx.needs_input_grad                      # x, run, *params
        enabled, dtype = ctx.amp
        with torch.enable_grad():
            xin = x.detach().requires_grad_(need[0])
            with (torch.autocast(xin.device.type, dtype=dtype) if enabled
                  else torch.autocast(xin.device.type, enabled=False)):
                out = ctx.run(xin)
        wanted = [i for i, p in enumerate(ctx.params) if need[2 + i]]
        # the inner backward runs under whatever autocast setting the outer backward runs under, as the
        # same nodes would without recomputation
        got = torch.autograd.grad(out, ([xin] if need[0] else []) + [ctx.params[i] for i in wanted],
                                  grad_outputs=dy, allow_unused=True)
        del out, xin                                     # the block's graph is gone before the next block is built
        dx = got[0] if need[0] else None
        dparams = [None] * len(ctx.params)
        for i, g in zip(wanted, got[1 if need[0] else 0:]):
            dparams[i] = g
        return (dx, None, *dparams)


def _block_params(blk, latents):
    out = []
    for m in (blk.attn.qkv, blk.attn.o, blk.ffn.gate_up, blk.ffn.down):
        out.append(m.norm.weight)
        if m.bias is not None:
            out.append(m.bias)
        if latents:
            out.append(m.weight)
    return out


def lean_forward(model: TernaryLM, idx, targets=None, *, chunk=1024, pack=False, fuse=False, ste_arith=None,
                 on_weight_grad=None, ternary_source=None, recompute=None, on_embed_grad=None, fast=None,
                 reduction="mean", weight_grad_sink=None):
    """TernaryLM.forward (training path) through the lean pieces, on the model's own parameters.

    Returns the loss, the mean or the sum over valid targets (see `reduction`), or the logits if targets is None
    (the lean path never builds logits otherwise).
    pack            two 4-bit activation codes per byte (when act_bits <= 4).
    fuse            keep less by recomputing two cheap tensors in backward: the FFN product relu(gate)^2 * up
                    (the down layer's input) and the head-merged copy of the attention output (o's input).
    on_weight_grad  callback(layer, grad) -> None for every ternary weight; autograd then gets no weight gradient.
    ternary_source  callable(layer) -> (codes, scale), for weights that no longer have a float latent. `codes`
                    may be a TernaryCodes handle (see there) instead of a ternary tensor.
                    Without it the codes come from `layer.weight` and that latent receives the gradient.
    recompute       keep only each block's input between forward and backward, and run the block a second
                    time when backward reaches it (see _RecomputeBlockFn). One block's values exist at a time.
                    Costs one extra forward of every block per backward pass. `ternary_source` is called again
                    for each layer of a block when that block is rebuilt, and must return what it returned in
                    the forward pass; `on_weight_grad` still fires once per layer use per backward pass, last
                    layer first. `pack` and `fuse` then only shrink the one block that is alive.
    A looped core (Config.loop_iters > 1) runs its blocks several times: `on_weight_grad` then fires once per use of
    a layer, and the caller must sum those gradients before it changes the weight (RealTrainer does).
    on_embed_grad   callback(grad) -> None for the head's fp32 gradient of the embedding, see `chunked_ce`.
    fast            run the arithmetic of the layers, the final norm and the head through torch.compile.
    reduction       of the loss over valid targets: "mean" or "sum" (see chunked_ce).
    weight_grad_sink  optional callable(layer) -> a GradAccumulator or None, asked in each layer's backward. When it
                    returns a sum that can take the gradient in the matmul (GradAccumulator.can_add_matmul: CUDA,
                    bf16, `in` a multiple of 128, activation codes kept), the weight gradient is added into it
                    inside the weight-gradient kernel and never formed; on_weight_grad(layer, None) then follows.
                    Otherwise on_weight_grad gets the gradient as usual. Needs on_weight_grad (it is the
                    callback that carries the sink). The kernel sums fp32 products: the result is not rounded per
                    element to bf16 as the GEMM output of the other path is, so the two differ in the last bits.
    `recompute` and `fast` default to the module settings (see configure(); both off unless set).
    """
    cfg = model.cfg
    assert cfg.quant == "ternary", "lean_forward covers the ternary model only"
    if weight_grad_sink is not None and on_weight_grad is None:
        raise ValueError("weight_grad_sink needs on_weight_grad: the sink is asked on behalf of that callback")
    bsz, t = idx.shape
    if recompute is None:
        recompute = _CFG["recompute"]
    if fast is None:
        fast = _CFG["fast"]

    def layer(m, x, pre=None, recipe=None):
        tern = scale = None
        if ternary_source is not None:
            tern, scale = ternary_source(m)
        cb = None if on_weight_grad is None else partial(on_weight_grad, m)
        if cb is not None and weight_grad_sink is not None:
            cb.dw_sink = partial(weight_grad_sink, m)
        return lean_layer(m, x, tern=tern, scale=scale, on_weight_grad=cb, pack=pack, ste_arith=ste_arith, pre=pre,
                          fast=fast, recipe=recipe)

    x = model.embed(idx)
    cos, sin = model.rope(t)
    for bi in cfg.block_order():                         # a looped core appears several times (Config.block_order)
        blk = model.blocks[bi]
        if recompute and torch.is_grad_enabled():
            params = _block_params(blk, latents=ternary_source is None and on_weight_grad is None)
            x = _RecomputeBlockFn.apply(x, partial(_block_forward, blk, cos=cos, sin=sin, layer=layer, fuse=fuse, fast=fast,
                                                   bi=bi), *params)
        else:
            x = _block_forward(blk, x, cos, sin, layer, fuse, fast, bi)
    # K4: the final norm gives the head's matmul dtype (the autocast dtype; the head casts to it anyway), so no fp32
    # [tokens, d] output is written and re-read chunk by chunk. Same forward bits. Its gradient then arrives in that
    # dtype: the same values as before when the loss is not scaled (backward(gradient=1)); a scaled loss rounds h's
    # gradient once more, to that dtype.
    dev = x.device.type
    hd = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) and x.dtype == torch.float32 else None
    x = lean_rmsnorm(x, model.norm.weight, model.norm.eps, fast=fast, out_dtype=hd)
    w = model.embed.weight if model.lm_head is None else model.lm_head.weight
    if targets is None:
        return F.linear(x, w)
    return chunked_ce(x, w, targets, chunk, on_embed_grad=on_embed_grad, fast=fast, reduction=reduction)


# ----------------------------------------------------------------------------
# Counting what is kept alive for backward
# ----------------------------------------------------------------------------

def saved_for_backward(root, lead_sizes):
    """Walk the autograd graph from `root` (a tensor or grad_fn) and list every tensor a node holds.

    Returns a list of dicts: node, field, shape, dtype, activation (first dimension is in lead_sizes, i.e. it
    scales with tokens per step) and two byte counts:
      bytes          the tensor's own numel x itemsize, each distinct view once. Two equal-sized views of one storage
                     (gate and up) are distinct: the offset is part of the identity.
      storage_bytes  the whole allocation the tensor keeps alive, attributed to the first tensor seen on that
                     storage and 0 for later ones. Larger than `bytes` when a saved view pins a wider tensor.
    Built-in nodes are read through their _saved_* fields, this module's functions through saved_tensors.
    """
    fn0 = root.grad_fn if torch.is_tensor(root) else root
    seen, stack, out, keys, storages = set(), [fn0], [], set(), set()
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        items = []
        if isinstance(fn, torch.autograd.function.BackwardCFunction):
            items = [(f"saved{i}", v) for i, v in enumerate(fn.saved_tensors)]
        else:
            for name in dir(fn):
                if not name.startswith("_saved_"):
                    continue
                try:
                    val = getattr(fn, name)
                except Exception:
                    continue
                for v in (val if isinstance(val, (tuple, list)) else [val]):
                    items.append((name.replace("_saved_", ""), v))
        for field, v in items:
            if not (torch.is_tensor(v) and v.numel() > 1):
                continue
            ptr = v.untyped_storage().data_ptr()
            key = (ptr, v.storage_offset(), v.numel())
            if key in keys:
                continue
            keys.add(key)
            sb = 0 if ptr in storages else v.untyped_storage().nbytes()
            storages.add(ptr)
            out.append(dict(node=type(fn).__name__, field=field, shape=tuple(v.shape), dtype=v.dtype,
                            bytes=v.numel() * v.element_size(), storage_bytes=sb,
                            activation=v.dim() >= 1 and v.shape[0] in lead_sizes))
        stack.extend(n for n, _ in fn.next_functions)
    return out
