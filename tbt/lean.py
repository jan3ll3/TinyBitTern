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
Nothing here is lossy.

Weight gradient. `lean_bitlinear` takes the ternary codes and the layer scale as inputs, so they can come
from a float latent today and from packed codes later. The weight gradient goes to exactly one place:
  on_weight_grad(grad)   if a callback is given: it receives the [out, in] fp32 gradient, returns nothing,
                         and autograd gets no weight gradient (the tensor is freed when the callback returns);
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

from .model import TernaryLM, _apply_rope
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

_CFG = {"fast": _env_on("TBT_LEAN_FAST"), "recompute": _env_on("TBT_LEAN_RECOMPUTE"),
        "backend": os.environ.get("TBT_LEAN_BACKEND", "inductor"),
        "verify": os.environ.get("TBT_LEAN_VERIFY", "first").strip().lower() or "first"}
assert _CFG["verify"] in ("first", "always", "off"), "TBT_LEAN_VERIFY must be first, always or off"
_COMPILED, _FAILED, _SEEN, _CHECKS = {}, {}, {}, {}
_TOL32, _TOL16 = 1e-3, 5e-2     # compiled against default on identical inputs: fp32, and through bf16 matmuls
_FLIP_MAX = 2e-3                # fraction of 4-bit codes that may differ (values exactly on a rounding boundary)


def configure(*, fast=None, recompute=None, backend=None, verify=None):
    """Set the module-level defaults; returns the settings in force. A call made while a graph from an
    earlier forward is still alive does not change that graph: each function remembers its own setting."""
    if fast is not None:
        _CFG["fast"] = bool(fast)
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


def _fast(fn, *key, check=None, mutated=(), ref=None):
    """A torch.compile'd copy of the pure function `fn` for this key (layer kind, widths, dtypes, options).

    Every key gets its own copy of the function's code object, and with it its own compile cache, so that
    many layer shapes do not run into torch.compile's per-function recompile limit. If compiling or running
    the compiled code raises, a warning is given once and the plain function is used for that key.
    check     (out, ref, args) -> (difference, None or reason): compares the compiled result with the plain
              function's on the same inputs, when the `verify` setting asks for it (see the top of this file).
              A disagreement switches this key to the plain function for good, and the plain result is returned.
    mutated   positions of arguments that `fn` writes into; they are compared too.
    ref       the plain function to compare with and to fall back to, when `fn` is not itself the default
              arithmetic but a formulation of it written for the compiler (same signature)."""
    key = (fn.__name__, _CFG["backend"]) + key
    plain = fn if ref is None else ref
    c = _COMPILED.get(key)
    if c is not None:
        return c
    if key in _FAILED:
        return plain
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

def _norm_forward(x, gain, eps):
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    n = (xf * r) * gain.float()
    # No cast when it would be a no-op: a custom function whose forward returns the result of a no-op
    # .to() gets all-zero gradients under torch.compile (measured, PyTorch 2.11, aot_eager).
    return (n if n.dtype == x.dtype else n.to(x.dtype)), r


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

def _layer_input(pre, a, b):
    """The tensor BitLinear would receive, from what the function was given."""
    if pre is None:
        return a
    if pre == "merge_heads":             # a: attention output [B, H, T, head_dim]
        bsz, h, t, hd = a.shape
        return a.transpose(1, 2).reshape(bsz, t, h * hd)
    if pre == "relu2_gate":              # a: gate, b: up
        return F.relu(a).square() * b
    raise ValueError(pre)


def _input_backward(pre, a, b, dx, need_a, need_b):
    if dx is None:
        return None, None
    if pre is None:
        return dx, None
    if pre == "merge_heads":
        bsz, h, t, hd = a.shape
        return dx.view(bsz, t, h, hd).transpose(1, 2), None
    rg = F.relu(a)
    da = (dx * b) * (2 * rg) if need_a else None
    db = dx * rg.square() if need_b else None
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
        nf = ste(q * s, nf) if latent is not None else q * s
    w = _eff_weight(tern, wscale, latent, zm1)
    y = F.linear(nf.to(dtype), w.to(dtype), None if bias is None else bias.to(dtype))
    return y, q, s, r


def _layer_backward(dy, x, gain, need_bias, tern, wscale, latent, had, codes, s, r, pack,
                    need_x, need_gain, need_w, zm1=None):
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
        dw = dy2.t().mm(xin.reshape(-1, nin)).float()        # straight-through: this is the latent's gradient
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
                         need_bias, need_a, need_b, need_gain, need_w, zm1=None):
    """Everything _LeanLayerFn.backward computes, as one pure function. The weight gradient is returned,
    not handed to the callback: the callback stays outside the compiled code."""
    x = _layer_input(pre, a, b)
    dx, dgain, dbias, dw = _layer_backward(dy, x, gain, need_bias, tern, wscale, arith, had, codes, s, r, pack,
                                           need_a or need_b, need_gain, need_w, zm1)
    da, db = _input_backward(pre, a, b, dx, need_a, need_b)
    return da, db, dgain, dbias, dw


def _layer_key(pre, a, tern, opts_rest):
    return (pre, str(a.dtype), a.dim(), tuple(tern.shape)) + opts_rest


_QMAX = {}


def _fast_input(pre, a, b):
    """_layer_input written for the compiler. relu2_gate on bf16 without autocast: eager rounds the square and the
    product to bf16 one after the other; the compiler would keep both in fp32. A product of two bf16 values is exact
    in fp32, so rounding it with _round_bf16 gives the eager bits. (Under autocast, square() runs in fp32 and the
    product is fp32 in eager too; the compiler then gives the same bits from _layer_input as it is.)"""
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
    core = _fast(_fast_layer_core_in, *_layer_key(pre, a, tern, (act_bits, pack, bias is None, arith is None,
                                                                 had is None) + extra),
                 check=_check_layer_forward_in, ref=_ref_layer_core_in)
    args = (a, b, gain, bias, tern, wscale, arith, had, qmax, eps, act_bits, pack, pre)
    return core(*args) if zm1 is None else core(*args, zm1)


def _fast_layer_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack, flags, zm1=None):
    """_core_layer_backward through torch.compile; the head merge and its inverse stay outside, as above."""
    merged = pre == "merge_heads"
    x, cpre = (_layer_input(pre, a, None), None) if merged else (a, pre)
    extra = () if zm1 is None else ("from_codes", str(tern.dtype))
    core = _fast(_core_layer_backward, *_layer_key(cpre, x, tern, (str(dy.dtype), pack, codes is None, arith is None,
                                                                   had is None) + flags + extra), check=_check_floats)
    args = (dy, x, b, gain, tern, wscale, arith, had, codes, s, r, cpre, pack, *flags)
    da, db, dgain, dbias, dw = core(*args) if zm1 is None else core(*args, zm1)
    if merged and da is not None:
        bsz, h, t, hd = a.shape
        da = da.reshape(bsz, t, h, hd).transpose(1, 2)
    return da, db, dgain, dbias, dw


class _LeanLayerFn(torch.autograd.Function):
    """inputs: a, b, gain, bias, tern, wscale, latent, had, opts.  Saved: a, b (references), codes, s, r.
    `tern` may be a TernaryCodes: then no ternary tensor is formed or saved; the forward and the backward
    build the float weight from the latent codes (the handle is kept on ctx, its check runs before backward
    reads the codes again)."""

    @staticmethod
    def forward(ctx, a, b, gain, bias, tern, wscale, latent, had, opts):
        pre, act_bits, eps, pack, ste_arith, callback, fast = opts
        arith = latent if ste_arith else None
        run = _fast_layer_forward if fast else _default_layer_forward
        src = zm1 = None
        if isinstance(tern, TernaryCodes):
            src, tern, zm1 = tern, tern.codes, tern.zm1
        y, codes, s, r = run(a, b, gain, bias, tern, wscale, arith, had, pre, act_bits, eps, pack, zm1)
        ctx.opts = opts
        ctx.has_bias = bias is not None
        ctx.src = src
        ctx.save_for_backward(a, b, gain, None if src is not None else tern, wscale, arith, had, codes, s, r)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        if dy is None:
            return (None,) * 9
        a, b, gain, tern, wscale, arith, had, codes, s, r = ctx.saved_tensors
        pre, act_bits, eps, pack, ste_arith, callback, fast = ctx.opts
        need = ctx.needs_input_grad
        zm1, src = None, ctx.src
        if src is not None:              # rebuild the weight from the codes, which must be the forward's
            if src.check is not None:
                src.check()
            tern, zm1 = src.codes, src.zm1
        if fast:
            flags = (ctx.has_bias and need[3], need[0], need[1], need[2], callback is not None or need[6])
            with torch.autocast(dy.device.type, enabled=False):
                da, db, dgain, dbias, dw = _fast_layer_backward(dy, a, b, gain, tern, wscale, arith, had, codes, s, r,
                                                                pre, pack, flags, zm1)
                if callback is not None:
                    callback(dw)
                    dw = None
            return da, db, dgain, dbias, None, None, dw, None, None
        with torch.autocast(dy.device.type, enabled=False):
            x = _layer_input(pre, a, b)
            dx, dgain, dbias, dw = _layer_backward(
                dy, x, gain, ctx.has_bias and need[3], tern, wscale, arith, had, codes, s, r, pack,
                need_x=need[0] or need[1], need_gain=need[2], need_w=callback is not None or need[6], zm1=zm1)
            del x
            if callback is not None:
                callback(dw)
                dw = None
            da, db = _input_backward(pre, a, b, dx, need[0], need[1])
        return da, db, dgain, dbias, None, None, dw, None, None


def lean_bitlinear(x, tern, scale, gain, bias=None, *, hadamard=None, act_bits=4, eps=1e-6, latent=None,
                   on_weight_grad=None, pack=False, ste_arith=None, pre=None, fast=None):
    """One ternary layer: RMSNorm(gain) -> [block-Hadamard] -> per-token absmax quantizer -> ternary matmul -> [bias].

    x          layer input [..., in]. With pre="merge_heads": the attention output [B, H, T, head_dim], merged
               inside (the copy is not kept). With pre="relu2_gate": a tuple (gate, up); the layer input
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
    a, b = x if pre == "relu2_gate" else (x, None)
    if not torch.is_tensor(scale):
        scale = torch.as_tensor(scale, dtype=torch.float32, device=a.device)
    opts = (pre, act_bits, eps, pack, ste_arith, on_weight_grad, fast)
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
               fast=None):
    """`lean_bitlinear` with the parameters of an existing BitLinear. If `tern`/`scale` are not given they are
    computed from the float latent, which then also receives the gradient (unless a callback is given)."""
    assert m.quant == "ternary", "lean_layer reproduces the ternary training path only"
    latent = None
    if tern is None:
        tern, scale = ternary_codes(m.weight)
        latent = m.weight
    return lean_bitlinear(x, tern, scale, m.norm.weight, m.bias, hadamard=m.h if m.use_hadamard else None,
                          act_bits=m.act_bits, eps=m.norm.eps, latent=latent, on_weight_grad=on_weight_grad,
                          pack=pack and m.act_bits <= 4, ste_arith=ste_arith, pre=pre, fast=fast)


# ----------------------------------------------------------------------------
# FFN nonlinearity and the final norm
# ----------------------------------------------------------------------------

class _Relu2GateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        return F.relu(gate).square() * up

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        if d is None:
            return None, None
        gate, up = ctx.saved_tensors
        return _input_backward("relu2_gate", gate, up, d, *ctx.needs_input_grad)


def relu2_gate(gate, up):
    """relu(gate)^2 * up. Keeps references to gate and up only; relu(gate) and its square are recomputed."""
    return _Relu2GateFn.apply(gate, up)


class _LeanNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, eps, fast=False):
        n, r = (_fast(_norm_forward, str(x.dtype), x.shape[-1], check=_check_floats) if fast else _norm_forward)(x, gain, eps)
        ctx.fast = fast
        ctx.save_for_backward(x, gain, r)
        return n

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        if d is None:
            return None, None, None
        x, gain, r = ctx.saved_tensors
        if ctx.fast:
            need = ctx.needs_input_grad
            core = _fast(_norm_backward, str(x.dtype), x.shape[-1], str(d.dtype), need[0], need[1], check=_check_floats)
            with torch.autocast(d.device.type, enabled=False):
                dx, dgain = core(d.float(), x, gain, r, need[0], need[1], False)
            return dx, dgain, None, None
        with torch.autocast(d.device.type, enabled=False):
            # .float() copies only when d is not fp32. Tested by dtype, not `dn is not d`: under torch.compile
            # the identity test is always true and the incoming gradient would be overwritten in place.
            dx, dgain = _norm_backward(d.float(), x, gain, r, ctx.needs_input_grad[0], ctx.needs_input_grad[1],
                                       own=d.dtype != torch.float32)
        return dx, dgain, None


def lean_rmsnorm(x, gain, eps=1e-6, fast=None):
    """RMSNorm keeping a reference to x and the per-token inverse rms (autograd keeps two fp32 copies)."""
    if _CFG["fast"] if fast is None else fast:
        return _LeanNormFn.apply(x, gain, eps, True)
    return _LeanNormFn.apply(x, gain, eps)


# ----------------------------------------------------------------------------
# Tied head + cross-entropy, chunk by chunk
# ----------------------------------------------------------------------------

def _core_ce_chunk(hc, e, tg, valid, inv_n, de, need_h, need_e):
    """One chunk of the head and loss, as _ChunkedCEFn.forward computes it, as one pure function: returns the
    chunk's summed loss and its gradient for h, and adds its gradient for the embedding into `de`."""
    cd = e.dtype
    hc = hc.to(cd)
    lp = F.log_softmax(F.linear(hc, e).float(), dim=-1)
    idx = tg.clamp(min=0).unsqueeze(1)
    part = (-lp.gather(1, idx).squeeze(1) * valid).sum()
    if not (need_h or need_e):
        return part, None
    dl = lp.exp() * inv_n
    # the target entry gets -inv_n added: a select instead of scatter_add (same values bit for bit; the compiler can
    # fuse it with the exp and the scaling instead of materialising the whole fp32 [chunk, vocab] buffer for the scatter)
    hit = torch.arange(dl.shape[1], device=dl.device).unsqueeze(0) == idx
    dl = torch.where(hit, dl - inv_n, dl)
    dl = (dl * valid.unsqueeze(1)).to(cd)
    dh = dl.mm(e) if need_h else None
    if need_e:
        if cd == torch.float32:
            de.addmm_(dl.t(), hc)
        else:
            de.add_(dl.t().mm(hc))
    return part, dh


class _ChunkedCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, emb, targets, chunk, ignore_index, need_h, need_e, *extra):
        on_embed_grad = extra[0] if extra else None
        fast = len(extra) > 1 and extra[1]
        d = h.shape[-1]
        h2, tg = h.reshape(-1, d), targets.reshape(-1)
        n = tg.numel()
        cd = F.linear(h2[:1], emb[:1]).dtype          # dtype the caller's autocast gives the head matmul
        valid_all = tg != ignore_index
        inv_n = 1.0 / valid_all.sum()                 # fp32 0-dim; inf if nothing is valid (loss is nan, as in torch)
        with torch.autocast(h.device.type, enabled=False):
            e = emb.to(cd)
            dh = torch.empty(n, d, dtype=cd, device=h.device) if need_h else None
            de = torch.zeros(emb.shape, dtype=torch.float32, device=h.device) if need_e else None
            total = torch.zeros((), dtype=torch.float32, device=h.device)
            core = _fast(_core_ce_chunk, str(h.dtype), str(cd), tuple(emb.shape), need_h, need_e,
                         check=_check_floats, mutated=(5,)) if fast else None
            for i in range(0, n, chunk):
                if fast:
                    part, dhc = core(h2[i:i + chunk], e, tg[i:i + chunk], valid_all[i:i + chunk], inv_n, de, need_h, need_e)
                    total += part
                    if need_h:
                        dh[i:i + chunk] = dhc
                    continue
                hc = h2[i:i + chunk].to(cd)
                lp = F.log_softmax(F.linear(hc, e).float(), dim=-1)          # [chunk, vocab] fp32
                valid = valid_all[i:i + chunk]
                idx = tg[i:i + chunk].clamp(min=0).unsqueeze(1)
                total += (-lp.gather(1, idx).squeeze(1) * valid).sum()
                if not (need_h or need_e):
                    continue
                # d loss / d logits = (softmax - onehot) / n, built in place on the chunk
                lp.exp_().mul_(inv_n)
                lp.scatter_add_(1, idx, (-inv_n).expand(idx.shape).to(lp.dtype))
                lp.mul_(valid.unsqueeze(1))                  # ignored targets get no gradient
                dl = lp.to(cd)
                del lp
                if need_h:
                    dh[i:i + chunk] = dl.mm(e)
                if need_e:
                    if cd == torch.float32:
                        de.addmm_(dl.t(), hc)
                    else:
                        de.add_(dl.t().mm(hc))
                del dl
        ctx.h_shape, ctx.h_dtype = h.shape, h.dtype
        ctx.n_inputs = 7 + len(extra)
        if on_embed_grad is not None and de is not None:
            on_embed_grad(de)                         # handed over: not stashed, and autograd gets none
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
            dh = dh.reshape(ctx.h_shape).to(ctx.h_dtype) * g
        if de is not None:
            de = de * g
        return (dh, de) + rest


def chunked_ce(h, embedding_weight, targets, chunk=1024, ignore_index=-100, on_embed_grad=None, fast=None):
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
    fast            run each chunk's arithmetic through torch.compile (None: the module setting).
    """
    # Which gradients to build is decided here, not from ctx.needs_input_grad inside forward. While
    # torch.compile traces, the output of another custom function reports requires_grad=False (measured:
    # lean_rmsnorm -> chunked_ce lost the gradient for h), so under tracing both are always built.
    grad = torch.is_grad_enabled()
    tracing = torch.compiler.is_compiling()
    args = (h, embedding_weight, targets, int(chunk), int(ignore_index),
            grad and (tracing or h.requires_grad),
            grad and (tracing or embedding_weight.requires_grad or on_embed_grad is not None))
    if _CFG["fast"] if fast is None else fast:
        return _ChunkedCEFn.apply(*args, on_embed_grad, True)
    if on_embed_grad is None:            # the call as it always was: seven inputs
        return _ChunkedCEFn.apply(*args)
    return _ChunkedCEFn.apply(*args, on_embed_grad)


# ----------------------------------------------------------------------------
# Whole model
# ----------------------------------------------------------------------------

def _core_split_rope(y, cos, sin, n_heads):
    """The qkv output [B, T, 3C] -> q, k (rotated) and v, each [B, H, T, C/H]: the same operations _block_forward
    runs one by one, as one pure function so that the compiler can fuse them (no fp32 temporaries per head)."""
    bsz, t, c3 = y.shape
    c = c3 // 3
    q, k, v = y.split(c, dim=-1)
    q, k, v = (z.view(bsz, t, n_heads, c // n_heads).transpose(1, 2) for z in (q, k, v))
    return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v.contiguous()


def _core_unrope_merge(gq, gk, gv, cos, sin):
    """Backward of _core_split_rope: the rotation is linear, so its transpose is the rotation by the opposite angle;
    then the three head-shaped gradients go back side by side as the gradient of the qkv output [B, T, 3C]."""
    gq, gk = _apply_rope(gq, cos, -sin), _apply_rope(gk, cos, -sin)
    b, h, t, d = gq.shape
    return torch.cat([z.transpose(1, 2).reshape(b, t, h * d) for z in (gq, gk, gv)], dim=-1)


class _SplitRopeFn(torch.autograd.Function):
    """Split into heads + rotary step with a hand-written backward that saves nothing but cos and sin (which the
    model holds anyway). Autograd's own backward of the same lines keeps the 3x-wide qkv output alive through the
    views it saves; a compiled function differentiated by the compiler saved more still (measured: +1.4 GiB at 53M).
    Numerics: forward identical to the eager lines. Backward: each gradient element is formed in fp32 and rounded
    once to the activation dtype, where autograd rounds its two terms separately and adds them: not bit-identical."""

    @staticmethod
    def forward(ctx, y, cos, sin, n_heads):
        ctx.cs = (cos, sin)
        f = _fast(_core_split_rope, str(y.dtype), tuple(y.shape[1:]), n_heads, check=_check_floats)
        return f(y, cos, sin, n_heads)

    @staticmethod
    @once_differentiable
    def backward(ctx, gq, gk, gv):
        cos, sin = ctx.cs
        ref = next(g for g in (gq, gk, gv) if g is not None)
        gq, gk, gv = (torch.zeros_like(ref) if g is None else g for g in (gq, gk, gv))
        f = _fast(_core_unrope_merge, str(ref.dtype), tuple(ref.shape[1:]), check=_check_floats)
        return f(gq, gk, gv, cos, sin), None, None, None


def _block_forward(blk, x, cos, sin, layer, fuse, fast=False):
    """One transformer block of TernaryLM through the lean pieces. `layer(m, x, pre=None)` runs one BitLinear.
    fast: the split into heads and the rotary step run as one compiled function (same arithmetic)."""
    at, ff = blk.attn, blk.ffn
    bsz, t, c = x.shape
    if fast:
        q, k, v = _SplitRopeFn.apply(layer(at.qkv, x), cos, sin, at.n_heads)
    else:
        q, k, v = layer(at.qkv, x).split(c, dim=-1)
        q, k, v = (z.view(bsz, t, at.n_heads, at.head_dim).transpose(1, 2) for z in (q, k, v))
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        v = v.contiguous()               # a copy of one third, so the 3x-wide qkv output can be freed
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    del q, k, v
    if fuse:
        x = x + layer(at.o, y, pre="merge_heads")
    else:
        x = x + layer(at.o, y.transpose(1, 2).reshape(bsz, t, c))
    del y
    g, u = layer(ff.gate_up, x).split(ff.ffn_dim, dim=-1)
    if ff.act != "relu2":
        x = x + layer(ff.down, F.silu(g) * u)            # SwiGLU arm: plain autograd for the nonlinearity
    elif fuse:
        x = x + layer(ff.down, (g, u), pre="relu2_gate")
    else:
        x = x + layer(ff.down, relu2_gate(g, u))
    return x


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
                 on_weight_grad=None, ternary_source=None, recompute=None, on_embed_grad=None, fast=None):
    """TernaryLM.forward (training path) through the lean pieces, on the model's own parameters.

    Returns the mean loss (or the logits if targets is None; the lean path never builds logits otherwise).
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
                    the forward pass; `on_weight_grad` still fires once per layer per backward pass, last
                    layer first. `pack` and `fuse` then only shrink the one block that is alive.
    on_embed_grad   callback(grad) -> None for the head's fp32 gradient of the embedding, see `chunked_ce`.
    fast            run the arithmetic of the layers, the final norm and the head through torch.compile.
    `recompute` and `fast` default to the module settings (see configure(); both off unless set).
    """
    cfg = model.cfg
    assert cfg.quant == "ternary", "lean_forward covers the ternary model only"
    bsz, t = idx.shape
    if recompute is None:
        recompute = _CFG["recompute"]
    if fast is None:
        fast = _CFG["fast"]

    def layer(m, x, pre=None):
        tern = scale = None
        if ternary_source is not None:
            tern, scale = ternary_source(m)
        cb = None if on_weight_grad is None else partial(on_weight_grad, m)
        return lean_layer(m, x, tern=tern, scale=scale, on_weight_grad=cb, pack=pack, ste_arith=ste_arith, pre=pre,
                          fast=fast)

    x = model.embed(idx)
    cos, sin = model.rope_cos[:t], model.rope_sin[:t]
    for blk in model.blocks:
        if recompute and torch.is_grad_enabled():
            params = _block_params(blk, latents=ternary_source is None and on_weight_grad is None)
            x = _RecomputeBlockFn.apply(x, partial(_block_forward, blk, cos=cos, sin=sin, layer=layer, fuse=fuse, fast=fast),
                                        *params)
        else:
            x = _block_forward(blk, x, cos, sin, layer, fuse, fast)
    x = lean_rmsnorm(x, model.norm.weight, model.norm.eps, fast=fast)
    w = model.embed.weight if model.lm_head is None else model.lm_head.weight
    if targets is None:
        return F.linear(x, w)
    return chunked_ce(x, w, targets, chunk, on_embed_grad=on_embed_grad, fast=fast)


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
