"""Real packed S4: AdamW for ternary latent weights with no fp32 copy of the weight or its moments.

`tbt/lowbit_opt.py` simulates this in fp32. Here the state is actually stored packed:

  codes     int8 (int16 above 8 bits)   midrise index j in [-n, n-1], n = 2^(bits-1); latent = (j + 0.5) * s
  s, g_ref, am  fp32 scalars            grid step; absmean right after the last rebuild; absmean now
  m_q, v_q  uint8, two 4-bit codes per byte (element 2i in the low nibble, 2i+1 in the high nibble)
  m_scale, v_scale                      one scale per block of 128 weights (bf16 by default, see below)

  8-bit latent: 1 + 0.5 + 0.5 + 2 * 2 / 128 = 2.03125 bytes per weight (fp32 AdamW: 12).

4-bit codes
  m   bit 3 = sign, bits 0-2 = level k in 0..7, value = sign * (k / 7)^2 * m_scale[block]
  v   k in 0..15, sqrt(v) = (k + 1) / 16 * v_scale[block]   (zero excluded, so 1/sqrt(v) stays bounded)

Rules are those of LowBitAdamW(lat_bits=8, grid="midrise", lat_round="sr", m_bits=4, m_round="sr",
v_bits=4, regrid_tol=0.05), with the same arithmetic in the same order and the same order of random
draws (per step: one draw of the weight's shape for the latent, then one of [blocks, 128] for m), so
with `scale_dtype=torch.float32` the result equals the simulation bit for bit (test_packed_opt.py).

Block scale dtype
  float32   what the simulation computes (it never rounds its block scales). 2.0625 bytes per weight.
  bfloat16  default. 16 bits, 8-bit significand, full fp32 exponent range. 2.03125 bytes per weight.
  float16   16 bits, 11-bit significand, but nothing below 6e-8 and coarse below about 1e-5. Per-weight
            gradients do get that small (AdamW's eps is 1e-8): at a gradient scale of 1e-8 the applied
            update came out 11% too large in test_packed_opt.py section 3. Fine above about 1e-5.
  How a 16-bit scale is rounded matters, because the moments are re-quantized every step:
    m  rounded UP, so no |m| / scale exceeds 1, nothing clips, and stochastic rounding stays unbiased.
    v  rounded to NEAREST. Rounding up would be a bias that compounds: the block maximum is stored as
       exactly the scale, so it would be pushed up a little every step against a decay of only
       1 - beta2 per step. Measured with bf16: updates 1-2% too small. With nearest: no measurable bias.

Transient memory
  A step dequantizes into fp32 temporaries and frees them before it returns. With chunk=None (the
  default for the ternary state, and the mode that equals the simulation bit for bit) the peak is about
  3.6 fp32 copies of the tensor. With chunk=K the tensor is processed K weights at a time and the peak is
  about 3.6 fp32 copies of K weights, whatever the tensor's size. Whether to rebuild the grid depends on
  the whole tensor, which a chunked step only knows after its last chunk, so the chunked ternary step
  differs from the simulation in three ways, none of which changes the rules: random numbers are drawn
  in a different order; a rebuild happens one step after the drift is seen; and the new grid step is
  solved from the codes as they are before that step's update (exactly, from a histogram) instead of
  from the float latent after it. v stays bit-equal either way.

Fast step (fast=True)
  The reference step makes a few dozen elementwise passes with temporaries and reads one number back from
  the device per tensor (the drift check), which on a GPU costs far more than the arithmetic. With
  fast=True, on CUDA with Triton, a step is one fused kernel launch per tensor that reads the packed state
  and the gradient and writes the packed state back: no weight-sized temporary, no blocking read.
    * Rules: unchanged, except that the ternary state rebuilds its grid one step after the drift is seen
      (the sum that decides it is copied to the host without blocking and read at the start of the next
      step), exactly as the chunked step does. A step that rebuilds runs as the plain chunked step.
    * Arithmetic: the plain PyTorch path's on CUDA, operation for operation. With fast_rng="torch" the
      kernel is given torch.rand numbers drawn in the plain path's order, and every stored tensor then
      equals the plain deferred path (fast=True, fused=False) bit for bit; `am` is computed as
      s * sum|j + 0.5| / numel and agrees to fp32 rounding (test_packed_opt.py section 9).
    * Random numbers: by default (fast_rng="philox") generated inside the kernel, Philox-4x32-10 keyed by a
      per-tensor seed with counter (byte index, step number). Deterministic, kept in state_dict, and
      independent of the torch generators, so a fast run is to the reference what another seed is.
    * The kernel covers bf16 and fp32 block scales. With fp16 scales, or without CUDA or Triton,
      fast=True falls back to plain PyTorch (the ternary state then uses the plain deferred step, so its
      rules do not depend on where it runs).

Everything else is plain PyTorch tensor code and runs on CPU or CUDA.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .quant import EPS

try:                                   # only the fused GPU step (fast=True on CUDA) needs Triton
    import triton
    import triton.language as tl
except Exception:                      # pragma: no cover
    triton = tl = None

BLOCK = 128
_M_LEVELS = 7      # 4-bit m: sign + 3-bit level, levels (k / 7)^2
_V_LEVELS = 16     # 4-bit v: sqrt(v) on (k + 1) / 16 of the block max


# ----------------------------------------------------------------------------------------------
# 4-bit packing and block scales
# ----------------------------------------------------------------------------------------------

def pack4(c: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 2k] with values 0..15 -> uint8 [..., k]; element 2i in the low nibble."""
    c = c.view(*c.shape[:-1], -1, 2)
    return c[..., 0] | (c[..., 1] << 4)


def unpack4(b: torch.Tensor) -> torch.Tensor:
    """uint8 [..., k] -> uint8 [..., 2k] with values 0..15."""
    return torch.stack((b & 15, b >> 4), -1).view(*b.shape[:-1], -1)


def round_scale(a: torch.Tensor, dtype, up: bool) -> torch.Tensor:
    """Positive fp32 block scales -> values representable in `dtype`, returned as fp32.
    up=True: the smallest representable value >= a, so every |x| / scale <= 1 and the block maximum never
    clips (used for m, where it keeps stochastic rounding unbiased).
    up=False: the nearest representable value (used for v; see the module docstring for why)."""
    if dtype == torch.float32:
        return a
    if dtype == torch.float16:
        a = a.clamp(2.0 ** -24, torch.finfo(torch.float16).max)     # smallest positive fp16 .. largest
    h = a.to(dtype)
    if up:
        # for a non-negative float, the next representable value up is the bit pattern plus one
        h = torch.where(h.float() < a, (h.view(torch.int16) + 1).view(dtype), h)
    return h.float()


_LUT_CACHE: dict = {}


def _luts(device):
    """256-entry tables: packed byte -> the two dequantized 4-bit values (before the block scale)."""
    key = str(device)
    if key not in _LUT_CACHE:
        # Built on the target device with the simulation's own operations, (k / n).square(): CUDA divides by
        # a Python scalar as a multiplication by its reciprocal, which differs from CPU division in the last
        # bit for some k, and the table has to carry whatever the simulation would compute on that device.
        c = torch.arange(16, device=device)
        mag = ((c & 7).float() / _M_LEVELS).square()
        m_val = torch.where(c >= 8, -mag, mag)
        v_val = (c.float() + 1) / _V_LEVELS
        b = torch.arange(256, device=device)
        lo, hi = b & 15, b >> 4
        _LUT_CACHE[key] = (torch.stack((m_val[lo], m_val[hi]), 1), torch.stack((v_val[lo], v_val[hi]), 1))
    return _LUT_CACHE[key]


def sr_to_fp16(x: torch.Tensor, generator=None) -> torch.Tensor:
    """Stochastic rounding of fp32 to fp16: picks one of the two neighbouring fp16 values with
    probability linear in x, so the expectation is x. Values beyond the fp16 range saturate."""
    a = x.abs().clamp_(max=torch.finfo(torch.float16).max)
    h = a.to(torch.float16)
    bits = h.view(torch.int16)
    lo = torch.where(h.float() > a, bits - 1, bits)             # largest fp16 <= a (a >= 0)
    lo_f, hi_f = lo.view(torch.float16).float(), (lo + 1).view(torch.float16).float()
    up = torch.rand(a.shape, device=a.device, generator=generator) < (a - lo_f) / (hi_f - lo_f)
    mag = (lo + up.to(torch.int16)).view(torch.float16)
    return torch.where(x < 0, -mag, mag)


# ----------------------------------------------------------------------------------------------
# Fused GPU step (fast=True on CUDA): one kernel launch per tensor per step
# ----------------------------------------------------------------------------------------------
#
# Each kernel reads the packed state and the gradient, and writes the packed state back, with no
# weight-sized temporary. One program handles R blocks; the two 4-bit codes of a byte are handled as an
# "even" and an "odd" element, so every tensor in the kernel has shape [R, block / 2].
#
# The arithmetic is the plain-PyTorch path's on CUDA, operation for operation, so that with the same
# random numbers the stored result is bit-equal to it (test_packed_opt.py section 9). What that takes:
#   * contraction of a * b + c into a fused multiply-add is switched off (enable_fp_fusion=False), and
#     tl.math.fma is used exactly where torch fuses: add_(x, alpha=c) computes fma(x, c, self) on CUDA;
#   * torch on CUDA divides by a Python scalar d as a multiplication by fp32(1 / d), so the bias
#     corrections arrive as reciprocals and k / 7 is k * fp32(1 / 7);
#   * division by a tensor and sqrt are the correctly rounded div_rn and sqrt_rn (Triton's plain "/" and
#     sqrt are the approximate ones);
#   * rounding to bf16 is done on the bit pattern (nearest even for v's scale, up for m's);
#   * a product that feeds an addition which torch does not fuse is written fma(a, b, 0.0), which is the
#     rounded product and cannot be merged into the addition. Switching fusion off is not enough: on this
#     GPU generation the compiler's two-wide float path (add.rn.f32x2 and friends) fuses regardless.

_K_NOSPEC = ("numel", "nblocks", "nlev", "t", "seed")      # do not compile a special case when one of these is 1

if triton is not None:

    @triton.jit
    def _k_rint(y):
        """Round half to even, as torch.round, for small y >= 0. Returns int32."""
        f = tl.floor(y)
        d = y - f
        fi = f.to(tl.int32)
        return fi + ((d > 0.5) | ((d == 0.5) & ((fi & 1) == 1))).to(tl.int32)

    @triton.jit
    def _k_scale_load(ptr, row, rmask, SCALE16: tl.constexpr):
        if SCALE16:                                        # bf16 stored; passed as int16
            raw = tl.load(ptr + row, mask=rmask, other=0).to(tl.int32) & 0xFFFF
            out = (raw << 16).to(tl.float32, bitcast=True)
        else:
            out = tl.load(ptr + row, mask=rmask, other=0.0)
        return out

    @triton.jit
    def _k_scale_store(ptr, row, rmask, a, UP: tl.constexpr, SCALE16: tl.constexpr):
        """Round positive fp32 a to the stored type (round_scale), store it, return it as fp32."""
        if SCALE16:
            bits = a.to(tl.int32, bitcast=True)
            if UP:
                h = (bits + 0xFFFF) >> 16
            else:
                h = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
            tl.store(ptr + row, h.to(tl.int16), mask=rmask)
            out = (h << 16).to(tl.float32, bitcast=True)
        else:
            tl.store(ptr + row, a, mask=rmask)
            out = a
        return out

    @triton.jit
    def _k_moments(g, mc, vc, msc, vsc, valid, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, eps,
                   HAS_M: tl.constexpr):
        """_PackedMoments._update for one element: dequantize, advance, form the update.
        Returns (m, v, upd)."""
        sv = (vc.to(tl.float32) + 1.0) * 0.0625 * vsc
        v = tl.where(valid, sv * sv, 0.0)                  # padding slots hold zeros
        v = tl.math.fma(g * g, ob2, v * beta2)
        den = tl.sqrt_rn(v * ibc2) + eps
        if HAS_M:
            tm = (mc & 7).to(tl.float32) * 0.14285714285714285
            mag = tm * tm
            m = tl.where(mc >= 8, -mag, mag) * msc
            m = tl.math.fma(g, ob1, m * beta1)
            upd = tl.math.div_rn(m * ibc1 * neg_lr, den)
        else:
            m = g
            upd = tl.math.div_rn(g * neg_lr, den)
        return m, v, upd

    @triton.jit
    def _k_mcode(m, sc, r, M_SR: tl.constexpr):
        """_store_m for one element: 4-bit code of m given the block scale sc and a uniform r."""
        x = tl.math.div_rn(tl.abs(m), sc)
        sgn = (m < 0).to(tl.int32) << 3
        if M_SR:
            kf = tl.minimum(tl.maximum(tl.floor(tl.sqrt_rn(x) * 7.0), 0.0), 6.0)
            tlo = kf * 0.14285714285714285
            lo = tl.math.fma(tlo, tlo, 0.0)
            thi = (kf + 1.0) * 0.14285714285714285
            hi = tl.math.fma(thi, thi, 0.0)
            code = (sgn | kf.to(tl.int32)) + (r < tl.math.div_rn(x - lo, hi - lo)).to(tl.int32)
        else:
            code = sgn | _k_rint(tl.math.fma(tl.sqrt_rn(x), 7.0, 0.0))
        return code

    @triton.jit
    def _k_vcode(b, mx):
        """_store_v for one element: 4-bit code of sqrt(v) = b given the block scale mx."""
        return tl.minimum(tl.maximum(_k_rint(tl.math.div_rn(b, mx) * 16.0) - 1, 0), 15)

    @triton.jit
    def _k_sr16(x, r):
        """sr_to_fp16 for one element."""
        a = tl.minimum(tl.abs(x), 65504.0)
        h = a.to(tl.float16)
        hb = h.to(tl.int16, bitcast=True)
        lo = tl.where(h.to(tl.float32) > a, hb - 1, hb)
        lo_f = lo.to(tl.float16, bitcast=True).to(tl.float32)
        hi_f = (lo + 1).to(tl.float16, bitcast=True).to(tl.float32)
        up = r < tl.math.div_rn(a - lo_f, hi_f - lo_f)
        mag = (lo + up.to(tl.int16)).to(tl.float16, bitcast=True)
        return tl.where(x < 0, -mag, mag)

    @triton.jit
    def _k_uniform4(seed, t, bidx):
        """Four uniform [0, 1) fp32 per byte index from Philox-4x32-10: key = seed, counter = (index, t)."""
        z = bidx * 0
        o0, o1, o2, o3 = tl.random.philox(seed, bidx, z + t, z, z)
        return (tl.random.uint_to_uniform_float(o0), tl.random.uint_to_uniform_float(o1),
                tl.random.uint_to_uniform_float(o2), tl.random.uint_to_uniform_float(o3))

    @triton.jit(do_not_specialize=_K_NOSPEC)
    def _k_ternary(codes, g, mq, ms, vq, vs, s_ptr, rl, rm, part,
                   numel, nblocks, nlev, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, wdf, eps, seed, t,
                   HAS_M: tl.constexpr, M_SR: tl.constexpr, SCALE16: tl.constexpr, EXT_RAND: tl.constexpr,
                   R: tl.constexpr, HALF: tl.constexpr):
        """PackedTernaryState step without a rebuild. part[pid] = (sum |latent before rounding|,
        sum |j + 0.5| after rounding) over this program's weights."""
        pid = tl.program_id(0)
        row = pid * R + tl.arange(0, R)
        col = tl.arange(0, HALF)
        rmask = row < nblocks
        bidx = row[:, None] * HALF + col[None, :]          # byte index into m_q / v_q
        bmask = bidx < nblocks * HALF
        e0 = bidx * 2
        e1 = e0 + 1
        k0 = e0 < numel
        k1 = e1 < numel
        s = tl.load(s_ptr)
        g0 = tl.load(g + e0, mask=k0, other=0.0)
        g1 = tl.load(g + e1, mask=k1, other=0.0)
        vb = tl.load(vq + bidx, mask=bmask, other=0).to(tl.int32)
        vsc = _k_scale_load(vs, row, rmask, SCALE16)[:, None]
        if HAS_M:
            mb = tl.load(mq + bidx, mask=bmask, other=0).to(tl.int32)
            msc = _k_scale_load(ms, row, rmask, SCALE16)[:, None]
        else:
            mb = vb
            msc = vsc
        m0, v0, u0 = _k_moments(g0, mb & 15, vb & 15, msc, vsc, k0, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, eps, HAS_M)
        m1, v1, u1 = _k_moments(g1, mb >> 4, vb >> 4, msc, vsc, k1, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, eps, HAS_M)
        # second moment back to 4 bits
        b0 = tl.sqrt_rn(tl.maximum(v0, 0.0))
        b1 = tl.sqrt_rn(tl.maximum(v1, 0.0))
        vmax = tl.maximum(tl.maximum(tl.max(b0, axis=1), tl.max(b1, axis=1)), 1e-30)
        vnew = _k_scale_store(vs, row, rmask, vmax, False, SCALE16)[:, None]
        tl.store(vq + bidx, (_k_vcode(b0, vnew) | (_k_vcode(b1, vnew) << 4)).to(tl.uint8), mask=bmask)
        # random numbers
        if EXT_RAND:
            rl0 = tl.load(rl + e0, mask=k0, other=0.0)
            rl1 = tl.load(rl + e1, mask=k1, other=0.0)
            if HAS_M and M_SR:
                rm0 = tl.load(rm + e0, mask=bmask, other=0.0)
                rm1 = tl.load(rm + e1, mask=bmask, other=0.0)
            else:
                rm0 = rl0
                rm1 = rl1
        else:
            rl0, rm0, rl1, rm1 = _k_uniform4(seed, t, bidx)
        # latent: dequantize, decay, update, round back
        lo = -(nlev.to(tl.float32))
        hi = nlev.to(tl.float32) - 1.0
        p0 = tl.math.fma((tl.load(codes + e0, mask=k0, other=0).to(tl.float32) + 0.5) * s, wdf, 0.0) + u0
        p1 = tl.math.fma((tl.load(codes + e1, mask=k1, other=0).to(tl.float32) + 0.5) * s, wdf, 0.0) + u1
        x0 = tl.minimum(tl.maximum(tl.floor(tl.math.div_rn(p0, s) - 0.5 + rl0), lo), hi)
        x1 = tl.minimum(tl.maximum(tl.floor(tl.math.div_rn(p1, s) - 0.5 + rl1), lo), hi)
        tl.store(codes + e0, x0.to(codes.dtype.element_ty), mask=k0)
        tl.store(codes + e1, x1.to(codes.dtype.element_ty), mask=k1)
        pre = tl.sum(tl.where(k0, tl.abs(p0), 0.0)) + tl.sum(tl.where(k1, tl.abs(p1), 0.0))
        post = tl.sum(tl.where(k0, tl.abs(x0 + 0.5), 0.0)) + tl.sum(tl.where(k1, tl.abs(x1 + 0.5), 0.0))
        tl.store(part + pid * 2, pre)
        tl.store(part + pid * 2 + 1, post)
        # first moment back to 4 bits
        if HAS_M:
            mmax = tl.maximum(tl.maximum(tl.max(tl.abs(m0), axis=1), tl.max(tl.abs(m1), axis=1)), 1e-30)
            mnew = _k_scale_store(ms, row, rmask, mmax, True, SCALE16)[:, None]
            tl.store(mq + bidx, (_k_mcode(m0, mnew, rm0, M_SR) | (_k_mcode(m1, mnew, rm1, M_SR) << 4)).to(tl.uint8),
                     mask=bmask)

    @triton.jit(do_not_specialize=_K_NOSPEC)
    def _k_fp16(w, g, mq, ms, vq, vs, rw, rm,
                numel, nblocks, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, wdf, eps, seed, t,
                HAS_M: tl.constexpr, M_SR: tl.constexpr, SCALE16: tl.constexpr, EXT_RAND: tl.constexpr,
                R: tl.constexpr, HALF: tl.constexpr):
        """PackedFP16State step."""
        pid = tl.program_id(0)
        row = pid * R + tl.arange(0, R)
        col = tl.arange(0, HALF)
        rmask = row < nblocks
        bidx = row[:, None] * HALF + col[None, :]
        bmask = bidx < nblocks * HALF
        e0 = bidx * 2
        e1 = e0 + 1
        k0 = e0 < numel
        k1 = e1 < numel
        g0 = tl.load(g + e0, mask=k0, other=0.0)
        g1 = tl.load(g + e1, mask=k1, other=0.0)
        vb = tl.load(vq + bidx, mask=bmask, other=0).to(tl.int32)
        vsc = _k_scale_load(vs, row, rmask, SCALE16)[:, None]
        if HAS_M:
            mb = tl.load(mq + bidx, mask=bmask, other=0).to(tl.int32)
            msc = _k_scale_load(ms, row, rmask, SCALE16)[:, None]
        else:
            mb = vb
            msc = vsc
        m0, v0, u0 = _k_moments(g0, mb & 15, vb & 15, msc, vsc, k0, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, eps, HAS_M)
        m1, v1, u1 = _k_moments(g1, mb >> 4, vb >> 4, msc, vsc, k1, beta1, ob1, beta2, ob2, ibc1, ibc2, neg_lr, eps, HAS_M)
        b0 = tl.sqrt_rn(tl.maximum(v0, 0.0))
        b1 = tl.sqrt_rn(tl.maximum(v1, 0.0))
        vmax = tl.maximum(tl.maximum(tl.max(b0, axis=1), tl.max(b1, axis=1)), 1e-30)
        vnew = _k_scale_store(vs, row, rmask, vmax, False, SCALE16)[:, None]
        tl.store(vq + bidx, (_k_vcode(b0, vnew) | (_k_vcode(b1, vnew) << 4)).to(tl.uint8), mask=bmask)
        if EXT_RAND:
            rw0 = tl.load(rw + e0, mask=k0, other=0.0)
            rw1 = tl.load(rw + e1, mask=k1, other=0.0)
            if HAS_M and M_SR:
                rm0 = tl.load(rm + e0, mask=bmask, other=0.0)
                rm1 = tl.load(rm + e1, mask=bmask, other=0.0)
            else:
                rm0 = rw0
                rm1 = rw1
        else:
            rw0, rm0, rw1, rm1 = _k_uniform4(seed, t, bidx)
        w0 = tl.math.fma(tl.load(w + e0, mask=k0, other=0.0).to(tl.float32), wdf, 0.0) + u0
        w1 = tl.math.fma(tl.load(w + e1, mask=k1, other=0.0).to(tl.float32), wdf, 0.0) + u1
        tl.store(w + e0, _k_sr16(w0, rw0), mask=k0)
        tl.store(w + e1, _k_sr16(w1, rw1), mask=k1)
        if HAS_M:
            mmax = tl.maximum(tl.maximum(tl.max(tl.abs(m0), axis=1), tl.max(tl.abs(m1), axis=1)), 1e-30)
            mnew = _k_scale_store(ms, row, rmask, mmax, True, SCALE16)[:, None]
            tl.store(mq + bidx, (_k_mcode(m0, mnew, rm0, M_SR) | (_k_mcode(m1, mnew, rm1, M_SR) << 4)).to(tl.uint8),
                     mask=bmask)


    @triton.jit(do_not_specialize=("numel",))
    def _k_tern(codes, out, s_ptr, am_ptr, numel, eps, BS: tl.constexpr):
        """ternary_quant applied to the latent, element by element: clamp(round((j + 0.5) * s / scale), -1, 1)
        with scale = max(am, eps). round() is half-to-even, so the result is 1 above 0.5 and -1 below -0.5."""
        i = tl.program_id(0) * BS + tl.arange(0, BS)
        k = i < numel
        q = tl.math.div_rn((tl.load(codes + i, mask=k, other=0).to(tl.float32) + 0.5) * tl.load(s_ptr),
                           tl.maximum(tl.load(am_ptr), eps))
        tl.store(out + i, (q > 0.5).to(tl.int8) - (q < -0.5).to(tl.int8), mask=k)

    @triton.jit
    def _k_tern_zeros(s_ptr, am_ptr, out, n, eps, BS: tl.constexpr):
        """_k_tern's formula on the n level values (j + 0.5) * s, j = 0 .. n-1, in one program: stores
        (number of levels that give 0) - 1 in out's dtype. The levels are increasing, so they form a prefix."""
        j = tl.arange(0, BS)
        q = tl.math.div_rn((j.to(tl.float32) + 0.5) * tl.load(s_ptr), tl.maximum(tl.load(am_ptr), eps))
        z = tl.sum(((q <= 0.5) & (j < n)).to(tl.int32), axis=0)
        tl.store(out, (z - 1).to(out.dtype.element_ty))


def fused_available(device) -> bool:
    """True if the fused step can run on this device (CUDA, and Triton importable)."""
    return triton is not None and torch.device(device).type == "cuda"


_SCRATCH: dict = {}


def _scratch(device, n):
    """A shared fp32 buffer of at least n elements for the kernels' per-program partial sums (8 bytes per
    R blocks of the largest tensor stepped so far). Its content is consumed right after each launch."""
    buf = _SCRATCH.get(device)
    if buf is None or buf.numel() < n:
        buf = _SCRATCH[device] = torch.empty(max(n, 4096), dtype=torch.float32, device=device)
    return buf


# ----------------------------------------------------------------------------------------------
# 4-bit moments, shared by the ternary and the fp16 state
# ----------------------------------------------------------------------------------------------

class _PackedMoments:
    # fused-step tuning: blocks per kernel program and warps per program
    tile_rows, num_warps = 8, 4

    def _init_moments(self, shape, device, betas, eps, block, m_round, scale_dtype, generator, chunk,
                      fast=False, fast_rng="philox", fused=None):
        assert m_round in ("sr", "rtn") and block % 2 == 0
        assert scale_dtype in (torch.float32, torch.bfloat16, torch.float16)
        assert fast_rng in ("philox", "torch")
        self.shape, self.numel = tuple(shape), math.prod(shape)
        self.betas, self.eps, self.block, self.m_round = tuple(betas), eps, block, m_round
        self.scale_dtype, self.generator, self.chunk, self.t = scale_dtype, generator, chunk, 0
        # fast: see the classes' docstrings. fast_rng: where the fused kernel's random numbers come from
        # ("philox": generated inside the kernel; "torch": drawn with torch.rand in the plain path's order,
        # for testing equality). fused: None = use the kernel when it can run, False = never.
        self.fast, self.fast_rng, self.fused, self.seed = fast, fast_rng, fused, None
        self.nblocks = -(-self.numel // block)
        half = (self.nblocks, block // 2)
        # v starts at exactly 0: code 0 with scale 0. m starts at 0: level 0.
        self.v_q = torch.zeros(half, dtype=torch.uint8, device=device)
        self.v_scale = torch.zeros(self.nblocks, dtype=scale_dtype, device=device)
        self.m_q = self.m_scale = None
        if self.betas[0] > 0:
            self.m_q = torch.zeros(half, dtype=torch.uint8, device=device)
            self.m_scale = torch.zeros(self.nblocks, dtype=scale_dtype, device=device)

    @property
    def device(self):
        return self.v_q.device

    def _rand(self, shape):
        return torch.rand(shape, device=self.device, dtype=torch.float32, generator=self.generator)

    def _chunks(self, chunk):
        """Block ranges and element ranges to process: one range for the whole tensor, or `chunk` weights
        (rounded down to whole blocks) at a time."""
        cb = self.nblocks if not chunk else max(1, chunk // self.block)
        for b0 in range(0, self.nblocks, cb):
            b1 = min(b0 + cb, self.nblocks)
            yield b0, b1, b0 * self.block, min(b1 * self.block, self.numel)

    # -- dequantize blocks b0..b1: packed -> fp32 [(b1 - b0) * block] ---------------------------------

    def _load_m(self, b0, b1):
        buf = F.embedding(self.m_q[b0:b1].to(torch.int32), _luts(self.device)[0]).view(b1 - b0, self.block)
        return buf.mul_(self.m_scale[b0:b1].float().unsqueeze(1)).view(-1)

    def _load_v(self, b0, b1):
        buf = F.embedding(self.v_q[b0:b1].to(torch.int32), _luts(self.device)[1]).view(b1 - b0, self.block)
        return buf.mul_(self.v_scale[b0:b1].float().unsqueeze(1)).square_().view(-1)

    # -- quantize blocks b0..b1: fp32 -> packed. The buffer is overwritten. ---------------------------

    def _store_m(self, buf, b0, b1):
        b = buf.view(b1 - b0, self.block)
        code = (b < 0).to(torch.uint8) << 3
        b.abs_()
        a = round_scale(b.amax(1, keepdim=True).clamp_min_(1e-30), self.scale_dtype, up=True)
        b.div_(a)                                                # x = |m| / scale, in [0, 1]
        if self.scale_dtype == torch.float16:
            b.clamp_(max=1.0)                                    # only if the scale saturated at the fp16 maximum
        n = _M_LEVELS
        if self.m_round == "sr":
            k = b.sqrt().mul_(n).floor_().clamp_(0, n - 1)       # lower level; levels are (k / n)^2
            lo = (k / n).square_()
            code |= k.to(torch.uint8)
            hi = k.add_(1).div_(n).square_()
            b.sub_(lo).div_(hi.sub_(lo))                         # (x - lo) / (hi - lo)
            del lo, hi, k
            code += self._rand(b.shape) < b
        else:
            code |= b.sqrt_().mul_(n).round_().to(torch.uint8)
        self.m_q[b0:b1] = pack4(code)
        self.m_scale[b0:b1] = a.view(-1)

    def _store_v(self, buf, b0, b1):
        b = buf.view(b1 - b0, self.block)
        b.clamp_min_(0).sqrt_()
        mx = round_scale(b.amax(1, keepdim=True).clamp_min_(1e-30), self.scale_dtype, up=False)
        n = _V_LEVELS
        b.div_(mx).mul_(n).round_().sub_(1).clamp_(0, n - 1)
        self.v_q[b0:b1] = pack4(b.to(torch.uint8))
        self.v_scale[b0:b1] = mx.view(-1)

    # -- one AdamW moment update on blocks b0..b1 -----------------------------------------------------

    def _update(self, g, lr, b0, b1, consume_grad):
        """Advance m and v of blocks b0..b1 by gradient g (already shaped; its numel is the number of real
        weights in those blocks). self.t must already be advanced. Returns (mbuf, upd): the updated first
        moment, padded to whole blocks and not yet stored (None if beta1 = 0), and
        upd = -lr * mhat / (sqrt(vhat) + eps), shaped like g."""
        beta1, beta2 = self.betas
        t, n = self.t, g.numel()
        mbuf = None
        if beta1 > 0:
            mbuf = self._load_m(b0, b1)
            mbuf[:n].view(g.shape).mul_(beta1).add_(g, alpha=1 - beta1)
        vbuf = self._load_v(b0, b1)
        if n < vbuf.numel():
            vbuf[n:].zero_()                                     # padding slots hold zeros, as in the simulation
        v = vbuf[:n].view(g.shape)
        g2 = g.square_() if (consume_grad and beta1 > 0) else g.square()
        v.mul_(beta2).add_(g2, alpha=1 - beta2)
        del g2
        denom = (v / (1 - beta2 ** t)).sqrt_().add_(self.eps)
        del v
        self._store_v(vbuf, b0, b1)
        del vbuf
        upd = (mbuf[:n].view(g.shape) / (1 - beta1 ** t)).mul_(-lr) if beta1 > 0 else g * (-lr)
        return mbuf, upd.div_(denom)

    def _grad(self, grad):
        assert grad.numel() == self.numel, (tuple(grad.shape), self.shape)
        return grad.detach().float()                             # no copy if already fp32

    # -- fused step -----------------------------------------------------------------------------------

    def _use_kernel(self):
        """The fused kernel covers bf16 and fp32 block scales and power-of-two blocks, on CUDA."""
        return (self.fast and self.fused is not False and fused_available(self.device)
                and self.scale_dtype != torch.float16 and self.block & (self.block - 1) == 0
                and self.nblocks * self.block < 2 ** 31
                and self.device.index in (None, torch.cuda.current_device()))   # Triton launches on the current device

    def _kernel_seed(self):
        """Philox key of this tensor: 62 random bits drawn once (one host read), kept in state_dict. The
        counter is (byte index, step number), so every (tensor, step, weight) gets its own numbers."""
        if self.seed is None:
            self.seed = int(torch.randint(0, 2 ** 62, (1,), device=self.device, generator=self.generator)) | 2 ** 62
        return self.seed

    def _kernel_args(self, lr, weight_decay):
        """Scalars of one step, as the plain path computes them on CUDA (see the kernels' comment)."""
        beta1, beta2 = self.betas
        t = self.t
        return (beta1, 1 - beta1, beta2, 1 - beta2, 1.0 / (1 - beta1 ** t) if beta1 > 0 else 1.0,
                1.0 / (1 - beta2 ** t), -lr, (1 - lr * weight_decay) if weight_decay else 1.0, self.eps,
                self._kernel_seed() if self.fast_rng == "philox" else 2 ** 62, t)

    def _kernel_consts(self):
        has_m = self.m_q is not None
        s16 = self.scale_dtype != torch.float32
        vs = self.v_scale.view(torch.int16) if s16 else self.v_scale
        mq, ms = (self.m_q, self.m_scale.view(torch.int16) if s16 else self.m_scale) if has_m else (self.v_q, vs)
        return mq, ms, self.v_q, vs, dict(
            HAS_M=has_m, M_SR=self.m_round == "sr", SCALE16=s16, EXT_RAND=self.fast_rng == "torch",
            R=self.tile_rows, HALF=self.block // 2, num_warps=self.num_warps, enable_fp_fusion=False)

    @torch.no_grad()
    def moments(self):
        """Dequantized (m, v) as fp32 tensors of the weight's shape (m is None if beta1 = 0)."""
        n, nb = self.numel, self.nblocks
        m = self._load_m(0, nb)[:n].view(self.shape) if self.m_q is not None else None
        return m, self._load_v(0, nb)[:n].view(self.shape)

    def _moment_tensors(self):
        return [x for x in (self.m_q, self.m_scale, self.v_q, self.v_scale) if x is not None]

    def nbytes(self):
        """Bytes actually held between steps."""
        return sum(x.numel() * x.element_size() for x in self._tensors())

    def bytes_per_weight(self):
        return self.nbytes() / self.numel

    _KEYS: tuple = ()

    def state_dict(self):
        return {k: getattr(self, k) for k in self._KEYS + ("m_q", "m_scale", "v_q", "v_scale", "t", "seed")}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            setattr(self, k, v.to(self.device) if torch.is_tensor(v) else v)


# ----------------------------------------------------------------------------------------------
# Ternary latent weight
# ----------------------------------------------------------------------------------------------

class PackedTernaryState(_PackedMoments):
    """One ternary matrix: latent codes, grid step, packed 4-bit moments. Build with `from_latent`."""

    _KEYS = ("codes", "s", "g_ref", "am", "regrids", "pending_rebuild")

    def __init__(self):
        raise TypeError("use PackedTernaryState.from_latent(w)")

    @classmethod
    @torch.no_grad()
    def from_latent(cls, w, lat_bits=8, betas=(0.9, 0.95), eps=1e-8, regrid_tol=0.05, m_round="sr",
                    block=BLOCK, scale_dtype=torch.bfloat16, generator=None, chunk=None,
                    fast=False, fast_rng="philox", fused=None):
        """Place a float latent on its grid (one stochastic rounding, as the simulation does before its
        first update) and start with zero moments. `w` is not modified and not kept.
        chunk: weights processed at a time in step(); None = whole tensor (equals the simulation).
        fast:  False = the reference step (equals the simulation; one blocking host read per step).
               True  = the same rules with the rebuild decided one step later, as in the chunked step, so
               that nothing has to be read from the device before the step can go on. On CUDA with Triton
               the whole step is then one fused kernel with no weight-sized temporary (grid rebuilds, which
               are rare, still run as plain PyTorch); elsewhere it is the plain chunked step. `fast` may
               be switched between steps."""
        assert 2 <= lat_bits <= 16
        self = object.__new__(cls)
        self._init_moments(w.shape, w.device, betas, eps, block, m_round, scale_dtype, generator, chunk,
                           fast, fast_rng, fused)
        self._drift = None                           # fused step: (pinned host buffer, event) of an unread drift sum
        self._host = self._event = None
        self._cache = (None, None, None, None)       # fused step: (s, s / numel, g_ref, float(g_ref))
        self.lat_bits, self.n, self.regrid_tol, self.regrids = lat_bits, 2 ** (lat_bits - 1), regrid_tol, 0
        self.pending_rebuild = False                 # chunked step only: drift seen, rebuild on the next step
        self.codes = torch.empty(w.shape, dtype=torch.int8 if lat_bits <= 8 else torch.int16, device=w.device)
        self._rebuild(w.detach().to(torch.float32, copy=True))
        return self

    def _tensors(self):
        return [self.codes, self.s, self.g_ref, self.am] + self._moment_tensors()

    # -- forward-pass views -------------------------------------------------------------------------

    def _absidx(self, codes=None):
        """|j + 0.5| - 0.5, in [0, n-1], in the codes' integer dtype."""
        j = self.codes if codes is None else codes
        return j ^ (j >> (8 * j.element_size() - 1))

    def absmean(self):
        """mean |latent| as a 0-dim fp32 tensor. It is computed once per step, when the codes are written,
        from the same fp32 values in the same order as the simulation's p.abs().mean(), so in whole-tensor
        mode it is bit-equal to it. Reading it costs nothing and needs no pass over the codes."""
        return self.am

    @torch.no_grad()
    def scale(self):
        """Layer scale, exactly ternary_quant(latent)[1]: absmean clamped at EPS."""
        return self.am.clamp(min=EPS)

    @torch.no_grad()
    def ternary(self):
        """int8 in {-1, 0, +1}, exactly ternary_quant(latent)[0], from integer ops on the codes (peak: 3
        bytes per weight). A code is nonzero when its level index reaches the first level that the float
        formula of ternary_quant, applied to the n level values, rounds to 1.
        With fast=True on CUDA: one fused kernel that applies ternary_quant's formula to each weight."""
        if self._use_kernel():
            out = torch.empty(self.shape, dtype=torch.int8, device=self.device)
            _k_tern[(-(-self.numel // 4096),)](self.codes, out, self.s, self.am, self.numel, EPS, BS=4096,
                                               num_warps=4, enable_fp_fusion=False)
            return out
        lev = (torch.arange(self.n, device=self.device, dtype=torch.float32) + 0.5) * self.s
        zeros = ((lev / self.scale()).round().clamp(-1, 1) == 0).sum()     # levels 0 .. zeros-1 give 0
        j = self.codes
        neg = j >> (8 * j.element_size() - 1)                              # -1 where the latent is negative, else 0
        t = ((j ^ neg) > (zeros - 1).to(j.dtype)).to(torch.int8)           # 1 where |latent| is past the threshold
        neg = neg.to(torch.int8)
        return t.bitwise_xor_(neg).sub_(neg)                               # negate where neg

    @torch.no_grad()
    def ternary_threshold(self):
        """0-dim tensor in the codes' dtype: (number of levels that ternary_quant rounds to 0) - 1. A code j
        gives a nonzero ternary value exactly when |j + 0.5| - 0.5 > this, so ternary() is
        sign(j + 0.5) * (|j + 0.5| - 0.5 > threshold) (see tbt.lean.ternary_from_codes). Computed with the
        same fp32 formula as ternary(), once per (s, am): both are replaced, never written in place, when the
        codes are updated, so the cache is keyed on the two tensors themselves."""
        c = getattr(self, "_zcache", None)
        if c is not None and c[0] is self.s and c[1] is self.am:
            return c[2]
        if self._use_kernel():
            z = torch.empty((), dtype=self.codes.dtype, device=self.device)
            _k_tern_zeros[(1,)](self.s, self.am, z, self.n, EPS, BS=triton.next_power_of_2(self.n),
                                num_warps=1, enable_fp_fusion=False)
        else:
            lev = (torch.arange(self.n, device=self.device, dtype=torch.float32) + 0.5) * self.s
            z = (((lev / self.scale()).round().clamp(-1, 1) == 0).sum() - 1).to(self.codes.dtype)
        self._zcache = (self.s, self.am, z)
        return z

    @torch.no_grad()
    def latent(self):
        """The latent as fp32, (j + 0.5) * s. For tests and export; training never needs it stored."""
        return self.codes.to(torch.float32).add_(0.5).mul_(self.s)

    # -- grid ---------------------------------------------------------------------------------------

    def _snap(self, p, out):
        """Stochastically round fp32 p onto the grid and write the codes to `out`; p is overwritten with
        the float codes j."""
        n = self.n
        x = p.div_(self.s)
        x.sub_(0.5).add_(self._rand(x.shape)).floor_().clamp_(-n, n - 1)
        out.copy_(x)
        return x

    def _abs_latent(self, x):
        """Float codes j (as _snap leaves them) -> |latent| = |(j + 0.5) * s|, in place."""
        return x.add_(0.5).mul_(self.s).abs_()

    def _rebuild(self, p):
        """New step from fp32 p: s = (2 / n) * mean|clip(p)| by fixed point, then snap and record g_ref."""
        n = self.n
        a = p.abs()
        s = (2.0 / n) * a.mean().clamp_min(1e-12)
        for _ in range(4):
            s = (2.0 / n) * a.clamp(max=(n - 0.5) * s).mean().clamp_min(1e-12)
        del a
        self.s = s
        self.am = self._abs_latent(self._snap(p, self.codes)).mean()
        self.g_ref = self.am.clamp_min(1e-12)

    def _step_from_codes(self):
        """The rebuild's fixed point, s = (2 / n) * mean|clip(latent)|, solved exactly from a histogram of the
        stored codes, so no float copy of the tensor is needed (chunked step only)."""
        n, flat = self.n, self.codes.view(-1)
        counts = torch.zeros(n, dtype=torch.float64, device=self.device)
        for _, _, e0, e1 in self._chunks(self.chunk):
            counts += torch.bincount(self._absidx(flat[e0:e1]).to(torch.int64), minlength=n)
        lev = ((torch.arange(n, device=self.device, dtype=torch.float32) + 0.5) * self.s).double()   # |latent| per level
        s = (2.0 / n) * ((counts * lev).sum() / self.numel).clamp_min(1e-12)
        for _ in range(4):
            s = (2.0 / n) * ((counts * lev.clamp(max=(n - 0.5) * s)).sum() / self.numel).clamp_min(1e-12)
        return s.float()

    # -- update -------------------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, grad, lr, weight_decay=0.0, consume_grad=False):
        """One AdamW step on this tensor from its gradient, in place.
        consume_grad=True lets the step overwrite `grad` (saves one fp32 temporary)."""
        g = self._grad(grad)
        self.t += 1
        if self.fast:
            if self._use_kernel():
                return self._step_fused(g, lr, weight_decay, consume_grad)
            return self._step_chunked(g, lr, weight_decay, consume_grad)
        if self.chunk and self.chunk < self.numel:
            return self._step_chunked(g, lr, weight_decay, consume_grad)
        mbuf, upd = self._update(g.reshape(self.shape), lr, 0, self.nblocks, consume_grad)
        p = self.codes.to(torch.float32).add_(0.5).mul_(self.s)
        if weight_decay:
            p.mul_(1 - lr * weight_decay)
        p.add_(upd)
        del upd
        live = p.abs().mean()
        if bool((live / self.g_ref - 1).abs() > self.regrid_tol):   # one host sync per tensor
            self._rebuild(p)
            self.regrids += 1
        else:
            self.am = self._abs_latent(self._snap(p, self.codes)).mean()
        del p
        if mbuf is not None:
            self._store_m(mbuf, 0, self.nblocks)

    def _step_chunked(self, g, lr, weight_decay, consume_grad):
        self._read_drift()
        g, codes = g.reshape(-1), self.codes.view(-1)
        s_old, rebuild = self.s, self.pending_rebuild
        if rebuild:
            self.s = self._step_from_codes()         # this step rounds straight onto the new grid
        # sums of |latent| before and after rounding; fp32 within a chunk, float64 across chunks
        pre = torch.zeros((), dtype=torch.float64, device=self.device)
        post = torch.zeros((), dtype=torch.float64, device=self.device)
        mbuf = None
        for b0, b1, e0, e1 in self._chunks(self.chunk):
            del mbuf                                             # free the previous chunk's buffer first
            mbuf, upd = self._update(g[e0:e1], lr, b0, b1, consume_grad)
            p = codes[e0:e1].to(torch.float32).add_(0.5).mul_(s_old)
            if weight_decay:
                p.mul_(1 - lr * weight_decay)
            p.add_(upd)
            del upd
            pre += p.abs().sum()
            post += self._abs_latent(self._snap(p, codes[e0:e1])).sum()
            del p
            if mbuf is not None:
                self._store_m(mbuf, b0, b1)
        self.am = (post / self.numel).float()
        if rebuild:
            self.g_ref = self.am.clamp_min(1e-12)
            self.regrids += 1
            self.pending_rebuild = False
        else:
            live = (pre / self.numel).float()
            self.pending_rebuild = bool((live / self.g_ref - 1).abs() > self.regrid_tol)   # one host sync per tensor


    def _read_drift(self):
        """Turn the drift sum of the last fused step, if not read yet, into pending_rebuild. The sum was
        copied to pinned host memory without blocking; by the next step it has long arrived, and if it has
        not, this waits for it, so the outcome never depends on timing."""
        if self._drift is None:
            return
        host, ev = self._drift
        if not ev.query():
            ev.synchronize()
        if self._cache[2] is not self.g_ref:
            self._cache = self._cache[:2] + (self.g_ref, float(self.g_ref))
        live = float(host[0]) / self.numel
        self.pending_rebuild = abs(live / self._cache[3] - 1) > self.regrid_tol
        self._drift = None

    def _step_fused(self, g, lr, weight_decay, consume_grad):
        self._read_drift()
        if self.pending_rebuild:                     # rare: this step moves to a new grid, in plain PyTorch
            return self._step_chunked(g, lr, weight_decay, consume_grad)
        if not g.is_contiguous():
            g = g.contiguous()
        mq, ms, vq, vs, consts = self._kernel_consts()
        rl = rm = vq
        if self.fast_rng == "torch":                 # the plain path's draws, in its order
            rl = self._rand((self.numel,))
            if self.m_q is not None and self.m_round == "sr":
                rm = self._rand((self.nblocks, self.block))
        nprog = -(-self.nblocks // self.tile_rows)
        part = _scratch(self.device, 2 * nprog)
        _k_ternary[(nprog,)](self.codes, g, mq, ms, vq, vs, self.s, rl, rm, part,
                             self.numel, self.nblocks, self.n, *self._kernel_args(lr, weight_decay), **consts)
        sums = part[:2 * nprog].view(nprog, 2).sum(0)
        if self._cache[0] is not self.s:
            self._cache = (self.s, self.s / self.numel) + self._cache[2:]
        self.am = sums[1] * self._cache[1]           # mean |latent| = s * sum |j + 0.5| / numel
        if self._host is None:
            self._host = torch.empty(1, dtype=torch.float32, pin_memory=True)
            self._event = (torch.cuda.Event(), torch.cuda.current_stream(self.device))
        self._host.copy_(sums[:1], non_blocking=True)
        self._event[0].record(self._event[1])        # (looking the stream up costs more than the record)
        self._drift = (self._host, self._event[0])

    def state_dict(self):
        self._read_drift()
        return super().state_dict()

    def load_state_dict(self, sd):
        self._drift = None
        super().load_state_dict(sd)


# ----------------------------------------------------------------------------------------------
# fp16 weight (embedding / head)
# ----------------------------------------------------------------------------------------------

class PackedFP16State(_PackedMoments):
    """A full-precision matrix kept in fp16 with stochastic rounding after each update, and the same
    packed 4-bit moments. 2 + 0.5 + 0.5 + 2 * 2 / 128 = 3.03 bytes per weight. Nothing here is global to
    the tensor, so it is processed `chunk` weights at a time by default (an embedding is the largest
    tensor in the model; whole-tensor temporaries would cost more than packing its state saves)."""

    _KEYS = ("w",)

    def __init__(self):
        raise TypeError("use PackedFP16State.from_tensor(w)")

    @classmethod
    @torch.no_grad()
    def from_tensor(cls, w, betas=(0.9, 0.95), eps=1e-8, m_round="sr", block=BLOCK,
                    scale_dtype=torch.bfloat16, generator=None, w_generator=None, chunk=1 << 20,
                    fast=False, fast_rng="philox", fused=None):
        """generator draws for the moments, w_generator for the weight rounding (default: the same one).
        fast: on CUDA with Triton, do the step as one fused kernel with no weight-sized temporary. The
        rules are unchanged (this tensor has no global quantity, so nothing is deferred); only the source
        of the random numbers differs. Elsewhere fast changes nothing."""
        self = object.__new__(cls)
        self._init_moments(w.shape, w.device, betas, eps, block, m_round, scale_dtype, generator, chunk,
                           fast, fast_rng, fused)
        self.w_generator = w_generator if w_generator is not None else generator
        self.w = torch.empty(w.shape, dtype=torch.float16, device=w.device)
        src, dst = w.detach().reshape(-1), self.w.view(-1)
        for _, _, e0, e1 in self._chunks(chunk):
            dst[e0:e1] = sr_to_fp16(src[e0:e1].float(), self.w_generator)
        return self

    def _tensors(self):
        return [self.w] + self._moment_tensors()

    def weight(self):
        return self.w

    @torch.no_grad()
    def step(self, grad, lr, weight_decay=0.0, consume_grad=False):
        g, wf = self._grad(grad).reshape(-1), self.w.view(-1)
        self.t += 1
        if self._use_kernel():
            return self._step_fused(g, lr, weight_decay)
        mbuf = None
        for b0, b1, e0, e1 in self._chunks(self.chunk):
            del mbuf                                             # free the previous chunk's buffer first
            mbuf, upd = self._update(g[e0:e1], lr, b0, b1, consume_grad)
            w = wf[e0:e1].float()
            if weight_decay:
                w.mul_(1 - lr * weight_decay)
            w.add_(upd)
            del upd
            wf[e0:e1] = sr_to_fp16(w, self.w_generator)          # random draw 1: the chunk's weights
            del w
            if mbuf is not None:
                self._store_m(mbuf, b0, b1)                      # random draw 2: [blocks, 128]


    def _step_fused(self, g, lr, weight_decay):
        if not g.is_contiguous():
            g = g.contiguous()
        mq, ms, vq, vs, consts = self._kernel_consts()
        rw = rm = vq
        if self.fast_rng == "torch":                 # the plain path's draws (chunk=None), in its order
            rw = torch.rand((self.numel,), device=self.device, generator=self.w_generator)
            if self.m_q is not None and self.m_round == "sr":
                rm = self._rand((self.nblocks, self.block))
        nprog = -(-self.nblocks // self.tile_rows)
        _k_fp16[(nprog,)](self.w, g, mq, ms, vq, vs, rw, rm, self.numel, self.nblocks,
                          *self._kernel_args(lr, weight_decay), **consts)


# ----------------------------------------------------------------------------------------------
# Optimizer wrapper
# ----------------------------------------------------------------------------------------------

class PackedAdamW:
    """A list of packed states stepped from a list of gradients. Not a torch.optim.Optimizer: there are
    no fp32 parameters to register. Set `.lr` (and `.weight_decay`) from the schedule, as with a group."""

    def __init__(self, states, lr=1e-3, weight_decay=0.0):
        self.states = list(states)
        self.lr = lr
        wd = weight_decay
        self.weight_decay = list(wd) if isinstance(wd, (list, tuple)) else [wd] * len(self.states)
        assert len(self.weight_decay) == len(self.states)

    @classmethod
    def from_latents(cls, tensors, lr=1e-3, weight_decay=0.0, **kw):
        """Ternary states from float latent tensors (kw goes to PackedTernaryState.from_latent)."""
        return cls([PackedTernaryState.from_latent(w, **kw) for w in tensors], lr=lr, weight_decay=weight_decay)

    def set_fast(self, fast=True):
        """Switch every state to (or from) the fast step; allowed between steps."""
        for st in self.states:
            st.fast = fast

    def step(self, grads, consume_grad=False):
        for st, g, wd in zip(self.states, grads, self.weight_decay, strict=True):
            if g is not None:
                st.step(g, self.lr, wd, consume_grad=consume_grad)

    @property
    def regrids(self):
        return sum(getattr(st, "regrids", 0) for st in self.states)

    def numel(self):
        return sum(st.numel for st in self.states)

    def nbytes(self):
        return sum(st.nbytes() for st in self.states)

    def bytes_per_weight(self):
        return self.nbytes() / max(self.numel(), 1)

    def state_dict(self):
        return {"lr": self.lr, "weight_decay": self.weight_decay, "states": [st.state_dict() for st in self.states]}

    def load_state_dict(self, sd):
        self.lr, self.weight_decay = sd["lr"], list(sd["weight_decay"])
        for st, d in zip(self.states, sd["states"], strict=True):
            st.load_state_dict(d)
