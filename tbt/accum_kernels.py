"""Fused GPU kernels for the gradient sums of tbt/accum.py (CUDA + Triton).

The PyTorch path of GradAccumulator builds each low-bit add out of about fifteen tensor operations, each of which
reads and writes an fp32 copy of the chunk: an 8-bit add moved some 60 bytes per weight. These kernels do the whole
add in registers, one block of 128 weights at a time, so the memory traffic is what the format itself needs:

  kernel        reads                                   writes                    bytes per weight (8-bit)
  add           the gradient (fp32 or bf16) + the code  the code (+ block scale)  4 or 2, + 1 + 1
  dW epilogue   the layer's activation codes and dy     the code (+ block scale)  1 + 1
  (matmul)      (per tile, as any weight-gradient GEMM)

The epilogue kernel computes the weight gradient dW = dy^T @ (q * s) of a ternary layer tile by tile (q: the
layer's kept activation codes, s: their per-token scales, exactly the operands lean.py's backward rebuilds) and adds
each [BM x 128] tile into the sum before it ever leaves the registers: the [out, in] gradient is never written to
memory at all. One tile column is one 128-weight scale block of a row, so the requantization needs nothing from
other programs. It needs `in` to be a multiple of 128 and dy in bf16 (the autocast case); otherwise the caller
forms dW and uses the add kernel.

Stochastic rounding draws from Philox-4x32-10 with key = the accumulator's seed and counter = (element index, add
number), as the packed optimizer's fused step does: the bits depend only on the seed and the sequence of adds, so a
replayed sequence (the trainer's two-pass clip) rounds identically with nothing to save or restore. The 8-bit add
uses all four words of one Philox call for 4 consecutive weights of a block (counter = (block * 32 + i, add
number)): about 30% less time per 8-bit add than one call per weight, with the same distribution and still a function
of the seed and the adds only. TBT_ACCUM_PHILOX4=0 restores one call per weight (another random stream). The arithmetic
is that of the PyTorch path (squared levels, scales rounded up to bf16, rounding to one of the two nearest levels
with the probability that keeps the add unbiased); only the random numbers differ, so the two paths agree in
distribution, not in bits. One more difference: the epilogue keeps the weight gradient in fp32 from the matmul's
accumulator, where the formed path (lean.py, a bf16 matmul under autocast) rounds it to bf16 first; the epilogue's
sum is therefore slightly more precise, and switching the kernels on or off changes results by that rounding too.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:                                  # pragma: no cover
    triton = tl = None

BLOCK = 128


def available(device) -> bool:
    return triton is not None and torch.device(device).type == "cuda"


if triton is not None:

    @triton.jit
    def _uniform(seed, idx, t):
        """One uniform [0, 1) per index: Philox(key = seed, counter = (idx, t, 0, 0)), first word."""
        c = idx.to(tl.uint32)                       # 32-bit counters: 32-bit Philox words
        z = c * 0
        o0, o1, o2, o3 = tl.random.philox(seed, c, z + t, z, z)
        return tl.random.uint_to_uniform_float(o0)

    @triton.jit
    def _uniform_blk(seed, blk, t, R: tl.constexpr):
        """[R, 128] uniforms for whole 128-weight blocks blk, one Philox call per 4 weights: weight 4i + j takes word
        j of Philox(key = seed, counter = (block * 32 + i, t, 0, 0)) (another stream than _uniform's; the same
        distribution, so the sum's rounding is unbiased as before)."""
        c = (blk[:, None].to(tl.uint32) * 32 + tl.arange(0, 32)[None, :].to(tl.uint32))
        z = c * 0
        o0, o1, o2, o3 = tl.random.philox(seed, c, z + t, z, z)
        w = tl.reshape(tl.join(tl.join(o0, o1), tl.join(o2, o3)), (R, 128))
        return tl.random.uint_to_uniform_float(w)

    @triton.jit
    def _uniform2(seed, idx, t):
        c = idx.to(tl.uint32)                       # 32-bit counters: 32-bit Philox words
        z = c * 0
        o0, o1, o2, o3 = tl.random.philox(seed, c, z + t, z, z)
        return tl.random.uint_to_uniform_float(o0), tl.random.uint_to_uniform_float(o1)

    @triton.jit
    def _rand16(seed, idx, t):
        c = idx.to(tl.uint32)                       # 32-bit counters: 32-bit Philox words
        z = c * 0
        o0, o1, o2, o3 = tl.random.philox(seed, c, z + t, z, z)
        return (o0 >> 16).to(tl.int32)                  # 16 random bits

    @triton.jit
    def _bf16_load(ptr, mask):
        raw = tl.load(ptr, mask=mask, other=0).to(tl.int32) & 0xFFFF
        return (raw << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _sr_bf16_bits(x, r16):
        """fp32 -> bf16 bit pattern (int16) with stochastic rounding: add 16 random low bits, keep the top 16.
        Non-finite values are truncated (inf stays inf)."""
        i = x.to(tl.int32, bitcast=True)
        fin = tl.abs(x) < float("inf")
        return (tl.where(fin, i + r16, i) >> 16).to(tl.int16)

    @triton.jit
    def _block_amax(x):
        """Largest |x| along axis 1, NaN if the row holds a NaN (tl.max alone skips NaN: a NaN gradient would then be
        stored as 0 and slip past the trainer's non-finite check; this way the block's scale, its values and the
        sum's norm are NaN, as on the PyTorch path)."""
        m = tl.max(tl.abs(x), axis=1)
        bad = tl.max((x != x).to(tl.int32), axis=1) > 0
        return tl.where(bad, m * 0.0 + float("nan"), m)

    @triton.jit
    def _scale_up(ptr, blk, mask, amax):
        """Store max(amax, 1e-30) rounded up to bf16 at ptr[blk] (int16 view); return it as fp32. NaN stays NaN."""
        a = tl.where(amax != amax, amax, tl.maximum(amax, 1e-30))
        h = (a.to(tl.int32, bitcast=True) + 0xFFFF) >> 16
        tl.store(ptr + blk, h.to(tl.int16), mask=mask)
        return (h << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _deq8(c, sc):
        m = tl.abs(c).to(tl.float32) * (1.0 / 127.0)
        return tl.where(c < 0, -m * m, m * m) * sc

    @triton.jit
    def _deq4(c, sc):
        m = (c & 7).to(tl.float32) * (1.0 / 7.0)
        return tl.where(c >= 8, -m * m, m * m) * sc

    @triton.jit
    def _level(x, sc, r, L: tl.constexpr):
        """|x| / sc -> level k in 0..L by unbiased stochastic rounding between squared levels. Returns int32 k."""
        y = tl.math.div_rn(tl.abs(x), sc)
        k = tl.minimum(tl.maximum(tl.floor(tl.sqrt_rn(y) * L), 0.0), L - 1.0)
        lo = k * (1.0 / L)
        lo = lo * lo
        hi = (k + 1.0) * (1.0 / L)
        hi = hi * hi
        p = tl.math.div_rn(y - lo, hi - lo)
        return k.to(tl.int32) + (r < p).to(tl.int32)

    # -- the sum update, given x = old + alpha * g, for one tile of whole blocks ---------------------------------

    @triton.jit
    def _store8(q, sc, blk, bmask, x, eidx, seed, t, P4: tl.constexpr = False, R: tl.constexpr = 1):
        """x: [R, 128] fp32 (blocks blk); eidx: [R, 128] element indices (for the random numbers). P4: one Philox
        call per 4 weights (_uniform_blk)."""
        a = _scale_up(sc, blk, bmask, _block_amax(x))[:, None]
        r = _uniform_blk(seed, blk, t, R) if P4 else _uniform(seed, eidx, t)
        k = _level(x, a, r, 127)
        code = tl.where(x < 0, -k, k).to(tl.int8)
        tl.store(q + eidx, code, mask=bmask[:, None])

    @triton.jit
    def _store4(q, sc, blk, bmask, x0, x1, bidx, seed, t):
        """x0, x1: [R, 64] fp32, the even and odd weights of blocks blk; bidx: [R, 64] byte indices."""
        a0 = _block_amax(x0)
        a1 = _block_amax(x1)
        amax = tl.where(a0 != a0, a0, tl.where(a1 != a1, a1, tl.maximum(a0, a1)))   # NaN from either half survives
        a = _scale_up(sc, blk, bmask, amax)[:, None]
        r0, r1 = _uniform2(seed, bidx, t)
        c0 = _level(x0, a, r0, 7) | ((x0 < 0).to(tl.int32) << 3)
        c1 = _level(x1, a, r1, 7) | ((x1 < 0).to(tl.int32) << 3)
        tl.store(q + bidx, (c0 | (c1 << 4)).to(tl.uint8), mask=bmask[:, None])

    @triton.jit(do_not_specialize=("numel", "nblocks", "cols", "seed", "t"))
    def _k_add(g, gs0, gs1, cols, buf, q, sc, alpha_ptr, alpha, numel, nblocks, seed, t,
               BITS: tl.constexpr, ALPHA_PTR: tl.constexpr, R: tl.constexpr, CONTIG: tl.constexpr = False,
               P4: tl.constexpr = False):
        """sum += alpha * g for R blocks of 128 weights. g is read as a 2-d tensor [*, cols] with strides
        (gs0, gs1), in row-major element order (a 1-d or contiguous g: cols = numel, gs1 = 1). CONTIG: g is
        contiguous, read at g + e (no 64-bit divide per element; the same elements)."""
        pid = tl.program_id(0)
        blk = pid * R + tl.arange(0, R)
        bmask = blk < nblocks
        if ALPHA_PTR:
            al = tl.load(alpha_ptr).to(tl.float32)
        else:
            al = alpha
        if BITS == 4:
            j = tl.arange(0, 64)
            bidx = blk[:, None].to(tl.int64) * 64 + j[None, :]
            e0 = bidx * 2
            e1 = e0 + 1
            m0 = e0 < numel
            m1 = e1 < numel
            g0 = tl.load(g + (e0 // cols) * gs0 + (e0 % cols) * gs1, mask=m0, other=0.0).to(tl.float32)
            g1 = tl.load(g + (e1 // cols) * gs0 + (e1 % cols) * gs1, mask=m1, other=0.0).to(tl.float32)
            s = _bf16_load(sc + blk, bmask)[:, None]
            byt = tl.load(q + bidx, mask=bmask[:, None], other=0).to(tl.int32)
            x0 = _deq4(byt & 15, s) + al * g0
            x1 = _deq4(byt >> 4, s) + al * g1
            _store4(q, sc, blk, bmask, x0, x1, bidx, seed, t)
        else:
            j = tl.arange(0, 128)
            e = blk[:, None].to(tl.int64) * 128 + j[None, :]
            m = e < numel
            if CONTIG:
                gv = tl.load(g + e, mask=m, other=0.0).to(tl.float32)
            else:
                gv = tl.load(g + (e // cols) * gs0 + (e % cols) * gs1, mask=m, other=0.0).to(tl.float32)
            if BITS == 16:
                x = _bf16_load(buf + e, m) + al * gv
                tl.store(buf + e, _sr_bf16_bits(x, _rand16(seed, e, t)), mask=m)
            else:
                s = _bf16_load(sc + blk, bmask)[:, None]
                c = tl.load(q + e, mask=bmask[:, None], other=0).to(tl.int32)
                x = _deq8(c, s) + al * gv
                _store8(q, sc, blk, bmask, x, e, seed, t, P4=P4, R=R)

    @triton.jit(do_not_specialize=("numel", "nblocks"))
    def _k_value(out, buf, q, sc, part, numel, nblocks, WRITE: tl.constexpr, BITS: tl.constexpr, R: tl.constexpr):
        """The stored sum of R blocks: written to out (fp32, if WRITE) and its square sum to part[pid]."""
        pid = tl.program_id(0)
        blk = pid * R + tl.arange(0, R)
        bmask = blk < nblocks
        if BITS == 4:
            j = tl.arange(0, 64)
            bidx = blk[:, None].to(tl.int64) * 64 + j[None, :]
            e0 = bidx * 2
            e1 = e0 + 1
            s = _bf16_load(sc + blk, bmask)[:, None]
            byt = tl.load(q + bidx, mask=bmask[:, None], other=0).to(tl.int32)
            v0 = tl.where(e0 < numel, _deq4(byt & 15, s), 0.0)
            v1 = tl.where(e1 < numel, _deq4(byt >> 4, s), 0.0)
            if WRITE:
                tl.store(out + e0, v0, mask=e0 < numel)
                tl.store(out + e1, v1, mask=e1 < numel)
            sq = tl.sum(tl.sum(v0 * v0 + v1 * v1, axis=1), axis=0)
        else:
            j = tl.arange(0, 128)
            e = blk[:, None].to(tl.int64) * 128 + j[None, :]
            m = e < numel
            if BITS == 16:
                v = _bf16_load(buf + e, m)
            else:
                s = _bf16_load(sc + blk, bmask)[:, None]
                v = tl.where(m, _deq8(tl.load(q + e, mask=bmask[:, None], other=0).to(tl.int32), s), 0.0)
            if WRITE:
                tl.store(out + e, v, mask=m)
            sq = tl.sum(tl.sum(v * v, axis=1), axis=0)
        tl.store(part + pid, sq)

    @triton.jit(do_not_specialize=("N", "O", "seed", "t"))
    def _k_dw_acc(dy, sdy0, sdy1, cd, scd0, scd1, sp, ss0, buf, q, sc, alpha_ptr, alpha, N, O, I, seed, t,
                  BITS: tl.constexpr, PACKED: tl.constexpr, ALPHA_PTR: tl.constexpr,
                  BM: tl.constexpr, BK: tl.constexpr, P4: tl.constexpr = False):
        """sum[o, i] += alpha * sum_n dy[n, o] * (q[n, i] * s[n]) for one [BM, 128] tile of the [O, I] sum.
        q: int8 codes [N, I], or (PACKED) two 4-bit codes per byte [N, I / 2], low nibble first, stored + 8."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = pid_m * BM + tl.arange(0, BM)
        omask = om < O
        i0 = pid_n * 128
        acc = tl.zeros((BM, 128), dtype=tl.float32)
        for k0 in range(0, N, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < N
            a = tl.load(dy + kk[:, None].to(tl.int64) * sdy0 + om[None, :].to(tl.int64) * sdy1,
                        mask=km[:, None] & omask[None, :], other=0.0)                       # [BK, BM]
            sv = tl.load(sp + kk.to(tl.int64) * ss0, mask=km, other=0.0).to(tl.float32)
            if PACKED:
                jb = i0 // 2 + tl.arange(0, 64)
                byt = tl.load(cd + kk[:, None].to(tl.int64) * scd0 + jb[None, :].to(tl.int64) * scd1, mask=km[:, None],
                              other=0x88).to(tl.int32)
                qv = tl.reshape(tl.join((byt & 15) - 8, (byt >> 4) - 8), (BK, 128))
            else:
                jc = i0 + tl.arange(0, 128)
                qv = tl.load(cd + kk[:, None].to(tl.int64) * scd0 + jc[None, :].to(tl.int64) * scd1, mask=km[:, None],
                             other=0).to(tl.int32)
            b = (qv.to(tl.float32) * sv[:, None]).to(a.dtype)                                # [BK, 128]
            acc = tl.dot(tl.trans(a), b, acc)
        if ALPHA_PTR:
            al = tl.load(alpha_ptr).to(tl.float32)
        else:
            al = alpha
        acc = acc * al
        nbr = I // 128                                      # blocks per row
        blk = om * nbr + pid_n                              # [BM]: the block of this tile's row
        if BITS == 32:
            e = om[:, None].to(tl.int64) * I + (i0 + tl.arange(0, 128))[None, :]
            old = tl.load(buf + e, mask=omask[:, None], other=0.0)
            tl.store(buf + e, old + acc, mask=omask[:, None])
        elif BITS == 16:
            e = om[:, None].to(tl.int64) * I + (i0 + tl.arange(0, 128))[None, :]
            x = _bf16_load(buf + e, omask[:, None]) + acc
            tl.store(buf + e, _sr_bf16_bits(x, _rand16(seed, e, t)), mask=omask[:, None])
        elif BITS == 8:
            e = blk[:, None].to(tl.int64) * 128 + tl.arange(0, 128)[None, :]
            s = _bf16_load(sc + blk, omask)[:, None]
            c = tl.load(q + e, mask=omask[:, None], other=0).to(tl.int32)
            _store8(q, sc, blk, omask, _deq8(c, s) + acc, e, seed, t, P4=P4, R=BM)   # the add kernel's stream
        else:
            x0, x1 = tl.split(tl.reshape(acc, (BM, 64, 2)))
            bidx = blk[:, None].to(tl.int64) * 64 + tl.arange(0, 64)[None, :]
            s = _bf16_load(sc + blk, omask)[:, None]
            byt = tl.load(q + bidx, mask=omask[:, None], other=0).to(tl.int32)
            _store4(q, sc, blk, omask, _deq4(byt & 15, s) + x0, _deq4(byt >> 4, s) + x1, bidx, seed, t)


R_ADD = 8                       # blocks of 128 per program


def _on(device):
    """Triton launches on the current CUDA device: make that the sum's own for the launch (a sum on cuda:1 while
    cuda:0 is current, say: the trainer's norm and read of the sums run on the main thread)."""
    return torch.cuda.device(device)


def _alpha_args(alpha, device):
    if torch.is_tensor(alpha):
        return alpha.reshape(()).to(device=device, dtype=torch.float32), 1.0, True
    return torch.empty((), device=device), float(alpha), False


def _scale_i16(sc):
    return None if sc is None else sc.view(torch.int16)


def _buf_i16(buf):
    return buf.view(torch.int16) if (buf is not None and buf.dtype == torch.bfloat16) else buf


_CONTIG_ADD = os.environ.get("TBT_ACCUM_CONTIG", "1") != "0"     # contiguous g: read without index math
_PHILOX4 = os.environ.get("TBT_ACCUM_PHILOX4", "1") != "0"      # 8-bit adds: one Philox call per 4 weights


def add(acc, g, alpha, seed, t):
    """acc (a GradAccumulator with 16-, 8- or 4-bit storage on CUDA) += alpha * g. g: 1-d or 2-d, any strides."""
    g = g.detach()
    if g.dim() == 1:
        g2, cols, s0, s1 = g, g.numel(), 0, g.stride(0)
    elif g.dim() == 2:
        g2, cols, s0, s1 = g, g.shape[1], g.stride(0), g.stride(1)
    else:
        g2 = g.contiguous().view(-1)
        cols, s0, s1 = g2.numel(), 0, 1
    ap, af, has = _alpha_args(alpha, g.device)
    dummy = torch.empty(1, device=g.device, dtype=torch.int8)
    buf = _buf_i16(acc.buf) if acc.buf is not None else dummy
    q = acc.q if acc.q is not None else dummy
    sc = _scale_i16(acc.scale) if acc.scale is not None else torch.empty(1, device=g.device, dtype=torch.int16)
    grid = (triton.cdiv(acc.nblocks, R_ADD),)
    contig = acc.bits != 4 and g2.is_contiguous() and _CONTIG_ADD
    with _on(acc.device):
        _k_add[grid](g2, s0, s1, cols, buf, q, sc, ap, af, acc.numel, acc.nblocks, seed, t,
                     BITS=acc.bits, ALPHA_PTR=has, R=R_ADD, CONTIG=contig, P4=_PHILOX4, num_warps=4)


def value(acc, write=True):
    """(fp32 tensor of the sum or None, sum of squares as a 0-dim tensor)."""
    dev = acc.device
    grid = (triton.cdiv(acc.nblocks, R_ADD),)
    part = torch.empty(grid[0], device=dev, dtype=torch.float32)
    out = torch.empty(acc.numel, device=dev, dtype=torch.float32) if write else part
    dummy = torch.empty(1, device=dev, dtype=torch.int8)
    buf = _buf_i16(acc.buf) if acc.buf is not None else dummy
    q = acc.q if acc.q is not None else dummy
    sc = _scale_i16(acc.scale) if acc.scale is not None else torch.empty(1, device=dev, dtype=torch.int16)
    with _on(dev):
        _k_value[grid](out, buf, q, sc, part, acc.numel, acc.nblocks, WRITE=write, BITS=acc.bits, R=R_ADD, num_warps=4)
    return (out if write else None), part.sum()


BM, BK = 64, 64


def dw_add(acc, dy2, codes2, s1, packed, alpha, seed, t):
    """acc ([O, I] sum, any of 32/16/8/4 bits, on CUDA) += alpha * dy2^T @ (codes * s): the epilogue kernel."""
    O, I = acc.shape
    N = dy2.shape[0]
    ap, af, has = _alpha_args(alpha, dy2.device)
    dummy = torch.empty(1, device=dy2.device, dtype=torch.int8)
    buf = _buf_i16(acc.buf) if acc.buf is not None else dummy
    q = acc.q if acc.q is not None else dummy
    sc = _scale_i16(acc.scale) if acc.scale is not None else torch.empty(1, device=dy2.device, dtype=torch.int16)
    grid = (triton.cdiv(O, BM), I // 128)
    with _on(acc.device):
        _k_dw_acc[grid](dy2, dy2.stride(0), dy2.stride(1), codes2, codes2.stride(0), codes2.stride(1), s1, s1.stride(0),
                        buf, q, sc, ap, af, N, O, I, seed, t,
                        BITS=acc.bits, PACKED=packed, ALPHA_PTR=has, BM=BM, BK=BK, P4=_PHILOX4, num_warps=4,
                        num_stages=3)
