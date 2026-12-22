"""Experimental integer matmuls for the backward pass (CUDA + Triton): dX and dW of a ternary layer from int8
gradient codes. Off by default (tbt/lean.py configure(grad_mm=...), train_real.py --grad_mm); the bf16 backward is
the reference.

For a layer y = (q s) W^T * wscale with activation codes q [T, I] (the forward's, exact integers), per-token scale
s [T], ternary W [O, I] and the output gradient dY [T, O]:

  dX = dY W * wscale        the reduction runs over O. dY is quantized to int8 with one scale per token and block
                            of `block` columns of O; each block's integer partial sum dYq W (exact, int32) is scaled
                            by its scale and added in fp32.
  dW = dY^T (q s)           the reduction runs over tokens, along which both dY's and the activations' scales vary.
                            The activation scale is folded into the gradient, Z = dY * s (fp32), Z is quantized with
                            one scale per output row o and block of `block` tokens, and each block's integer partial
                            sum Zq^T q is scaled by its scale and added in fp32. q enters as the forward's codes: no
                            second rounding of the activations.

A single output scale is never applied across a reduction whose scales vary. Rounding is to nearest, ties to even
(stochastic rounding was measured: lower norm bias, larger error; the nearest rounding's bias is already below
1e-4 on real gradients). Measured on the gradients of a trained 490M model (benchmarks/grad_mm_proto.py), blocks of
64: dX within about 2x and dW within 3-5x of the bf16 path's own error against fp64 (bf16: 2-4e-3).

quant_grad    one pass over dY in 64 x 64 tiles: dYq [T, O] with scales [T, O / block], and Zq^T [O, T] with scales
              [O, T / block] (written transposed, so both matmuls read their reduction dimension contiguously).
block_mm      C = sum over blocks k of (A[:, k] B[:, k]^T) * sa[:, k], then * post: A int8 [M, K], sa fp32
              [M, K / block], B int8 [N, K]: both read along K, the layout int8 tensor cores take (read along N,
              Triton's int8 dot runs at a fraction of the rate). dX takes the decoded weight transposed (a few MB
              per layer), dW the activation codes transposed and unpacked (codes_t).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except Exception:                                  # pragma: no cover
    triton = tl = libdevice = None

BLOCK = 64


def available(device) -> bool:
    return triton is not None and torch.device(device).type == "cuda"


def supported(t, o, i, block=BLOCK):
    """The shapes the kernels take: token count and widths multiples of the block (and of 2 for packed codes)."""
    return t % block == 0 and o % block == 0 and i % 2 == 0


if triton is not None:

    @triton.jit
    def _k_quant_grad(dy, sx, dyq, sdy, zqt, sz, T, O, NBO, NBT,
                      NEED_DX: tl.constexpr, NEED_DW: tl.constexpr, B: tl.constexpr):
        tb = tl.program_id(0)
        ob = tl.program_id(1)
        rt = tb * B + tl.arange(0, B)
        ro = ob * B + tl.arange(0, B)
        g = tl.load(dy + rt[:, None].to(tl.int64) * O + ro[None, :]).to(tl.float32)        # [B tokens, B cols]
        if NEED_DX:                              # a scale per token and block of columns
            am = tl.max(tl.abs(g), axis=1)
            sc = tl.math.div_rn(am, 127.0)
            q = tl.where(sc[:, None] > 0, libdevice.rint(tl.math.div_rn(g, tl.where(sc > 0, sc, 1.0)[:, None])), 0.0)
            tl.store(dyq + rt[:, None].to(tl.int64) * O + ro[None, :], q.to(tl.int8))
            tl.store(sdy + rt.to(tl.int64) * NBO + ob, sc)
        if NEED_DW:                              # Z = dY * s: a scale per column (output row o) and block of tokens
            z = g * tl.load(sx + rt)[:, None]
            am = tl.max(tl.abs(z), axis=0)
            sc = tl.math.div_rn(am, 127.0)
            q = tl.where(sc[None, :] > 0, libdevice.rint(tl.math.div_rn(z, tl.where(sc > 0, sc, 1.0)[None, :])), 0.0)
            tl.store(zqt + ro[:, None].to(tl.int64) * T + rt[None, :], tl.trans(q).to(tl.int8))  # [O, T], coalesced
            tl.store(sz + ro.to(tl.int64) * NBT + tb, sc)

    def _cfgs():
        out = []
        for bm, bn, w, st in [(128, 128, 8, 3), (128, 128, 4, 4), (128, 256, 8, 3), (256, 128, 8, 3), (64, 256, 4, 4),
                              (128, 64, 4, 4), (128, 128, 8, 4), (128, 128, 8, 2), (64, 128, 4, 2), (64, 64, 4, 2)]:
            out.append(triton.Config({"BM": bm, "BN": bn, "GM": 8}, num_warps=w, num_stages=st))
        return out

    def _fits(configs, named_args, **kw):
        sb = kw.get("SB", named_args.get("SB", BLOCK))
        keep = [c for c in configs if (c.kwargs["BM"] + c.kwargs["BN"]) * sb * c.num_stages <= 96 * 1024]
        return keep or [min(configs, key=lambda c: (c.kwargs["BM"] + c.kwargs["BN"]) * c.num_stages)]

    @triton.autotune(configs=_cfgs(), key=["M", "N", "K", "SB"], prune_configs_by={"early_config_prune": _fits})
    @triton.jit
    def _k_block_mm(a, sa, b, c, post_ptr, M, N, K, NB, SB: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    GM: tl.constexpr):
        pid = tl.program_id(0)
        npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
        width = GM * npn
        grp = pid // width
        first = grp * GM
        gsz = min(npm - first, GM)
        pid_m = first + (pid % width) % gsz
        pid_n = (pid % width) // gsz
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rmc = tl.where(rm < M, rm, 0)
        rnc = tl.where(rn < N, rn, 0)
        rk = tl.arange(0, SB)
        ap = a + rmc[:, None].to(tl.int64) * K + rk[None, :]
        bp = b + rnc[:, None].to(tl.int64) * K + rk[None, :]
        sp = sa + rmc.to(tl.int64) * NB
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, NB):
            part = tl.dot(tl.load(ap), tl.trans(tl.load(bp)), out_dtype=tl.int32)   # exact within one scale block
            acc += part.to(tl.float32) * tl.load(sp + kb)[:, None]
            ap += SB
            bp += SB
        out = acc * tl.load(post_ptr)
        tl.store(c + rm[:, None].to(tl.int64) * N + rn[None, :], out.to(c.dtype.element_ty),
                 mask=(rm < M)[:, None] & (rn < N)[None, :])

    @triton.jit
    def _k_codes_t(codes, out, T, I, PACKED: tl.constexpr, BT: tl.constexpr, BI: tl.constexpr):
        """codes [T, I] (int8, or packed [T, I / 2]) -> out [I, T] int8."""
        rt = tl.program_id(0) * BT + tl.arange(0, BT)
        ri = tl.program_id(1) * BI + tl.arange(0, BI)
        mt = rt < T
        if PACKED:
            rh = tl.program_id(1) * (BI // 2) + tl.arange(0, BI // 2)
            byt = tl.load(codes + rt[:, None].to(tl.int64) * ((I + 1) // 2) + rh[None, :],
                          mask=mt[:, None] & (rh[None, :] < (I + 1) // 2), other=0x88).to(tl.int32)
            lo = ((byt & 15) - 8).to(tl.int8)
            hi = ((byt >> 4) - 8).to(tl.int8)
            v = tl.reshape(tl.join(lo, hi), (BT, BI))
        else:
            v = tl.load(codes + rt[:, None].to(tl.int64) * I + ri[None, :], mask=mt[:, None] & (ri[None, :] < I),
                        other=0)
        tl.store(out + ri[:, None].to(tl.int64) * T + rt[None, :], tl.trans(v), mask=(ri[:, None] < I) & mt[None, :])


def quant_grad(dy, sx, need_dx, need_dw, block=BLOCK):
    """dy [T, O] (bf16 or fp32), sx [T] fp32 (the activation scale; used for dW) -> (dyq, sdy) and (zqt, sz) (None
    where not needed)."""
    t, o = dy.shape
    dy = dy.contiguous()
    dev = dy.device
    dyq = sdy = zqt = sz = None
    if need_dx:
        dyq = torch.empty(t, o, dtype=torch.int8, device=dev)
        sdy = torch.empty(t, o // block, dtype=torch.float32, device=dev)
    if need_dw:
        zqt = torch.empty(o, t, dtype=torch.int8, device=dev)
        sz = torch.empty(o, t // block, dtype=torch.float32, device=dev)
    _k_quant_grad[(t // block, o // block)](
        dy, sx.reshape(-1).float().contiguous() if need_dw else dy, dyq if need_dx else dy, sdy if need_dx else dy,
        zqt if need_dw else dy, sz if need_dw else dy, t, o, o // block, t // block,
        NEED_DX=bool(need_dx), NEED_DW=bool(need_dw), B=block, num_warps=4, enable_fp_fusion=False)
    return (dyq, sdy), (zqt, sz)


def block_mm(a, sa, b_nk, post, out_dtype, block=BLOCK):
    """sum over blocks k of (a[:, k] @ b_nk[:, k]^T) * sa[:, k], times post (a 0-dim fp32 tensor): a int8 [M, K],
    sa fp32 [M, K / block], b_nk int8 [N, K]; both read along K (the layout int8 tensor cores take)."""
    m, k = a.shape
    n = b_nk.shape[0]
    c = torch.empty(m, n, dtype=out_dtype, device=a.device)
    grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)   # noqa: E731
    _k_block_mm[grid](a.contiguous(), sa, b_nk.contiguous(), c, post, m, n, k, k // block, SB=block,
                      enable_fp_fusion=False)
    return c


def codes_t(codes, pack, nin):
    """The activation codes [T, I] (int8, or packed two per byte) -> int8 [I, T]."""
    c2 = codes.reshape(-1, codes.shape[-1])
    t = c2.shape[0]
    out = torch.empty(nin, t, dtype=torch.int8, device=codes.device)
    _k_codes_t[(triton.cdiv(t, 64), triton.cdiv(nin, 64))](c2, out, t, nin, PACKED=bool(pack), BT=64, BI=64)
    return out


def layer_grads(dy, codes, s, pack, nin, tern_t, wscale, need_x, need_w, dw_dtype, block=BLOCK):
    """dX [T, I] (in dy's dtype) and dW [O, I] (dw_dtype) of a ternary layer from int8 gradient codes; either may be
    None. dy [T, O]; codes [T, I] int8 or packed [T, I / 2]; s [T] the activation scale; tern_t: the decoded int8
    ternary weight transposed, W^T [I, O] (contiguous); wscale a 0-dim fp32 tensor."""
    dy2 = dy.reshape(-1, dy.shape[-1])
    (dyq, sdy), (zqt, sz) = quant_grad(dy2, s, need_x, need_w, block)
    dx = dw = None
    if need_x:
        dx = block_mm(dyq, sdy, tern_t, wscale.reshape(()).float(), dy.dtype, block=block)
    if need_w:
        one = torch.ones((), dtype=torch.float32, device=dy.device)
        dw = block_mm(zqt, sz, codes_t(codes, pack, nin), one, dw_dtype, block=block)
    return dx, dw
