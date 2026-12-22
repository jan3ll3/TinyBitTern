"""Hand-written Triton kernels for element-wise passes that torch.compile splits into several kernels (CUDA).

norm_quant: a layer's input preparation for the integer forward (tbt/lean.py _fast_layer_prep_in) in one pass per
token: form the layer input (as given, the attention heads merged, or the FFN's relu(gate)^2 * up), the inverse rms
r = rsqrt(mean(x^2) + eps), n = x * r * gain (rounded to bf16 when x is bf16), the per-token scale
s = max(amax|n|, eps) / qmax and the codes q = clamp(round(n / s)). One read of the input, one write of each output.
torch.compile's code for the same function reads the input three times (a reduction for r, one for the amax and a
pass for the codes).

The arithmetic is that of _prep_given_r: the same operations in fp32, divisions correctly rounded (div_rn, as
PyTorch's), rounding half to even (rint, as torch.round), rsqrt from libdevice (as Inductor's). The one difference
can be the order in which the mean adds the row's squares; Inductor's own order differs from eager PyTorch's too,
which is what lean's check of the compiled function bounds (_check_layer_prep).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except Exception:                                  # pragma: no cover
    triton = tl = libdevice = None

MODES = {None: 0, "merge_heads": 1, "relu2_gate": 2, "relu2_gate:fp32": 2}


def available(device) -> bool:
    return triton is not None and torch.device(device).type == "cuda"


if triton is not None:

    @triton.jit
    def _k_norm_quant(a, b, gain, q8, pk, s_out, r_out, qmax_ptr,
                      K, T, H, HD, sa0, sa1, sa2, sa3, sb0, eps, qeps,
                      MODE: tl.constexpr, LOW: tl.constexpr, PACK: tl.constexpr, BK: tl.constexpr,
                      LO: tl.constexpr, HI: tl.constexpr):
        row = tl.program_id(0)
        c = tl.arange(0, BK)
        m = c < K
        if MODE == 0:                            # a [rows, K], row stride sa0
            x = tl.load(a + row.to(tl.int64) * sa0 + c, mask=m, other=0.0).to(tl.float32)
        elif MODE == 1:                          # a [B, H, T, HD]: row = b * T + t, column = h * HD + d
            bb = row // T
            t = row % T
            h = c // HD
            d = c % HD
            off = bb.to(tl.int64) * sa0 + h.to(tl.int64) * sa1 + t.to(tl.int64) * sa2 + d.to(tl.int64) * sa3
            x = tl.load(a + off, mask=m, other=0.0).to(tl.float32)
        else:                                    # relu(gate)^2 * up, gate and up [rows, K] (row strides sa0, sb0)
            g = tl.load(a + row.to(tl.int64) * sa0 + c, mask=m, other=0.0).to(tl.float32)
            u = tl.load(b + row.to(tl.int64) * sb0 + c, mask=m, other=0.0).to(tl.float32)
            g = tl.maximum(g, 0.0)
            x = (g * g) * u
        ss = tl.sum(x * x, axis=0)
        r = libdevice.rsqrt(tl.math.div_rn(ss, K.to(tl.float32)) + eps)
        gn = tl.load(gain + c, mask=m, other=0.0).to(tl.float32)
        n = (x * r) * gn
        if LOW:                                  # round to bf16, ties to even (as _round_bf16)
            n = n.to(tl.bfloat16).to(tl.float32)
        am = tl.max(tl.where(m, tl.abs(n), 0.0), axis=0)
        s = tl.math.div_rn(tl.maximum(am, qeps), tl.load(qmax_ptr))
        q = libdevice.rint(tl.math.div_rn(n, s))
        q = tl.minimum(tl.maximum(q, LO), HI)
        tl.store(q8 + row.to(tl.int64) * K + c, q.to(tl.int8), mask=m)
        tl.store(s_out + row, s)
        tl.store(r_out + row, r)
        if PACK:                                 # two codes per byte: (q0 + 8) + 16 (q1 + 8), as _pack_float
            q2 = tl.reshape(q, (BK // 2, 2))
            lo, hi = tl.split(q2)
            byte = (lo + 8.0) + 16.0 * (hi + 8.0)
            cp = tl.arange(0, BK // 2)
            tl.store(pk + row.to(tl.int64) * ((K + 1) // 2) + cp, byte.to(tl.uint8), mask=cp < (K + 1) // 2)


def norm_quant(a, b, gain, qmax, eps, act_bits, pack, pre):
    """_fast_layer_prep_in (tbt/lean.py) for the integer forward: returns q8 int8 [rows, K] (in a's leading shape),
    the kept codes (packed uint8 [.., ceil(K / 2)] if pack, else q8), s fp32 [.., 1], r fp32 [.., 1].
    a, b: as _fast_layer_prep_in takes them (b None or up; for relu2_gate with b None, a is the unsplit gate_up)."""
    mode = MODES[pre]
    if mode == 1:
        bsz, h, t, hd = a.shape
        lead, K, rows = (bsz, t), h * hd, bsz * t
        sa = a.stride()
        sb0, low = 0, a.dtype != torch.float32
    elif mode == 2:
        g, u = (a.chunk(2, dim=-1) if b is None else (a, b))
        K = g.shape[-1]
        g2, u2 = g.reshape(-1, K), u.reshape(-1, K)
        lead, rows = g.shape[:-1], g2.shape[0]
        a, b = g2, u2
        sa, sb0 = (g2.stride(0), 1, 0, 0), u2.stride(0)
        low = False                              # the product is fp32 (relu2_gate:fp32) on this path
        if pre == "relu2_gate" and g.dtype != torch.float32:
            raise ValueError("norm_quant covers relu2_gate in fp32 (the autocast path) only")
    else:
        K = a.shape[-1]
        a2 = a.reshape(-1, K)
        lead, rows = a.shape[:-1], a2.shape[0]
        a = a2
        sa, sb0, low = (a2.stride(0), 1, 0, 0), 0, a.dtype != torch.float32
    if mode != 1 and (a.stride(-1) != 1 or (b is not None and b.stride(-1) != 1)):
        raise ValueError("norm_quant needs unit stride along the row")
    dev = a.device
    q8 = torch.empty(rows, K, dtype=torch.int8, device=dev)
    pk = torch.empty(rows, (K + 1) // 2, dtype=torch.uint8, device=dev) if pack else q8
    s = torch.empty(rows, 1, dtype=torch.float32, device=dev)
    r = torch.empty(rows, 1, dtype=torch.float32, device=dev)
    BK = triton.next_power_of_2(K)
    T, H, HD = (t, h, hd) if mode == 1 else (1, 1, 1)
    from .quant import EPS as QUANT_EPS
    lo, hi = -(2 ** (act_bits - 1)), 2 ** (act_bits - 1) - 1
    _k_norm_quant[(rows,)](a, b if b is not None else a, gain, q8, pk, s, r, qmax, K, T, H, HD,
                           sa[0], sa[1], sa[2], sa[3], sb0, float(eps), float(QUANT_EPS),
                           MODE=mode, LOW=low, PACK=bool(pack), BK=BK, LO=float(lo), HI=float(hi),
                           num_warps=8 if BK >= 4096 else 4,
                           enable_fp_fusion=False)    # no contraction into FMAs: PyTorch's roundings, one by one
    shape = tuple(lead)
    return (q8.view(*shape, K), (pk.view(*shape, -1) if pack else q8.view(*shape, K)),
            s.view(*shape, 1), r.view(*shape, 1))


# ----------------------------------------------------------------------------------------------
# The FFN down layer's backward after its dX matmul
# ----------------------------------------------------------------------------------------------
# relu2_norm_backward: for the down layer, whose input is x = relu(gate)^2 * up (fp32) normed with the inverse rms r
# and the gain, given gm = dy @ W (the dX matmul's bf16 output): the norm backward (tbt/lean.py _norm_backward) and
# the gate/up backward (_input_backward), per token in one pass, writing d gate and d up side by side into one
# [rows, 2F] gradient of the unsplit gate_up output (no concatenation afterwards). The gain's gradient is summed per
# block of rows, then over the blocks. Arithmetic as _norm_backward and _input_backward, operation by operation in
# fp32, no FMA contraction; the row sum dr and the gain's column sums add in another order.

if triton is not None:

    @triton.jit
    def _k_relu2_norm_bwd(gm, gu, r_ptr, gain, dgu, dgain_part, rows, F, s_gm, s_gu, s_dgu,
                          NEED_GAIN: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        c = tl.arange(0, BK)
        m = c < F
        gn = tl.load(gain + c, mask=m, other=0.0).to(tl.float32)
        acc = tl.zeros((BK,), dtype=tl.float32)
        for i in range(ROWS):
            row = pid * ROWS + i
            if row < rows:
                ro = row.to(tl.int64)
                g = tl.load(gu + ro * s_gu + c, mask=m, other=0.0)
                u = tl.load(gu + ro * s_gu + F + c, mask=m, other=0.0).to(tl.float32)
                rg = tl.maximum(g, 0.0)                          # relu in the input dtype (exact)
                rgf = rg.to(tl.float32)
                sq = rgf * rgf
                x = sq * u
                dn = tl.load(gm + ro * s_gm + c, mask=m, other=0.0).to(tl.float32)
                r = tl.load(r_ptr + row)
                if NEED_GAIN:
                    acc += (x * r) * dn
                uu = dn * gn
                dr = tl.sum(tl.where(m, uu * x, 0.0), axis=0)
                cc = tl.math.div_rn((-0.5 * dr) * (r * r * r), F.to(tl.float32)) * 2.0
                dx = uu * r + x * cc
                two_rg = (rg * 2).to(tl.float32)                 # 2 * relu(gate), exact in the input dtype
                da = (dx * u) * two_rg
                db = sq * dx
                tl.store(dgu + ro * s_dgu + c, da.to(dgu.dtype.element_ty), mask=m)
                tl.store(dgu + ro * s_dgu + F + c, db.to(dgu.dtype.element_ty), mask=m)
        if NEED_GAIN:
            tl.store(dgain_part + pid.to(tl.int64) * F + c, acc, mask=m)


def relu2_norm_backward(gm, gu, r, gain, need_gain, rows_per_block=16):
    """gm [.., F] (bf16, dy @ W), gu [.., 2F] the unsplit gate_up output, r [.., 1] fp32, gain [F] ->
    (d gu [.., 2F] in gu's dtype, d gain [F] fp32 or None)."""
    F = gm.shape[-1]
    gm2, gu2 = gm.reshape(-1, F), gu.reshape(-1, 2 * F)
    if gm2.stride(-1) != 1 or gu2.stride(-1) != 1:
        raise ValueError("relu2_norm_backward needs unit stride along the row")
    rows = gm2.shape[0]
    dgu = torch.empty(rows, 2 * F, dtype=gu.dtype, device=gu.device)
    nblk = triton.cdiv(rows, rows_per_block)
    part = torch.empty(nblk, F, dtype=torch.float32, device=gu.device) if need_gain else dgu
    BK = triton.next_power_of_2(F)
    _k_relu2_norm_bwd[(nblk,)](gm2, gu2, r.reshape(-1).contiguous(), gain, dgu, part, rows, F,
                               gm2.stride(0), gu2.stride(0), dgu.stride(0),
                               NEED_GAIN=bool(need_gain), ROWS=rows_per_block, BK=BK,
                               num_warps=8 if BK >= 4096 else 4, enable_fp_fusion=False)
    return dgu.view(*gu.shape), (part.sum(0) if need_gain else None)


# -- rotary step: split into heads + RoPE, and its backward ---------------------------------------------------------
# One pass each, in place of the compiled _core_split_rope / _core_unrope_merge (tbt/lean.py). Bit-identical to them
# (checked against the compiled functions at the core's and the byte stages' shapes): the rotation rounds as
# Inductor's code does, x1*c - x2*s as fma(x1, c, -(x2*s)) and x1*s + x2*c as fma(x1, s, x2*c) forward; the
# backward's plain expressions compile to the same contraction as Inductor's.

ROPE_KERNELS = __import__("os").environ.get("TBT_ROPE_KERNELS", "1") != "0"

if triton is not None:

    @triton.jit
    def _k_split_rope(y, cos, sin, q, k, v, T, H, KV, W, D: tl.constexpr, BT: tl.constexpr):
        b = tl.program_id(0)
        tb = tl.program_id(1)
        h = tl.program_id(2)                     # 0..H+2KV-1: q heads, k heads, v heads
        rt = tb * BT + tl.arange(0, BT)
        mt = rt < T
        ri = tl.arange(0, D // 2)
        base = y + (b * T + rt[:, None]).to(tl.int64) * W + h * D
        x1 = tl.load(base + 2 * ri[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(base + 2 * ri[None, :] + 1, mask=mt[:, None], other=0.0).to(tl.float32)
        if h < H + KV:
            c = tl.load(cos + rt[:, None] * (D // 2) + ri[None, :], mask=mt[:, None], other=0.0)
            s = tl.load(sin + rt[:, None] * (D // 2) + ri[None, :], mask=mt[:, None], other=0.0)
            o1 = libdevice.fma(x1, c, -libdevice.mul_rn(x2, s))
            o2 = libdevice.fma(x1, s, libdevice.mul_rn(x2, c))
            if h < H:
                ob = q + ((b * H + h) * T + rt[:, None]).to(tl.int64) * D
            else:
                ob = k + ((b * KV + h - H) * T + rt[:, None]).to(tl.int64) * D
        else:
            o1 = x1
            o2 = x2
            ob = v + ((b * KV + h - H - KV) * T + rt[:, None]).to(tl.int64) * D
        tl.store(ob + 2 * ri[None, :], o1.to(q.dtype.element_ty), mask=mt[:, None])
        tl.store(ob + 2 * ri[None, :] + 1, o2.to(q.dtype.element_ty), mask=mt[:, None])

    @triton.jit
    def _k_unrope_merge(gq, gk, gv, cos, sin, out, T, H, KV, W, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2,
                        D: tl.constexpr, BT: tl.constexpr):
        b = tl.program_id(0)
        tb = tl.program_id(1)
        h = tl.program_id(2)
        rt = tb * BT + tl.arange(0, BT)
        mt = rt < T
        ri = tl.arange(0, D // 2)
        if h < H:
            ib = gq + b.to(tl.int64) * sq0 + h * sq1 + rt[:, None].to(tl.int64) * sq2
        elif h < H + KV:
            ib = gk + b.to(tl.int64) * sk0 + (h - H) * sk1 + rt[:, None].to(tl.int64) * sk2
        else:
            ib = gv + b.to(tl.int64) * sv0 + (h - H - KV) * sv1 + rt[:, None].to(tl.int64) * sv2
        x1 = tl.load(ib + 2 * ri[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(ib + 2 * ri[None, :] + 1, mask=mt[:, None], other=0.0).to(tl.float32)
        if h < H + KV:
            c = tl.load(cos + rt[:, None] * (D // 2) + ri[None, :], mask=mt[:, None], other=0.0)
            s = -tl.load(sin + rt[:, None] * (D // 2) + ri[None, :], mask=mt[:, None], other=0.0)
            o1 = x1 * c - x2 * s
            o2 = x1 * s + x2 * c
        else:
            o1 = x1
            o2 = x2
        ob = out + (b * T + rt[:, None]).to(tl.int64) * W + h * D
        tl.store(ob + 2 * ri[None, :], o1.to(out.dtype.element_ty), mask=mt[:, None])
        tl.store(ob + 2 * ri[None, :] + 1, o2.to(out.dtype.element_ty), mask=mt[:, None])


def rope_ok(y, cos, n_heads, n_kv):
    """The rotary kernels take this call: CUDA, y [B, T, (H + 2 KV) D] contiguous, one KV head per query head (the
    byte stages; 4.6x faster there), cos/sin fp32 [T, D / 2] contiguous, D / 2 a power of two."""
    if not (ROPE_KERNELS and triton is not None and y.is_cuda and y.dim() == 3 and y.is_contiguous()):
        return False
    w = y.shape[-1]
    if w % (n_heads + 2 * n_kv):
        return False
    d = w // (n_heads + 2 * n_kv)
    if n_kv != n_heads:      # grouped KV (the core): no faster there, and 1 GiB more peak in a 2.96B step (measured)
        return False
    return (d >= 4 and (d // 2) & (d // 2 - 1) == 0 and cos.dtype == torch.float32 and cos.is_contiguous()
            and tuple(cos.shape) == (y.shape[1], d // 2))


def split_rope(y, cos, sin, n_heads, n_kv):
    """_core_split_rope in one kernel: q [B, H, T, D], k and v [B, KV, T, D] (rope_ok must hold)."""
    bsz, t, w = y.shape
    d = w // (n_heads + 2 * n_kv)
    q = torch.empty(bsz, n_heads, t, d, device=y.device, dtype=y.dtype)
    k = torch.empty(bsz, n_kv, t, d, device=y.device, dtype=y.dtype)
    v = torch.empty(bsz, n_kv, t, d, device=y.device, dtype=y.dtype)
    _k_split_rope[(bsz, triton.cdiv(t, 64), n_heads + 2 * n_kv)](y, cos, sin.contiguous(), q, k, v, t, n_heads, n_kv,
                                                                  w, D=d, BT=64)
    return q, k, v


def unrope_merge(gq, gk, gv, cos, sin):
    """_core_unrope_merge in one kernel: the gradient of the qkv output [B, T, (H + 2 KV) D]."""
    gq, gk, gv = (g if g.stride(-1) == 1 else g.contiguous() for g in (gq, gk, gv))
    bsz, h, t, d = gq.shape
    kv = gk.shape[1]
    w = (h + 2 * kv) * d
    out = torch.empty(bsz, t, w, device=gq.device, dtype=gq.dtype)
    _k_unrope_merge[(bsz, triton.cdiv(t, 64), h + 2 * kv)](
        gq, gk, gv, cos, sin.contiguous(), out, t, h, kv, w, gq.stride(0), gq.stride(1), gq.stride(2),
        gk.stride(0), gk.stride(1), gk.stride(2), gv.stride(0), gv.stride(1), gv.stride(2), D=d, BT=64)
    return out


# ---- int8 copies of kept float tensors (lean TBT_KEEP_INT8) ------------------------------------------------------
if triton is not None:
    @triton.jit
    def _k_row_q8(x_ptr, q_ptr, s_ptr, n_rows, L, R: tl.constexpr, BL: tl.constexpr):
        """Rows of L values -> int8 (round to nearest) and one fp32 scale amax / 127 per row."""
        rows = tl.program_id(0) * R + tl.arange(0, R)
        cols = tl.arange(0, BL)
        m = (rows[:, None] < n_rows) & (cols[None, :] < L)
        off = rows[:, None].to(tl.int64) * L + cols[None, :]
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
        q = libdevice.rint(libdevice.div_rn(x, tl.broadcast_to(sc[:, None], x.shape)))
        tl.store(q_ptr + off, q.to(tl.int8), mask=m)
        tl.store(s_ptr + rows, sc, mask=rows < n_rows)

    @triton.jit
    def _k_row_dq8(q_ptr, s_ptr, o_ptr, n_rows, L, R: tl.constexpr, BL: tl.constexpr):
        rows = tl.program_id(0) * R + tl.arange(0, R)
        cols = tl.arange(0, BL)
        m = (rows[:, None] < n_rows) & (cols[None, :] < L)
        off = rows[:, None].to(tl.int64) * L + cols[None, :]
        sc = tl.load(s_ptr + rows, mask=rows < n_rows, other=0.0)
        q = tl.load(q_ptr + off, mask=m, other=0).to(tl.float32)
        tl.store(o_ptr + off, (q * sc[:, None]).to(o_ptr.dtype.element_ty), mask=m)


def _row_grid(n_rows, L):
    bl = triton.next_power_of_2(L)
    r = max(1, min(64, 4096 // bl))
    return bl, r, (triton.cdiv(n_rows, r),)


def row_q8(t):
    """t (CUDA, contiguous float) -> (int8 codes like t, fp32 scales [rows]) with one scale per last-dim row."""
    L = t.shape[-1]
    n = t.numel() // L
    q = torch.empty(t.shape, dtype=torch.int8, device=t.device)
    s = torch.empty(n, dtype=torch.float32, device=t.device)
    bl, r, grid = _row_grid(n, L)
    _k_row_q8[grid](t, q, s, n, L, R=r, BL=bl, num_warps=4 if bl * r <= 4096 else 8)
    return q, s


def row_dq8(q, s, dtype):
    L = q.shape[-1]
    n = q.numel() // L
    o = torch.empty(q.shape, dtype=dtype, device=q.device)
    bl, r, grid = _row_grid(n, L)
    _k_row_dq8[grid](q, s, o, n, L, R=r, BL=bl, num_warps=4 if bl * r <= 4096 else 8)
    return o
