"""Integer ternary matmul for the training forward (CUDA + Triton).

y[n, o] = (sum_k q[n, k] * t[o, k]) * s[n] * wscale (+ bias[o]), rounded to the output dtype, where
  q  the layer's activation codes, int8 [N, K] (4- or 8-bit values),
  t  the ternary weight in {-1, 0, 1}, decoded in registers from the int8 latent codes j and the threshold zm1
     with the integer test of lean.ternary_from_codes (|j + 0.5| - 0.5 > zm1, sign of j + 0.5), or read from an
     int8 ternary tensor,
  s  the per-token quantizer scale (fp32 [N]), wscale the layer scale (fp32 scalar).

The sum is an int8 x int8 -> int32 tensor-core product: exact (|sum| <= 128 * K), and on this generation of GPU
about 3x the bf16 rate. Nothing but the codes is read: no bf16 copy of the weight (2 bytes per weight written and
read every forward) and no bf16 copy of q * s. The scales are applied once to the exact integer sum, the arithmetic
of the exported inference layer (quant.PackedBitLinear), so the result is closer to the exact product than the bf16
matmul of q * s and t * wscale it replaces (whose operands are each rounded to bf16).

Decoding the latent codes inside the matmul loop costs as much as the matmul: every weight tile is decoded once
for every tile of tokens, and the decoded tile is rearranged for the tensor cores on the way. So by default
(DECODE_FIRST, TBT_TERN_DECODE=first) the codes are decoded once, by a separate kernel, into a temporary int8
ternary matrix of the layer (1 byte per weight, freed after the call), and the matmul reads that: 1.9-2.1x faster
at 490M shapes, the same bits. TBT_TERN_DECODE=inline decodes in the loop (no temporary).
"""
from __future__ import annotations

import os

import torch

DECODE_FIRST = os.environ.get("TBT_TERN_DECODE", "first") != "inline"

try:
    import triton
    import triton.language as tl
except Exception:                                  # pragma: no cover
    triton = tl = None


def decode_ternary(j, zm1):
    """int8 latent codes [O, K] and the threshold zm1 (int8 0-dim) -> int8 ternary [O, K], lean.ternary_from_codes'
    test: +1 where j > zm1, -1 where j < -1 - zm1, else 0."""
    jc = j if j.is_contiguous() else j.contiguous()
    t = torch.empty_like(jc)
    n = jc.numel()
    _k_decode[(triton.cdiv(n, 4096),)](jc, zm1.reshape(()), t, n, BS=4096)
    return t


def decode_ternary_t(j, zm1):
    """decode_ternary(j, zm1).t().contiguous() in one pass: the int8 ternary weight transposed, [I, O] (the same bytes)."""
    jc = j if j.is_contiguous() else j.contiguous()
    o, i = jc.shape
    t = torch.empty(i, o, dtype=torch.int8, device=jc.device)
    _k_decode_t[(triton.cdiv(o, 64), triton.cdiv(i, 128))](jc, zm1.reshape(()), t, o, i, BO=64, BI=128)
    return t


def available(device) -> bool:
    return triton is not None and torch.device(device).type == "cuda"


if triton is not None:

    @triton.jit
    def _k_decode(j, zm1_ptr, t, n, BS: tl.constexpr):
        i = tl.program_id(0) * BS + tl.arange(0, BS)
        m = i < n
        x = tl.load(j + i, mask=m, other=0)
        z = tl.load(zm1_ptr).to(tl.int8)
        tl.store(t + i, (x > z).to(tl.int8) - (x < -1 - z).to(tl.int8), mask=m)

    @triton.jit
    def _k_decode_t(j, zm1_ptr, t, O, I, BO: tl.constexpr, BI: tl.constexpr):
        ro = tl.program_id(0) * BO + tl.arange(0, BO)
        ri = tl.program_id(1) * BI + tl.arange(0, BI)
        x = tl.load(j + ro[:, None].to(tl.int64) * I + ri[None, :], mask=(ro[:, None] < O) & (ri[None, :] < I),
                    other=0)
        z = tl.load(zm1_ptr).to(tl.int8)
        d = (x > z).to(tl.int8) - (x < -1 - z).to(tl.int8)
        tl.store(t + ri[:, None].to(tl.int64) * O + ro[None, :], tl.trans(d), mask=(ri[:, None] < I) & (ro[None, :] < O))

    @triton.jit
    def _tern(j, zm1, FROM_CODES: tl.constexpr):
        if FROM_CODES:
            neg = j < 0
            mag = tl.where(neg, -1 - j, j)
            nz = mag > zm1
            return tl.where(nz, tl.where(neg, -1, 1), 0).to(tl.int8)
        return j

    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128}, num_warps=8, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 128}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 64, "BK": 128}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 256, "BK": 64}, num_warps=8, num_stages=3),
        ],
        key=["N_B", "O", "K"],
    )
    @triton.jit
    def _k_tern_mm(q, j, zm1_ptr, s, ws_ptr, bias, y, N, O, K, N_B,
                   sq0, sj0, sy0,
                   FROM_CODES: tl.constexpr, HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr, PACKED2: tl.constexpr = False):
        """PACKED2: j is the export's 2-bit format (quant.pack_ternary: four codes per byte, value + 1, low bits
        first), decoded in registers: 2 bits of weight traffic per weight."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        mm = rm < N
        mn = rn < O
        zm1 = tl.load(zm1_ptr).to(tl.int8) if FROM_CODES else 0
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            mk = rk < K
            a = tl.load(q + rm[:, None].to(tl.int64) * sq0 + rk[None, :], mask=mm[:, None] & mk[None, :], other=0)
            if PACKED2:
                byt = tl.load(j + rn[:, None].to(tl.int64) * sj0 + (rk // 4)[None, :], mask=mn[:, None] & mk[None, :],
                              other=0x55).to(tl.int32)
                b = (((byt >> ((rk % 4) * 2)[None, :]) & 3) - 1).to(tl.int8)
            else:
                b = tl.load(j + rn[:, None].to(tl.int64) * sj0 + rk[None, :], mask=mn[:, None] & mk[None, :], other=0)
                b = _tern(b, zm1, FROM_CODES)
            acc = tl.dot(a, tl.trans(b), acc)
        sc = tl.load(s + rm, mask=mm, other=0.0) * tl.load(ws_ptr)
        out = acc.to(tl.float32) * sc[:, None]
        if HAS_BIAS:
            out = out + tl.load(bias + rn, mask=mn, other=0.0).to(tl.float32)[None, :]
        tl.store(y + rm[:, None].to(tl.int64) * sy0 + rn[None, :], out.to(y.dtype.element_ty),
                 mask=mm[:, None] & mn[None, :])


def tern_matmul(q, j, s, wscale, zm1=None, bias=None, out_dtype=torch.bfloat16, packed2=False):
    """y = (q @ t^T) * s * wscale (+ bias) for int8 codes q [..., K], int8 latent codes j [O, K] with threshold zm1
    (or, zm1 None, an int8 ternary tensor j; or, packed2, the export's uint8 [O, ceil(K / 4)] 2-bit codes), per-token
    scales s [..., 1] or [...], scalar wscale. Returns [..., O] in out_dtype."""
    lead = q.shape[:-1]
    K = q.shape[-1]
    q2 = q.reshape(-1, K)
    if q2.stride(-1) != 1:
        q2 = q2.contiguous()
    if j.stride(-1) != 1:
        j = j.contiguous()
    N, O = q2.shape[0], j.shape[0]
    s1 = s.reshape(-1).float()
    ws = wscale.reshape(()).float() if torch.is_tensor(wscale) else torch.tensor(float(wscale), device=q.device)
    zp = zm1.reshape(()) if zm1 is not None else ws
    if zm1 is not None and DECODE_FIRST and not packed2:
        j, zm1 = decode_ternary(j, zp), None             # int8 ternary for this call only
        zp = ws
    y = torch.empty((N, O), device=q.device, dtype=out_dtype)
    grid = lambda meta: (triton.cdiv(N, meta["BM"]), triton.cdiv(O, meta["BN"]))
    _k_tern_mm[grid](q2, j, zp, s1, ws, bias if bias is not None else s1, y, N, O, K, triton.next_power_of_2(N),
                     q2.stride(0), j.stride(0), y.stride(0),
                     FROM_CODES=zm1 is not None, HAS_BIAS=bias is not None, PACKED2=bool(packed2),
                     enable_fp_fusion=False)    # scale, then add the bias: two roundings, as documented (no FMA)
    return y.reshape(*lead, O)


