"""Microbenchmark of the three matrix multiplies of one ternary layer, by number format.

  forward          Y  = X Wt      X [tokens, in] int4 codes with one scale per token, W [out, in] ternary
  input gradient   dX = dY W      dY [tokens, out]
  weight gradient  dW = dYt X

Backends
  bf16        F.linear / matmul on bf16 tensors (what the model does today)
  fp32_tf32   fp32 with TF32 allowed (train.py sets allow_tf32)
  fp32        fp32, TF32 off
  int8        torch._int_mm, int8 x int8 -> int32
  fp8         torch._scaled_mm on float8_e4m3fn, bf16 output
  nvfp4       torch._scaled_mm_v2 on float4_e2m1fn_x2 with 1x16 block scales, bf16 output. Kernel for all
              three products; e2e for the forward product only, with codes clamped to FP4 values

Each product is timed twice: "kernel" with operands already in the backend's format, and "e2e" from a common
starting point to a common result, so the conversions count:
  forward          from fp32 codes xq and per-token scale xs  -> scaled Y in bf16
  input gradient   from dY in bf16                            -> dX in bf16
  weight gradient  from dY in bf16 and X as the backend saves it (bf16 / fp32 / int8 / fp8) -> dW in fp32
For int8 and fp8 the two gradient products quantize dY per row (per token) first. That is a timing device
only: nothing here says training works with a quantized dY. Note for the weight gradient: a per-token scale
cannot be taken out of a sum over tokens, so a real kernel would have to fold it into dY before quantizing
with one scale per column; the kernel time is the same.

Weights are converted once per step per layer, not per product; that cost is listed separately (weight_prep).

"lean" section: the lean layer of tbt/lean.py holds the ternary
matrix as int8, makes int8 activation codes Q in its forward anyway, and saves them packed two per byte with
the per-token scale s. Timed from exactly those operands:
  forward          today: F.linear((q*s) -> bf16, (T.float()*w) -> bf16).   integer: (Q Tt) * (s*w)
  weight gradient  today: unpack, (q*s) -> bf16, dYt @ x, -> fp32.          integer: (dY*s)t Q
with INT8 (_int_mm) and FP8 (_scaled_mm) kernels; for the weight gradient dY*s is quantized with one scale
for the whole tensor, which the sum over tokens allows.

Also recorded: which operand layouts _int_mm and _scaled_mm accept (with the exact error otherwise), whether
the INT8 and FP8 forward products equal the integer reference, and one attempt each at NVFP4, MXFP4 and MXFP8
through torch._scaled_mm_v2.

  python benchmarks/gemm_bench.py                                  # GPU, all shapes, tokens 4096 and 16384
  python benchmarks/gemm_bench.py --device cpu --sets tiny --tokens 64 --reps 5 --warmup 2      # dry run
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memprof import OUT, busy_exit, gpu_lock, gpu_state, quiet  # noqa: E402

BF16, FP8, I8 = torch.bfloat16, torch.float8_e4m3fn, torch.int8
DIMS = {"tiny": (32, 96), "proxy": (256, 768), "full": (512, 1536), "d1024": (1024, 3072)}   # d_model, ffn_dim


def layers(name):
    d, f = DIMS[name]
    return [("qkv", d, 3 * d), ("o", d, d), ("gate_up", d, 2 * f), ("down", f, d)]


def err(e):
    return f"{type(e).__name__}: {str(e).strip()[:700]}"


class Timer:
    def __init__(self, device, warmup, reps):
        self.sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        self.warmup, self.reps = warmup, reps

    def __call__(self, fn):
        """Median and minimum seconds of fn(), synchronizing around every call."""
        try:
            for _ in range(self.warmup):
                fn()
            ts = []
            for _ in range(self.reps):
                self.sync()
                t0 = time.perf_counter()
                fn()
                self.sync()
                ts.append(time.perf_counter() - t0)
            return {"ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3}
        except Exception as e:  # an unsupported backend is a result
            return {"error": err(e)}


# ------------------------------------------------------------------------------------------------
# FP4 (float4_e2m1fn_x2: two 4-bit floats per byte) helpers
# ------------------------------------------------------------------------------------------------

F4 = torch.float4_e2m1fn_x2
_FP4_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)   # index = exponent << 1 | mantissa


def blocked(x):
    """cuBLAS block-scale layout (as torch.testing._internal.common_quantized.to_blocked)."""
    r, c = x.shape
    rb, cb = -(-r // 128), -(-c // 4)
    p = torch.zeros(rb * 128, cb * 4, device=x.device, dtype=x.dtype)
    p[:r, :c] = x
    return p.view(rb, 128, cb, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def fp4_pack(v):
    """[rows, K] floats, each already one of the 15 FP4 values -> [rows, K/2] float4_e2m1fn_x2."""
    mags = torch.tensor(_FP4_MAGS, device=v.device)
    code = torch.bucketize(v.abs().float(), mags).clamp(max=7).to(torch.uint8) | ((v < 0).to(torch.uint8) << 3)
    return (code[:, 1::2] << 4 | code[:, ::2]).contiguous().view(F4)


def nvfp4_mm(a, b_t, sa, sb, dt=BF16):
    """a [M, K/2] packed along K; b_t [N, K/2] = the second operand transposed, packed along K."""
    S, Z = F.ScalingType, F.SwizzleType
    return F.scaled_mm(a, b_t.t(), sa, S.BlockWise1x16, sb, S.BlockWise1x16, swizzle_a=Z.SWIZZLE_32_4_4,
                       swizzle_b=Z.SWIZZLE_32_4_4, output_dtype=dt)


def nvfp4_scales(rows, k, device, value=1.0):
    return blocked(torch.full((rows, k // 16), value, device=device).to(FP8))


# ------------------------------------------------------------------------------------------------
# what the low-bit entry points accept
# ------------------------------------------------------------------------------------------------

def probe(device):
    """Layouts, scale forms and output types of _int_mm and _scaled_mm; FP4 and block-scaled attempts."""
    out = {}
    n, k, m = 256, 512, 768
    one = torch.ones((), device=device)
    a8 = torch.randint(-8, 8, (n, k), device=device).to(I8)
    b8 = torch.randint(-1, 2, (k, m), device=device).to(I8)
    ref = a8.double() @ b8.double()
    forms = {"row-major": lambda t: t, "transposed view (col-major)": lambda t: t.t().contiguous().t()}

    lay = {}
    for an, af in forms.items():
        for bn, bf in forms.items():
            try:
                y = torch._int_mm(af(a8), bf(b8))
                lay[f"a {an} / b {bn}"] = f"ok, exact {bool((y.double() == ref).all())}"
            except Exception as e:
                lay[f"a {an} / b {bn}"] = err(e)
    out["int_mm_layouts"] = lay
    edge = {}
    for nm, sh in (("16 rows", (16, 64, 64)), ("17 rows", (17, 64, 64)), ("inner dim 68 (not a multiple of 8)", (32, 68, 64)),
                   ("columns 68 (not a multiple of 8)", (32, 64, 68))):
        try:
            torch._int_mm(torch.ones(sh[0], sh[1], dtype=I8, device=device), torch.ones(sh[1], sh[2], dtype=I8, device=device))
            edge[nm] = "ok"
        except Exception as e:
            edge[nm] = err(e)
    out["int_mm_shape_limits"] = edge

    af8, bf8 = a8.to(FP8), b8.to(FP8)
    lay = {}
    for an, af in forms.items():
        for bn, bf in forms.items():
            try:
                y = torch._scaled_mm(af(af8), bf(bf8), one, one, out_dtype=torch.float32)
                lay[f"a {an} / b {bn}"] = f"ok, exact {bool((y.double() == ref).all())}"
            except Exception as e:
                lay[f"a {an} / b {bn}"] = err(e)
    out["scaled_mm_layouts"] = lay
    bcol = bf8.t().contiguous().t()
    od = {}
    for dt in (torch.bfloat16, torch.float32, torch.float16, FP8):
        try:
            y = torch._scaled_mm(af8, bcol, one, one, out_dtype=dt)
            od[str(dt)] = f"ok, equals reference cast to this type: {bool((y.double() == ref.to(dt).double()).all())}"
        except Exception as e:
            od[str(dt)] = err(e)
    out["scaled_mm_out_dtypes"] = od
    sc = {}
    sa, sb = torch.rand(n, 1, device=device) + 0.5, torch.rand(1, m, device=device) + 0.5
    try:
        y = torch._scaled_mm(af8, bcol, sa, sb, out_dtype=torch.bfloat16)
        want = (ref * sa.double() * sb.double())
        sc["rowwise [n,1] and [1,m]"] = (f"ok (bf16 result), max relative error "
                                         f"{float(((y.double() - want).abs() / want.abs().clamp_min(1)).max()):.2e}")
    except Exception as e:
        sc["rowwise [n,1] and [1,m]"] = err(e)
    try:
        torch._scaled_mm(af8, bcol, sa, sb, out_dtype=torch.float32)
        sc["rowwise with fp32 result"] = "ok"
    except Exception as e:
        sc["rowwise with fp32 result"] = err(e)
    try:
        y = torch._scaled_mm(af8, bcol, one * 0.5, one * 3, out_dtype=torch.float32)
        sc["tensorwise"] = f"ok, result is (a * scale_a) @ (b * scale_b): {bool(torch.allclose(y.double(), ref * 1.5))}"
    except Exception as e:
        sc["tensorwise"] = err(e)
    try:
        torch._scaled_mm(af8, bcol, sa, one, out_dtype=torch.float32)
        sc["rowwise a, tensorwise b"] = "ok"
    except Exception as e:
        sc["rowwise a, tensorwise b"] = err(e)
    try:
        torch._scaled_mm(af8, bcol, one, one, out_dtype=torch.float32, use_fast_accum=True)
        sc["use_fast_accum=True"] = "ok"
    except Exception as e:
        sc["use_fast_accum=True"] = err(e)
    try:
        torch._scaled_mm(af8, bcol.to(torch.float8_e5m2), one, one, out_dtype=torch.float32)
        sc["e4m3 x e5m2"] = "ok"
    except Exception as e:
        sc["e4m3 x e5m2"] = err(e)
    for nm, sh in (("inner dim 520 (multiple of 8, not 16)", (256, 520, 768)), ("rows 250", (250, 512, 768)),
                   ("columns 760 (multiple of 8, not 16)", (256, 512, 760))):
        try:
            torch._scaled_mm(torch.ones(sh[0], sh[1], device=device).to(FP8),
                             torch.ones(sh[2], sh[1], device=device).to(FP8).t(), one, one, out_dtype=torch.float32)
            sc[nm] = "ok"
        except Exception as e:
            sc[nm] = err(e)
    out["scaled_mm_scales_and_limits"] = sc

    # FP4 and block-scaled FP8 through _scaled_mm_v2 (torch.nn.functional.scaled_mm)
    v2 = {}
    S, Z = F.ScalingType, F.SwizzleType
    try:
        a4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
        b4 = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2).t()
        fp4_inputs = True
    except Exception as e:
        v2["building float4_e2m1fn_x2 operands"] = err(e)
        fp4_inputs = False
    if fp4_inputs:
        try:
            s1 = blocked(torch.ones(n, k // 16, device=device).to(FP8))
            s2 = blocked(torch.ones(m, k // 16, device=device).to(FP8))
            y = F.scaled_mm(a4, b4, s1, S.BlockWise1x16, s2, S.BlockWise1x16, swizzle_a=Z.SWIZZLE_32_4_4,
                            swizzle_b=Z.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)
            v2["NVFP4 (float4_e2m1fn_x2, 1x16 blocks, e4m3 scales)"] = f"ok, output {tuple(y.shape)} {y.dtype}"
        except Exception as e:
            v2["NVFP4 (float4_e2m1fn_x2, 1x16 blocks, e4m3 scales)"] = err(e)
        try:
            e8 = torch.float8_e8m0fnu
            s1 = blocked(torch.full((n, k // 32), 127, dtype=torch.uint8, device=device)).view(e8)
            s2 = blocked(torch.full((m, k // 32), 127, dtype=torch.uint8, device=device)).view(e8)
            y = F.scaled_mm(a4, b4, s1, S.BlockWise1x32, s2, S.BlockWise1x32, swizzle_a=Z.SWIZZLE_32_4_4,
                            swizzle_b=Z.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)
            v2["MXFP4 (float4_e2m1fn_x2, 1x32 blocks, e8m0 scales)"] = f"ok, output {tuple(y.shape)} {y.dtype}"
        except Exception as e:
            v2["MXFP4 (float4_e2m1fn_x2, 1x32 blocks, e8m0 scales)"] = err(e)
    try:
        e8 = torch.float8_e8m0fnu
        s1 = blocked(torch.full((n, k // 32), 127, dtype=torch.uint8, device=device)).view(e8)
        s2 = blocked(torch.full((m, k // 32), 127, dtype=torch.uint8, device=device)).view(e8)
        y = F.scaled_mm(af8, bcol, s1, S.BlockWise1x32, s2, S.BlockWise1x32, swizzle_a=Z.SWIZZLE_32_4_4,
                        swizzle_b=Z.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)
        v2["MXFP8 (float8_e4m3fn, 1x32 blocks, e8m0 scales)"] = (
            f"ok, equals reference in bf16: {bool((y.double() == ref.to(torch.bfloat16).double()).all())}")
    except Exception as e:
        v2["MXFP8 (float8_e4m3fn, 1x32 blocks, e8m0 scales)"] = err(e)
    try:
        y = F.scaled_mm(af8, bcol, one, S.TensorWise, one, S.TensorWise, output_dtype=torch.bfloat16)
        v2["FP8 tensorwise through the v2 entry point"] = "ok"
    except Exception as e:
        v2["FP8 tensorwise through the v2 entry point"] = err(e)
    # is the NVFP4 result the right number? operands restricted to values FP4 can hold
    try:
        vals = torch.tensor([-6., -4., -3., -2., -1., 0., 1., 2., 3., 4., 6.], device=device)
        xa = vals[torch.randint(0, len(vals), (n, k), device=device)]
        wt = torch.randint(-1, 2, (m, k), device=device).float()           # ternary, [m, k] = second operand transposed
        want = xa.double() @ wt.double().t()
        y = nvfp4_mm(fp4_pack(xa), fp4_pack(wt), nvfp4_scales(n, k, device), nvfp4_scales(m, k, device))
        v2["NVFP4 numeric check: FP4-representable integers x ternary, block scales 1"] = (
            f"ok, equals reference rounded to bf16: {bool((y.double() == want.to(BF16).double()).all())}, "
            f"max abs error {float((y.double() - want).abs().max()):.1f} at reference max {float(want.abs().max()):.0f}")
        y2 = nvfp4_mm(fp4_pack(xa), fp4_pack(wt), nvfp4_scales(n, k, device, 2.0), nvfp4_scales(m, k, device, 0.25))
        v2["NVFP4 block scales 2.0 and 0.25"] = f"result is reference x 0.5: {bool((y2.double() == (want * 0.5).to(BF16).double()).all())}"
        try:
            y3 = nvfp4_mm(fp4_pack(xa), fp4_pack(wt), nvfp4_scales(n, k, device), nvfp4_scales(m, k, device), dt=torch.float32)
            v2["NVFP4 with fp32 result"] = f"ok, exact {bool((y3.double() == want).all())}"
        except Exception as e:
            v2["NVFP4 with fp32 result"] = err(e)
    except Exception as e:
        v2["NVFP4 numeric check: FP4-representable integers x ternary, block scales 1"] = err(e)
    out["scaled_mm_v2_attempts"] = v2
    return out


# ------------------------------------------------------------------------------------------------
# one layer shape
# ------------------------------------------------------------------------------------------------

def bench_shape(device, tokens, n_in, n_out, timer, caps):
    N = tokens
    torch.manual_seed(0)
    xq = torch.randint(-8, 8, (N, n_in), device=device).float()          # int4 codes, held in fp32 as the model does
    xs = torch.rand(N, 1, device=device) * 0.1 + 0.01                     # per-token scale
    wq = torch.randint(-1, 2, (n_out, n_in), device=device).float()       # ternary
    ws = torch.tensor(0.03, device=device)
    dy = (torch.randn(N, n_out, device=device) * 1e-3).to(BF16)
    one = torch.ones((), device=device)
    rowwise = caps["rowwise"]
    int_view_a = caps["int_view_a"]

    res = {"tokens": N, "in": n_in, "out": n_out, "flop": 2 * N * n_in * n_out, "weight_prep": {}, "exact": {}}

    # --- weights in each format (once per step per layer) ---
    wprep = {
        "bf16": lambda: (wq * ws).to(BF16),
        "fp32": lambda: wq * ws,
        "int8": lambda: (wq.to(I8), wq.t().to(I8).contiguous()),
        "fp8": lambda: (wq.to(FP8), wq.t().to(FP8).contiguous()),
    }
    for k, f in wprep.items():
        res["weight_prep"][k] = timer(f)
    wb, w32 = wprep["bf16"](), wprep["fp32"]()
    wi, wit = wprep["int8"]()            # [out, in] and [in, out], both contiguous
    w8, w8t = wprep["fp8"]()
    ws_out = ws.expand(1, n_out).contiguous()
    ws_in = ws.expand(1, n_in).contiguous()

    # --- operands already in each backend's format ---
    xb, x32 = (xq * xs).to(BF16), xq * xs
    xi, x8 = xq.to(I8), xq.to(FP8)
    dy32 = dy.float()

    def q_int8(d):
        d = d.float()
        s = d.abs().amax(1, keepdim=True).clamp_min(1e-30) / 127
        return (d / s).round().to(I8), s

    def q_fp8(d):
        d = d.float()
        s = d.abs().amax(1, keepdim=True).clamp_min(1e-30) / 256
        return (d / s).to(FP8), s

    dqi, si = q_int8(dy)
    dq8, s8 = q_fp8(dy)
    dqi_t = dqi.t() if int_view_a else dqi.t().contiguous()
    dq8_t = dq8.t().contiguous()          # [out, N] row-major, as _scaled_mm wants for its first operand
    x8_t = x8.t().contiguous()            # [in, N]; its .t() is the col-major [N, in] second operand

    def smm(a, b, sa=one, sb=one, dt=BF16):
        return torch._scaled_mm(a, b, sa, sb, out_dtype=dt)

    cases = {}

    # forward: kernel, and e2e from (xq fp32, xs) to scaled bf16 Y
    def run(product, backend, tf32=None):
        if tf32 is not None and device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = tf32
        k, e = BACK[product][backend]
        cases.setdefault(product, {})[backend] = {"kernel": timer(k), "e2e": timer(e)}

    sc_tok = xs * ws
    BACK = {
        "forward": {
            "bf16": (lambda: F.linear(xb, wb), lambda: F.linear((xq * xs).to(BF16), wb)),
            "fp32_tf32": (lambda: F.linear(x32, w32), lambda: F.linear(xq * xs, w32).to(BF16)),
            "fp32": (lambda: F.linear(x32, w32), lambda: F.linear(xq * xs, w32).to(BF16)),
            "int8": (lambda: torch._int_mm(xi, wit), lambda: (torch._int_mm(xq.to(I8), wit) * (xs * ws)).to(BF16)),
            "fp8": (lambda: smm(x8, w8.t()),
                    (lambda: smm(xq.to(FP8), w8.t(), xs, ws_out)) if rowwise else
                    (lambda: (smm(xq.to(FP8), w8.t(), dt=torch.float32) * (xs * ws)).to(BF16))),
        },
        "input_grad": {
            "bf16": (lambda: dy @ wb, lambda: dy @ wb),
            "fp32_tf32": (lambda: dy32 @ w32, lambda: (dy.float() @ w32).to(BF16)),
            "fp32": (lambda: dy32 @ w32, lambda: (dy.float() @ w32).to(BF16)),
            "int8": (lambda: torch._int_mm(dqi, wi), None),
            "fp8": (lambda: smm(dq8, w8t.t()), None),
        },
        "weight_grad": {
            "bf16": (lambda: dy.t() @ xb, lambda: (dy.t() @ xb).float()),
            "fp32_tf32": (lambda: dy32.t() @ x32, lambda: dy.float().t() @ x32),
            "fp32": (lambda: dy32.t() @ x32, lambda: dy.float().t() @ x32),
            "int8": (lambda: torch._int_mm(dqi_t, xi), None),
            "fp8": (lambda: smm(dq8_t, x8_t.t(), dt=torch.float32), None),
        },
    }

    def ig_int8():
        q, s = q_int8(dy)
        return (torch._int_mm(q, wi) * (s * ws)).to(BF16)

    def ig_fp8():
        q, s = q_fp8(dy)
        if rowwise:
            return smm(q, w8t.t(), s, ws_in)
        return (smm(q, w8t.t(), dt=torch.float32) * (s * ws)).to(BF16)

    def wg_int8():
        q, s = q_int8(dy)
        qt = q.t() if int_view_a else q.t().contiguous()
        return torch._int_mm(qt, xi).float() * ws

    def wg_fp8():
        q, s = q_fp8(dy)
        return smm(q.t().contiguous(), x8.t().contiguous().t(), ws, one, dt=torch.float32)

    BACK["input_grad"]["int8"] = (BACK["input_grad"]["int8"][0], ig_int8)
    BACK["input_grad"]["fp8"] = (BACK["input_grad"]["fp8"][0], ig_fp8)
    BACK["weight_grad"]["int8"] = (BACK["weight_grad"]["int8"][0], wg_int8)
    BACK["weight_grad"]["fp8"] = (BACK["weight_grad"]["fp8"][0], wg_fp8)

    for product in ("forward", "input_grad", "weight_grad"):
        run(product, "bf16")
        run(product, "fp32_tf32", tf32=True)
        run(product, "fp32", tf32=False)
        run(product, "int8")
        run(product, "fp8")

    # NVFP4: kernel on random FP4 operands. Packing into FP4 has no stock operator, and int4 codes are not
    # all FP4 values (5, 7 and 8 are missing). The forward e2e below is a timing device: codes clamped to
    # +-4 (all FP4 values), packed with stock PyTorch operators (fp4_pack), block scales 1, then the usual
    # per-token scaling of the fp32 result. The gradient products have no e2e number.
    def rnd4(rows, k):
        return torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device=device).view(F4)

    fwd_e2e = {"error": "not built"}
    try:
        w4 = fp4_pack(wq)                                   # [out, in/2]: the second operand transposed
        sx, sw = nvfp4_scales(N, n_in, device), nvfp4_scales(n_out, n_in, device)
        fwd_e2e = timer(lambda: (nvfp4_mm(fp4_pack(xq.clamp(-4, 4)), w4, sx, sw, dt=torch.float32) * (xs * ws)).to(BF16))
        res["weight_prep"]["nvfp4"] = timer(lambda: fp4_pack(wq))
        res["nvfp4_pack_activations"] = timer(lambda: fp4_pack(xq.clamp(-4, 4)))
        y4 = nvfp4_mm(fp4_pack(xq.clamp(-4, 4)), w4, sx, sw, dt=torch.float32)
        ref4 = xq.clamp(-4, 4).double() @ wq.double().t()
        res["exact"]["nvfp4 (codes clamped to +-4, fp32 result)"] = {
            "equal": bool((y4.double() == ref4).all()), "max_abs_err": float((y4.double() - ref4).abs().max()),
            "ref_max_abs": float(ref4.abs().max())}
        del y4, ref4
    except Exception as e:
        fwd_e2e = {"error": err(e)}

    for product, (m_, k_, n_) in (("forward", (N, n_in, n_out)), ("input_grad", (N, n_out, n_in)),
                                  ("weight_grad", (n_out, N, n_in))):
        try:
            a4, b4 = rnd4(m_, k_), rnd4(n_, k_)
            s1, s2 = nvfp4_scales(m_, k_, device), nvfp4_scales(n_, k_, device)
            kern = timer(lambda: nvfp4_mm(a4, b4, s1, s2))
        except Exception as e:
            kern = {"error": err(e)}
        cases[product]["nvfp4"] = {"kernel": kern, "e2e": fwd_e2e if product == "forward" else {"error": "not built"}}
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    res["cases"] = cases

    # --- exactness of the forward product against the integer reference ---
    ref = xq.double() @ wq.double().t()

    def check(name, fn, target=None):
        try:
            y = fn().double()
            t = ref if target is None else target
            res["exact"][name] = {"equal": bool((y == t).all()), "max_abs_err": float((y - t).abs().max()),
                                  "ref_max_abs": float(ref.abs().max())}
        except Exception as e:
            res["exact"][name] = {"error": err(e)}

    check("int8 (_int_mm, int32 result)", lambda: torch._int_mm(xi, wit))
    check("fp8 (_scaled_mm, fp32 result)", lambda: smm(x8, w8.t(), dt=torch.float32))
    check("fp8 (_scaled_mm, bf16 result) vs reference rounded to bf16", lambda: smm(x8, w8.t()), ref.to(BF16).double())
    check("fp32 (TF32 on) on integer operands", lambda: F.linear(xq, wq))
    check("bf16 on integer operands vs reference rounded to bf16", lambda: F.linear(xq.to(BF16), wq.to(BF16)),
          ref.to(BF16).double())
    return res


def lean_formulations(device, tokens, n_in, n_out, timer):
    """Forward and weight gradient as tbt/lean.py computes them today, and as codes-times-ternary integer
    products, each from what the lean layer holds. Returns ms per variant."""
    from tbt.lean import pack_nibbles, unpack_nibbles
    N = tokens
    torch.manual_seed(1)
    q = torch.randint(-8, 8, (N, n_in), device=device).float()      # the quantizer's output: integer-valued fp32
    s = torch.rand(N, 1, device=device) * 0.1 + 0.01
    tern = torch.randint(-1, 2, (n_out, n_in), device=device).to(I8)  # state.ternary()
    wscale = torch.tensor(0.03, device=device)
    dy = (torch.randn(N, n_out, device=device) * 1e-3).to(BF16)
    packed = pack_nibbles(q.to(I8))                                   # what the layer saved
    one = torch.ones((), device=device)
    out = {}

    # ---- forward: from q (fp32 codes), s, tern (int8), wscale -> y (bf16) and int8 codes ----
    def f_today():
        y = F.linear((q * s).to(BF16), (tern.float() * wscale).to(BF16))
        return y, q.to(I8)

    def f_int8():
        codes = q.to(I8)
        return (torch._int_mm(codes, tern.t()) * (s * wscale)).to(BF16), codes

    def f_int8_bf16scale():          # one pass over the result: int32 * bf16 scale -> bf16
        codes = q.to(I8)
        return torch._int_mm(codes, tern.t()) * (s * wscale).to(BF16), codes

    def f_fp8():
        codes = q.to(I8)
        y = torch._scaled_mm(q.to(FP8), tern.to(FP8).t(), one, one, out_dtype=torch.float32)
        return (y * (s * wscale)).to(BF16), codes

    def f_fp8_bf16():                # bf16 result straight from the kernel, scaled in bf16
        codes = q.to(I8)
        return torch._scaled_mm(q.to(FP8), tern.to(FP8).t(), one, one, out_dtype=BF16) * (s * wscale).to(BF16), codes

    for name, fn in (("today (bf16)", f_today), ("int8", f_int8), ("int8, scaled in bf16", f_int8_bf16scale),
                     ("fp8", f_fp8), ("fp8, bf16 result scaled in bf16", f_fp8_bf16)):
        out["forward | " + name] = timer(fn)
    try:
        ref = (q.double() @ tern.double().t()) * (s.double() * wscale.double())
        for name, fn in (("today (bf16)", f_today), ("int8", f_int8), ("fp8", f_fp8), ("int8, scaled in bf16", f_int8_bf16scale)):
            y = fn()[0].double()
            out["forward | " + name]["max_rel_err_vs_exact"] = float(((y - ref).abs() / ref.abs().clamp_min(1e-3)).max())
        del ref, y
    except Exception as e:
        out["forward | check"] = {"error": err(e)}

    # ---- weight gradient: from dy (bf16), packed codes, s -> dW fp32 [out, in] ----
    def w_today():
        xin = (unpack_nibbles(packed, n_in).float() * s).to(BF16)
        return dy.t().mm(xin).float()

    def w_bf16_codes():              # (dY*s)t Q with a bf16 kernel: the scale goes to dY, the codes are cast
        return (dy.float() * s).to(BF16).t().mm(unpack_nibbles(packed, n_in).to(BF16)).float()

    def w_int8():
        d = dy.float() * s
        c = d.abs().amax().clamp_min(1e-30) / 127
        return torch._int_mm((d / c).round().to(I8).t(), unpack_nibbles(packed, n_in)).float() * c

    def w_fp8():
        d = dy.float() * s
        c = d.abs().amax().clamp_min(1e-30) / 256
        a = (d / c).to(FP8).t().contiguous()                              # [out, N], row-major
        b = unpack_nibbles(packed, n_in).t().contiguous().to(FP8)          # [in, N]; .t() is the col-major operand
        return torch._scaled_mm(a, b.t(), c, one, out_dtype=torch.float32)

    for name, fn in (("today (bf16)", w_today), ("bf16 on codes", w_bf16_codes), ("int8", w_int8), ("fp8", w_fp8)):
        out["weight_grad | " + name] = timer(fn)
    try:
        ref = (dy.double() * s.double()).t() @ q.double()
        for name, fn in (("today (bf16)", w_today), ("bf16 on codes", w_bf16_codes), ("int8", w_int8), ("fp8", w_fp8)):
            y = fn().double()
            out["weight_grad | " + name]["rel_err_vs_exact"] = float((y - ref).norm() / ref.norm())
        del ref, y
    except Exception as e:
        out["weight_grad | check"] = {"error": err(e)}
    # the pieces, alone
    out["piece | unpack codes"] = timer(lambda: unpack_nibbles(packed, n_in))
    out["piece | q -> int8"] = timer(lambda: q.to(I8))
    out["piece | q*s -> bf16"] = timer(lambda: (q * s).to(BF16))
    out["piece | tern -> bf16 float weight"] = timer(lambda: (tern.float() * wscale).to(BF16))
    out["piece | tern -> fp8"] = timer(lambda: tern.to(FP8))
    return out


def table(results, part):
    """Markdown rows: time relative to bf16 for one part ('kernel' or 'e2e')."""
    lines = []
    for r in results:
        for product, backs in r["cases"].items():
            base = backs["bf16"][part].get("ms")
            cells = []
            for b in ("bf16", "fp32_tf32", "fp32", "int8", "fp8", "nvfp4"):
                c = backs.get(b, {}).get(part, {"error": "missing"})
                cells.append("failed" if "error" in c else f"{c['ms']:.3f}" + (f" ({base / c['ms']:.2f}x)" if base and b != "bf16" else ""))
            lines.append(f"| {r['set']} {r['layer']} {r['in']}->{r['out']} | {r['tokens']} | {product} | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sets", default="proxy,full,d1024")
    ap.add_argument("--tokens", default="4096,16384")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="time although the GPU is not quiet (marked in the output)")
    ap.add_argument("--idle_mib", type=float, default=1024.0,
                    help="GPU memory in use by other processes that still counts as quiet (the Windows desktop "
                         "alone can hold more than 1 GiB); recorded in the output")
    ap.add_argument("--no_lean", action="store_true", help="skip the lean-layer formulations")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    device = a.device
    cuda = device == "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    before = gpu_state() if cuda else {}
    if cuda and not quiet(before, max_mib=a.idle_mib) and not a.force:
        busy_exit(f"GPU is not quiet ({before}); not timing. --force runs anyway and marks the output.")
    out = {"device": device, "torch": torch.__version__, "gpu_before": before, "idle_mib": a.idle_mib, "quiet_before": quiet(before, max_mib=a.idle_mib) if cuda else None,
           "warmup": a.warmup, "reps": a.reps, "results": []}
    with gpu_lock("P1 gemm_bench", device):
        if cuda:
            out["gpu"] = torch.cuda.get_device_name(0)
            out["capability"] = list(torch.cuda.get_device_capability(0))
            out["cuda"] = torch.version.cuda
            torch.backends.cuda.matmul.allow_tf32 = True
        out["probe"] = probe(device)
        for k, v in out["probe"].items():
            print(f"{k}:")
            for kk, vv in v.items():
                print(f"   {kk}: {vv}")
        lay_i, lay_s = out["probe"]["int_mm_layouts"], out["probe"]["scaled_mm_scales_and_limits"]
        caps = {"rowwise": lay_s["rowwise [n,1] and [1,m]"].startswith("ok"),
                "int_view_a": lay_i["a transposed view (col-major) / b row-major"].startswith("ok")}
        out["caps"] = caps
        timer = Timer(device, a.warmup, a.reps)
        for name in [s for s in a.sets.split(",") if s]:
            for tokens in [int(t) for t in a.tokens.split(",") if t]:
                for layer, n_in, n_out in layers(name):
                    try:
                        r = bench_shape(device, tokens, n_in, n_out, timer, caps)
                    except Exception as e:
                        r = {"tokens": tokens, "in": n_in, "out": n_out, "error": err(e), "cases": {}}
                    r.update(set=name, layer=layer)
                    out["results"].append(r)
                    if cuda:
                        torch.cuda.empty_cache()
                    b = r["cases"].get("forward", {})
                    print(f"{name:6s} {layer:8s} {n_in:5d}->{n_out:5d} tokens {tokens:6d}: " + (r.get("error") or ", ".join(
                        f"{k} {v['kernel'].get('ms', float('nan')):.3f}/{v['e2e'].get('ms', float('nan')):.3f}" for k, v in b.items())
                        + " ms forward kernel/e2e"), flush=True)
        if cuda:
            torch.cuda.synchronize()
            time.sleep(4)      # nvidia-smi averages over about a second; let our own load drain first
        out["lean"] = []
        if not a.no_lean:
            for name in [s for s in a.sets.split(",") if s]:
                for tokens in [int(t) for t in a.tokens.split(",") if t]:
                    for layer, n_in, n_out in layers(name):
                        try:
                            r = {"cases": lean_formulations(device, tokens, n_in, n_out, timer)}
                        except Exception as e:
                            r = {"error": err(e), "cases": {}}
                        r.update(set=name, layer=layer, tokens=tokens, **{"in": n_in, "out": n_out})
                        out["lean"].append(r)
                        if cuda:
                            torch.cuda.empty_cache()
                        c = r["cases"]
                        print(f"lean {name:6s} {layer:8s} {n_in:5d}->{n_out:5d} tokens {tokens:6d}: " + (r.get("error") or "; ".join(
                            f"{k} {v.get('ms', float('nan')):.3f}" for k, v in c.items() if not k.startswith("piece") and "ms" in v)),
                            flush=True)
            if cuda:
                torch.cuda.synchronize()
                time.sleep(4)
        out["gpu_after"] = gpu_state(2) if cuda else {}
    hdr = "| layer | tokens | product | bf16 ms | fp32 TF32 | fp32 | int8 | fp8 | nvfp4 |\n|---|---|---|---|---|---|---|---|---|"
    ok = [r for r in out["results"] if r["cases"]]
    md = ["Kernel only (operands already converted); in brackets: speed relative to bf16", "", hdr, *table(ok, "kernel"), "",
          "End to end (conversions included)", "", hdr, *table(ok, "e2e")]
    name = f"gemm_{device}{a.tag}"
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"-> {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
