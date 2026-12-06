"""Ternary weights, low-bit activations, and true 2-bit packing.

Training uses BitLinear: it keeps a full-precision "latent" weight and, on every
forward pass, quantizes it to {-1, 0, +1} * scale (absmean, as in BitNet b1.58).
Gradients pass through the rounding with a straight-through estimator (STE).

Inference uses PackedBitLinear: the latent weight is gone. Only the ternary codes
are kept, packed four to a byte (2 bits each), plus one fp32 scale per matrix.

Activations are quantized per token with absmax to `act_bits` (8 or 4). For 4-bit,
an optional Hadamard rotation (BitNet v2 style) spreads outliers across channels
before quantizing, which makes int4 far less lossy.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-5


# ----------------------------------------------------------------------------
# Quantizers
# ----------------------------------------------------------------------------

def ternary_quant(w: torch.Tensor):
    """absmean ternary quantization. Returns (codes in {-1,0,1}, scale)."""
    scale = w.abs().mean().clamp(min=EPS)
    q = (w / scale).round().clamp(-1, 1)
    return q, scale


def act_quant(x: torch.Tensor, bits: int):
    """Per-token symmetric absmax quantization. Returns (integer codes, scale)."""
    qmax = 2 ** (bits - 1) - 1  # 7 for int4, 127 for int8
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=EPS) / qmax
    q = (x / scale).round().clamp(-qmax - 1, qmax)
    return q, scale


def ste(quantized: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """Forward: quantized value. Backward: identity gradient to `original`."""
    return original + (quantized - original).detach()


# ----------------------------------------------------------------------------
# Hadamard rotation (block-diagonal, orthonormal)
# ----------------------------------------------------------------------------

def _hadamard_matrix(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def hadamard_block_size(dim: int, cap: int = 1024) -> int:
    """Largest power of two that divides `dim` (capped)."""
    b = dim & (-dim)
    return min(b, cap)


def apply_hadamard(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    b = h.shape[0]
    shape = x.shape
    return (x.reshape(*shape[:-1], shape[-1] // b, b) @ h.to(x.dtype)).reshape(shape)


# ----------------------------------------------------------------------------
# 2-bit packing: code = value + 1 in {0,1,2}; four codes per byte, LSB first.
# Code 3 is unused (3 states in 2 bits = 1.58 bits of information).
# ----------------------------------------------------------------------------

_SHIFTS = (0, 2, 4, 6)


def pack_ternary(q: torch.Tensor) -> torch.Tensor:
    """[..., K] tensor of {-1,0,1} -> [..., ceil(K/4)] uint8."""
    k = q.shape[-1]
    codes = (q.to(torch.int16) + 1).to(torch.uint8)
    pad = (-k) % 4
    if pad:
        codes = F.pad(codes, (0, pad), value=1)  # pad with code 1 == value 0
    codes = codes.reshape(*codes.shape[:-1], -1, 4)
    packed = codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6)
    return packed.contiguous()


def unpack_ternary(packed: torch.Tensor, k: int, dtype=torch.int8) -> torch.Tensor:
    """[..., ceil(K/4)] uint8 -> [..., K] tensor of {-1,0,1}."""
    shifts = torch.tensor(_SHIFTS, dtype=torch.uint8, device=packed.device)
    codes = (packed.unsqueeze(-1) >> shifts) & 3
    codes = codes.reshape(*packed.shape[:-1], -1)[..., :k]
    return (codes.to(torch.int8) - 1).to(dtype)


# ----------------------------------------------------------------------------
# Layers
# ----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class BitLinear(nn.Module):
    """Quantization-aware linear layer: norm -> [hadamard] -> quant(x) @ ternary(W)^T.

    quant="ternary" trains a W1.58 layer; quant="none" is the full-precision
    baseline with an identical architecture (same norm, same rotation).
    """

    def __init__(self, in_features, out_features, act_bits=8, hadamard=False, quant="ternary", bias=False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.act_bits = act_bits  # mutable during training (8 -> 4 switch)
        self.quant = quant
        self.norm = RMSNorm(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)
        # Full-precision output bias. Without it, a layer can only make a constant output
        # offset from a constant input direction, which pins the activation quantizer's scale.
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.use_hadamard = hadamard
        if hadamard:
            self.register_buffer("h", _hadamard_matrix(hadamard_block_size(in_features)), persistent=False)

    def forward(self, x):
        x = self.norm(x)
        if self.use_hadamard:
            x = apply_hadamard(x, self.h)
        if self.quant == "none":
            return F.linear(x, self.weight, self.bias)
        # Quantize in fp32 for stable scales, then hand back to autocast dtype.
        dtype = x.dtype
        xf = x.float()
        if not torch.is_grad_enabled():
            # Eval: same op order as PackedBitLinear (integer matmul, then scales),
            # so the packed model reproduces this one exactly.
            if self.act_bits < 16:
                xq, xs = act_quant(xf, self.act_bits)
            else:
                xq, xs = xf, torch.ones_like(xf[..., :1])
            wq, ws = ternary_quant(self.weight.float())
            y = F.linear(xq, wq) * (xs * ws)
            if self.bias is not None:
                y = y + self.bias.float()
            return y.to(dtype)
        if self.act_bits < 16:
            xq, xs = act_quant(xf, self.act_bits)
            xf = ste(xq * xs, xf)
        wf = self.weight.float()
        wq, ws = ternary_quant(wf)
        wf = ste(wq * ws, wf)
        b = None if self.bias is None else self.bias.to(dtype)
        return F.linear(xf.to(dtype), wf.to(dtype), b)

    @torch.no_grad()
    def ternary_stats(self):
        q, _ = ternary_quant(self.weight.float())
        n = q.numel()
        return {"neg": (q == -1).sum().item() / n, "zero": (q == 0).sum().item() / n, "pos": (q == 1).sum().item() / n}

    def extra_repr(self):
        return (f"{self.in_features}->{self.out_features}, W={self.quant}, A{self.act_bits}, "
                f"hadamard={self.use_hadamard}, bias={self.bias is not None}")


class PackedBitLinear(nn.Module):
    """Inference-only BitLinear. Weights live as packed 2-bit codes (uint8)."""

    def __init__(self, in_features, out_features, act_bits=8, hadamard=False, bias=False):
        super().__init__()
        self.in_features, self.out_features, self.act_bits = in_features, out_features, act_bits
        self.norm = RMSNorm(in_features)
        self.register_buffer("packed", torch.zeros(out_features, (in_features + 3) // 4, dtype=torch.uint8))
        self.register_buffer("w_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(out_features) if bias else None)
        self.use_hadamard = hadamard
        if hadamard:
            self.register_buffer("h", _hadamard_matrix(hadamard_block_size(in_features)), persistent=False)

    @classmethod
    @torch.no_grad()
    def from_bitlinear(cls, m: BitLinear) -> "PackedBitLinear":
        p = cls(m.in_features, m.out_features, m.act_bits, m.use_hadamard, m.bias is not None).to(m.weight.device)
        q, s = ternary_quant(m.weight.float())
        p.packed.copy_(pack_ternary(q))
        p.w_scale.copy_(s)
        p.norm.weight.copy_(m.norm.weight)
        if m.bias is not None:
            p.bias.copy_(m.bias.float())
        return p

    def forward(self, x):
        # Integer-exact path: int codes are exactly representable in fp32 and the
        # dot products stay well under 2^24, so this matches an int8/int32 kernel.
        dtype = x.dtype
        x = self.norm(x).float()
        if self.use_hadamard:
            x = apply_hadamard(x, self.h)
        if self.act_bits < 16:
            xq, xs = act_quant(x, self.act_bits)
        else:
            xq, xs = x, torch.ones_like(x[..., :1])
        w = unpack_ternary(self.packed, self.in_features, dtype=torch.float32)
        y = F.linear(xq, w) * (xs * self.w_scale)
        if self.bias is not None:
            y = y + self.bias
        return y.to(dtype)

    def extra_repr(self):
        return f"{self.in_features}->{self.out_features}, packed2bit, A{self.act_bits}, hadamard={self.use_hadamard}"
