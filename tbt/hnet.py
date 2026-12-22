"""A one-stage byte-level hierarchical model with learned dynamic chunking (after arXiv 2507.07955), built from
TinyBitTern blocks (0.1.2). tbt/hnet_packed.py builds the packed, document-isolated trainer on it.

    bytes -> byte embedding -> encoder (windowed attention blocks, byte rate)
          -> router: boundary probability p_t from the cosine of adjacent encoder states (t and t - 1 only)
          -> chunks: the encoder states at boundaries (p_t >= 0.5), projected to the core's width
          -> core (TinyBitTern ternary blocks over chunk positions, causal)
          -> dechunk: an exponential moving average over chunks weighted by p (gives the router a gradient),
             each byte reading the chunk it belongs to (whose first byte is at or before it)
          -> confidence factor (straight-through: forward 1, gradient into p) and a residual from the encoder
          -> decoder (windowed attention blocks, byte rate) -> next-byte logits (tied to the byte embedding)

Causality: p_t depends on bytes up to t; a chunk's representative is the encoder state at its first byte; the
core attends to earlier chunks only; byte t reads its own chunk (first byte <= t) and earlier ones (through the
moving average). So no output at t depends on bytes after t (tests/test_hnet.py checks it by perturbation).

The router, its projections and the smoothing run in fp32. The encoder and decoder default to full-precision
weights (quant "none"); the core is ternary like the rest of TinyBitTern. Batches are padded to the largest
chunk count in the batch; padding sits after every real chunk, so causal attention never reads it for a real one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block, Config, RMSNorm, _rope_cache


@dataclass
class HNetConfig:
    core: Config = field(default_factory=lambda: Config(vocab_size=256))   # vocab_size unused for the core
    seq_bytes: int = 2048
    d_enc: int = 384
    enc_layers: int = 2
    dec_layers: int = 2
    enc_heads: int = 6
    enc_window: int = 512
    enc_quant: str = "none"
    ratio: float = 4.0            # target bytes per chunk
    ratio_weight: float = 0.03    # weight of the compression-ratio loss
    # "paper": N/(N-1) ((N-1) F G + (1-F)(1-G)), F the hard boundary fraction (no gradient), G the mean p.
    # "convex": (F_st - 1/N)^2 + (G - 1/N)^2, F_st hard forward with a sigmoid((p - 0.5) / 0.05) gradient.
    # The paper's form is bilinear: F = G = 1/N is a saddle, a minimum only along F = G. Alone (no byte loss) it
    # was measured to oscillate or collapse (docs/research/large-model-design.md, section 12); the convex form
    # converged for targets 2 and 4 there. Experimental: not yet compared in training.
    ratio_loss: str = "paper"


def _local_cfg(h: HNetConfig):
    return Config(vocab_size=256, seq_len=h.seq_bytes, d_model=h.d_enc, n_layers=max(h.enc_layers, h.dec_layers),
                  n_heads=h.enc_heads, ffn_dim=3 * h.d_enc, quant=h.enc_quant,
                  act_bits=16 if h.enc_quant == "none" else h.core.act_bits, window=h.enc_window)


class ByteHNet(nn.Module):
    def __init__(self, h: HNetConfig):
        super().__init__()
        self.h = h
        lc, cc = _local_cfg(h), h.core
        self.embed = nn.Embedding(256, h.d_enc)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.enc = nn.ModuleList(Block(lc, window=h.enc_window) for _ in range(h.enc_layers))
        self.dec = nn.ModuleList(Block(lc, window=h.enc_window) for _ in range(h.dec_layers))
        self.wq = nn.Linear(h.d_enc, h.d_enc, bias=False)
        self.wk = nn.Linear(h.d_enc, h.d_enc, bias=False)
        # random projections: cosines near 0, so p starts near 0.5 (about every other byte a boundary) and the ratio
        # loss moves it to the target. Identity projections were measured to start with no boundaries at all
        # (adjacent encoder states are nearly parallel): one chunk per sequence, which the ratio loss escapes slowly.
        self.up = nn.Linear(h.d_enc, cc.d_model, bias=False)
        self.down = nn.Linear(cc.d_model, h.d_enc, bias=False)
        self.res = nn.Linear(h.d_enc, h.d_enc, bias=False)
        nn.init.zeros_(self.down.weight)             # the decoder starts from the encoder's residual
        self.core = nn.ModuleList(Block(cc, window=cc.block_window(i)) for i in range(cc.n_layers))
        self.core_norm = RMSNorm(cc.d_model)
        self.norm = RMSNorm(h.d_enc)
        ce, se = _rope_cache(h.seq_bytes, h.d_enc // h.enc_heads, cc.rope_theta, "cpu")
        cc_, sc_ = _rope_cache(h.seq_bytes, cc.d_model // cc.n_heads, cc.rope_theta, "cpu")
        self.register_buffer("rope_e", torch.stack([ce, se]), persistent=False)
        self.register_buffer("rope_c", torch.stack([cc_, sc_]), persistent=False)

    def route(self, hs):
        """Boundary probabilities p [B, T] (fp32) from encoder states: p_t = (1 - cos(q_t, k_{t-1})) / 2, p_0 = 1."""
        with torch.autocast(hs.device.type, enabled=False):
            hf = hs.float()
            q = F.normalize(self.wq(hf[:, 1:]), dim=-1)
            k = F.normalize(self.wk(hf[:, :-1]), dim=-1)
            p = (0.5 * (1 - (q * k).sum(-1))).clamp(0, 1)
        return torch.cat([torch.ones_like(p[:, :1]), p], 1)

    def forward(self, x, targets=None, return_stats=False):
        bsz, t = x.shape
        h = self.embed(x)
        ce, se = self.rope_e[0, :t], self.rope_e[1, :t]
        for blk in self.enc:
            h = blk(h, ce, se)
        p = self.route(h)
        b = p >= 0.5
        b[:, 0] = True
        counts = b.sum(1)
        m = int(counts.max())
        # chunk representatives: boundary positions first, in order (stable sort), padded with the last positions
        pos = torch.sort((~b).to(torch.int8), dim=1, stable=True).indices[:, :m]
        valid = torch.arange(m, device=x.device)[None, :] < counts[:, None]
        z = self.up(torch.gather(h, 1, pos[..., None].expand(-1, -1, h.shape[-1])))
        cc, sc = self.rope_c[0, :m], self.rope_c[1, :m]
        for blk in self.core:
            z = blk(z, cc, sc)
        z = self.core_norm(z)
        # dechunk: zbar_c = sum_{j <= c} P_j prod_{j < i <= c} (1 - P_i) z_j (fp32), P the boundary probabilities
        with torch.autocast(x.device.type, enabled=False):
            pc = torch.where(valid, torch.gather(p, 1, pos), torch.ones_like(p[:, :m]))
            lg = torch.cumsum(torch.log((1 - pc).clamp(min=1e-6)), 1)
            diff = lg[:, :, None] - lg[:, None, :]                       # [B, c, j]
            tri = torch.ones(m, m, dtype=torch.bool, device=x.device).tril()
            w = torch.where(tri, torch.exp(diff.clamp(max=0)), torch.zeros_like(diff)) * pc[:, None, :]
            zbar = w @ z.float()
            ci = (torch.cumsum(b.to(torch.int32), 1) - 1).long()         # the chunk each byte belongs to
            u = torch.gather(zbar, 1, ci[..., None].expand(-1, -1, zbar.shape[-1]))
            conf = torch.where(b, p, 1 - p)
            u = u * (conf + (1 - conf).detach())[..., None]              # forward x1, gradient into p
        y = self.down(u.to(h.dtype)) + self.res(h)
        for blk in self.dec:
            y = blk(y, ce, se)
        logits = F.linear(self.norm(y), self.embed.weight)
        stats = {"bytes_per_chunk": (t / counts.float()).mean().detach(), "boundary_frac": b.float().mean().detach(),
                 "p_mean": p.mean().detach()}
        if targets is None:
            return (logits, stats) if return_stats else logits
        ce_loss = F.cross_entropy(logits.float().view(-1, 256), targets.reshape(-1))
        n = self.h.ratio
        f, g = b.float().mean(), p.mean()
        if self.h.ratio_loss == "convex":
            fs = torch.sigmoid((p - 0.5) / 0.05).mean()
            ratio_loss = 10 * (f + fs - fs.detach() - 1 / n) ** 2 + 10 * (g - 1 / n) ** 2
        else:
            ratio_loss = n / (n - 1) * ((n - 1) * f * g + (1 - f) * (1 - g))
        stats.update(ce=ce_loss.detach(), ratio_loss=ratio_loss.detach())
        loss = ce_loss + self.h.ratio_weight * ratio_loss
        return (loss, stats) if return_stats else loss
