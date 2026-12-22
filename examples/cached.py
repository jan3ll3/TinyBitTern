"""One-token-at-a-time inference for tbt.model.TernaryLM with cached keys and values (no edits to tbt/).

The arithmetic is that of model.forward: activations are quantized per token, so an earlier position's keys
and values never change when later tokens arrive. Numerically the result can still differ from a full
forward pass in the last bits (different summation order in attention), and with 4-bit activations such a
difference can flip a rounding and move a logit by 0.1 or more.

Blocks run in model.cfg.block_order(), as in model.forward, so a looped core runs loop_iters times; the cache
holds one (keys, values) entry per use of a block in that order (new_cache), since each pass through a looped
block sees different inputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbt.model import _apply_rope  # noqa: E402


def new_cache(model):
    """An empty cache for step_cached: one entry per block use in model.cfg.block_order()."""
    if model.cfg.kv_heads != model.cfg.n_heads or model.cfg.window:
        raise ValueError("examples/cached.py covers multi-head attention without a window; use tbt.infer")
    return [None] * len(model.cfg.block_order())


def _head(model, x):
    w = model.embed.weight if model.lm_head is None else model.lm_head.weight
    return F.linear(model.norm(x), w)


@torch.no_grad()
def step_cached(model, tok, pos, cache):
    """tok [B] at window position `pos` -> logits [B, V]; `cache` (new_cache(model) at start: one entry per
    block use in model.cfg.block_order()) grows."""
    x = model.embed(tok)[:, None]
    cos, sin = model.rope_cos[pos:pos + 1], model.rope_sin[pos:pos + 1]
    order = model.cfg.block_order()
    if len(cache) != len(order):
        raise ValueError(f"cache has {len(cache)} entries but the model runs {len(order)} blocks: use new_cache(model)")
    for i, b_i in enumerate(order):
        blk = model.blocks[b_i]
        a = blk.attn
        b, _, c = x.shape
        q, k, v = a.qkv(x).split(c, dim=-1)
        q, k, v = (z.view(b, 1, a.n_heads, a.head_dim).transpose(1, 2) for z in (q, k, v))
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if cache[i] is not None:
            k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
        cache[i] = (k, v)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + a.o(y.transpose(1, 2).reshape(b, 1, c))
        x = x + blk.ffn(x)
    return _head(model, x)[:, 0]


@torch.no_grad()
def prime(model, toks):
    """Feed toks [B, T] at positions 0..T-1 in one block; returns the cache to continue from position T."""
    x = model.embed(toks)
    t = toks.shape[1]
    cos, sin = model.rope_cos[:t], model.rope_sin[:t]
    cache = []
    for b_i in model.cfg.block_order():
        blk = model.blocks[b_i]
        a = blk.attn
        b, _, c = x.shape
        q, k, v = a.qkv(x).split(c, dim=-1)
        q, k, v = (z.view(b, t, a.n_heads, a.head_dim).transpose(1, 2) for z in (q, k, v))
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        cache.append((k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.o(y.transpose(1, 2).reshape(b, t, c))
        x = x + blk.ffn(x)
    return cache


class StreamPredictor:
    """Next-symbol logits for a stream, one symbol at a time, with the windowing of enwik8_eval.py: a window
    of seq_len positions; when it is full, restart from the last `context` symbols (re-fed as one block).
    Every symbol after the first seq_len is therefore predicted from at least `context` earlier ones.
    Encoder and decoder both run exactly this, so they do the same arithmetic in the same order."""

    def __init__(self, model, seq_len, context, device="cpu"):
        self.model, self.seq_len, self.context, self.device = model, seq_len, context, device
        self.cache, self.pos, self.hist = new_cache(model), 0, []

    def feed(self, symbol: int) -> torch.Tensor:
        """Give the next known symbol; returns the logits [V] for the one after it."""
        if self.pos == self.seq_len:
            ctx = torch.tensor([self.hist[-self.context:]], device=self.device)
            self.cache, self.pos = prime(self.model, ctx), self.context
        tok = torch.tensor([symbol], device=self.device)
        logits = step_cached(self.model, tok, self.pos, self.cache)[0]
        self.pos += 1
        self.hist.append(symbol)
        return logits
