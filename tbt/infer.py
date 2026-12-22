"""Incremental inference for TernaryLM with a preallocated key/value cache: grouped-query attention, sliding-window
layers, a looped core, bf16 / fp16 / int8 cache entries, chunked prefill. Works with the training model or the
packed model (build_packed); nothing here changes either.

    cache = KVCache(model, batch=1, max_len=65536, kv_dtype="int8")
    logits = prefill(model, prompt_ids, cache, chunk=2048)       # [B, V] for the last prompt position
    for _ in range(n):
        tok = logits.argmax(-1)
        logits = decode_step(model, tok, cache)

The cache holds one entry per *executed* block (Config.block_order()): each pass of a looped block attends over
its own keys and values, which differ from pass to pass even though the weights are shared. A windowed block keeps
a ring of `window` slots (its query never looks further back); a global block keeps max_len slots. Positions are
absolute, rotated with RoPE before they are written, so a ring needs no re-rotation.

int8 entries: one fp16 scale per (batch, kv head, position): absmax / 127 over the head dimension, rounded to
nearest. Keys and values are dequantized to the compute dtype where attention reads them.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import _apply_rope, attend

_DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "int8": torch.int8}


class _Entry:
    __slots__ = ("k", "v", "ks", "vs", "pos", "cap", "window")

    def __init__(self, b, kv, cap, d, dtype, device, window):
        self.cap, self.window = cap, window
        self.k = torch.zeros(b, kv, cap, d, dtype=dtype, device=device)
        self.v = torch.zeros(b, kv, cap, d, dtype=dtype, device=device)
        q8 = dtype == torch.int8
        self.ks = torch.zeros(b, kv, cap, dtype=torch.float16, device=device) if q8 else None
        self.vs = torch.zeros(b, kv, cap, dtype=torch.float16, device=device) if q8 else None
        self.pos = torch.full((cap,), -1, dtype=torch.long, device=device)   # absolute position in each slot


def _q8(x):
    s = (x.float().abs().amax(-1) / 127).clamp(min=1e-8)
    return torch.round(x.float() / s[..., None]).clamp(-127, 127).to(torch.int8), s.to(torch.float16)


class KVCache:
    def __init__(self, model, batch, max_len, kv_dtype="bf16", device=None):
        cfg = model.cfg
        dev = device or model.embed.weight.device
        self.dtype = _DT[kv_dtype]
        self.length = 0
        self.max_len = max_len
        self.entries = []
        for i in cfg.block_order():
            at = model.blocks[i].attn
            win = getattr(at, "window", 0)
            cap = min(win, max_len) if win else max_len
            self.entries.append(_Entry(batch, at.n_kv_heads, cap, at.head_dim, self.dtype, dev, win))

    def nbytes(self):
        return sum(t.numel() * t.element_size() for e in self.entries
                   for t in (e.k, e.v, e.ks, e.vs, e.pos) if t is not None)

    def write(self, j, k, v, p0):
        """Keys and values [B, KV, T, D] for positions p0 .. p0 + T - 1 into entry j (a ring keeps the last cap)."""
        e = self.entries[j]
        t = k.shape[2]
        if t > e.cap:                                     # only the last cap positions can ever be read again
            k, v, p0, t = k[:, :, -e.cap:], v[:, :, -e.cap:], p0 + t - e.cap, e.cap
        if e.window:
            slots = torch.arange(p0, p0 + t, device=k.device) % e.cap
        else:
            if p0 + t > e.cap:
                raise ValueError(f"cache full: {p0 + t} positions, max_len {self.max_len}")
            slots = torch.arange(p0, p0 + t, device=k.device)
        if e.ks is not None:
            (kq, ks), (vq, vs) = _q8(k), _q8(v)
            e.k[:, :, slots], e.v[:, :, slots], e.ks[:, :, slots], e.vs[:, :, slots] = kq, vq, ks, vs
        else:
            e.k[:, :, slots], e.v[:, :, slots] = k.to(e.k.dtype), v.to(e.v.dtype)
        e.pos[slots] = torch.arange(p0, p0 + t, device=k.device)

    def read(self, j, dtype):
        """(k, v, positions) of every filled slot, in compute dtype."""
        e = self.entries[j]
        filled = e.pos >= 0
        idx = filled.nonzero().squeeze(1)
        k, v = e.k[:, :, idx], e.v[:, :, idx]
        if e.ks is not None:
            k = k.to(dtype) * e.ks[:, :, idx, None].to(dtype)
            v = v.to(dtype) * e.vs[:, :, idx, None].to(dtype)
        return k.to(dtype), v.to(dtype), e.pos[idx]


def _attend_cached(q, k, v, qpos, kpos, window):
    """q [B, H, Tq, D] at absolute positions qpos [Tq]; k, v [B, KV, Tk, D] at kpos [Tk]: causal and windowed by
    position. Decoding (Tq = 1) shares each kv head with its query group; a prefill chunk after the first repeats the
    kv heads for its call (a temporary [B, H, Tk, D] per tensor) and builds a [Tq, Tk] mask."""
    b, h, tq, d = q.shape
    kv = k.shape[1]
    mask = kpos[None, :] <= qpos[:, None]
    if window:
        mask &= (qpos[:, None] - kpos[None, :]) < window
    if tq > 1:                                            # chunked prefill: memory-efficient SDPA with the mask
        g = h // kv                                       # (kv expanded for this call only: Tk x H x D per tensor)
        return F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1),
                                              attn_mask=mask)
    qg = q.reshape(b, kv, h // kv * tq, d)                # decode: each kv head with its group of query heads
    att = (qg.float() @ k.float().transpose(-1, -2)) * d ** -0.5
    att = att.view(b, kv, h // kv, tq, -1).masked_fill(~mask, float("-inf"))
    y = att.softmax(-1).view(b, kv, h // kv * tq, -1) @ v.float()
    return y.view(b, h, tq, d).to(q.dtype)


def _layer_run(model, x, cache, p0, t, dense_ok):
    cos, sin = model.rope(t, p0)
    qpos = torch.arange(p0, p0 + t, device=x.device)
    for j, i in enumerate(model.cfg.block_order()):
        blk = model.blocks[i]
        at = blk.attn
        b, _, c = x.shape
        q, k, v = at.split(at.qkv(x))
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        win = getattr(at, "window", 0)
        if dense_ok:                                     # the first chunk from position 0: the training kernel
            y = attend(q, k, v, win)
            cache.write(j, k, v, p0)
        else:                                            # earlier positions from the cache, this chunk as computed;
            ck, cv, kpos = cache.read(j, q.dtype)        # read before writing: a chunk longer than a ring would
            y = _attend_cached(q, torch.cat([ck, k], 2), torch.cat([cv, v], 2),   # overwrite keys it still needs
                               qpos, torch.cat([kpos, qpos]), win)
            cache.write(j, k, v, p0)
        x = x + at.o(y.transpose(1, 2).reshape(b, t, c))
        x = x + blk.ffn(x)
    return x


def _logits(model, x):
    x = model.norm(x)
    w = model.embed.weight if model.lm_head is None else model.lm_head.weight
    return F.linear(x, w)


@torch.no_grad()
def prefill(model, idx, cache, chunk=None):
    """Run the prompt idx [B, T] into the cache; logits [B, V] of its last position. chunk: positions per pass
    (bounds activation memory for long prompts; the first chunk uses the training attention kernel)."""
    t = idx.shape[1]
    chunk = chunk or t
    x_last = None
    for p0 in range(0, t, chunk):
        ids = idx[:, p0:p0 + chunk]
        x = _layer_run(model, model.embed(ids), cache, cache.length, ids.shape[1], dense_ok=cache.length == 0)
        cache.length += ids.shape[1]
        x_last = x[:, -1:]
    return _logits(model, x_last)[:, 0]


@torch.no_grad()
def decode_step(model, tok, cache):
    """One new token per sequence, tok [B] -> logits [B, V]."""
    x = _layer_run(model, model.embed(tok[:, None]), cache, cache.length, 1, dense_ok=False)
    cache.length += 1
    return _logits(model, x)[:, 0]
