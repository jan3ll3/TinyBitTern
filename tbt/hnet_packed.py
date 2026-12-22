"""Production packed byte H-Net on the TinyBitTern training engine (RealTrainer, lean blocks, packed ternary
states). Derived from a paired research adapter (a benchmark that is not part of the release); this module adds
what long pretraining needs:

* documents packed into fixed-length byte rows, with attention isolated per document in the byte encoder, the
  core and the decoder (FlexAttention block masks on CUDA, an explicit boolean mask on the CPU), the moving
  average reset at every document start, and each document's first byte conditioned on byte 0;
* grouped-query attention and local (windowed) / global core blocks from Config (n_kv_heads, window,
  global_blocks);
* RoPE tables built for whatever length a batch has (nothing positional is stored in the weights, so the
  training context can change between checkpoints);
* a causal boundary budget per document, `boundary_cap` chunks per 128 bytes: at offset j of a document at most
  1 + floor(cap * j / 128) chunks are kept so far (the document's first byte is always one). A row of T bytes and
  D documents then holds at most D + floor(cap * (T - D) / 128) chunks (`chunk_bound`), whatever the documents'
  lengths; `force_boundaries` with `worst_case_docs` reaches that bound (the fit check). Counters of kept /
  rejected boundaries and router saturation cover the positions that have a target only.

Precision: the transformer matrices of the encoder, core and decoder are ternary with packed states; the router
(wq, wk), the width projections (up, down) and the residual projection (res) are fp32 on AdamW, as in the paired
run; the router, chunk selection, moving average and ratio loss run in fp32.
"""
from __future__ import annotations

import math
import os
from collections import namedtuple
from dataclasses import asdict, dataclass, fields
from functools import partial

import torch
import torch.utils.checkpoint
import torch.nn.functional as F

from . import lean
from .hnet import ByteHNet, HNetConfig
from .model import Config, _rope_cache
from .quant import unpack_ternary
from .real import RealTrainer, _check_format, _fill_skeleton

Packed = namedtuple("Packed", "bytes docs")      # model input: [B, T] int64 bytes, [B, T] int32 document ids
PRETRAIN_FORMAT = "tbt-hnet-pretrain-v1"         # a pretraining run's checkpoint: {"format", "arch", "trainer", ...}
EXPORT_FORMAT = "tbt-hnet-export-v1"


@dataclass
class HNetArch:
    """Everything that fixes the weights' shapes and meaning. A checkpoint's arch must equal the run's."""
    name: str = "hnet"
    d_model: int = 1024
    n_layers: int = 23
    n_heads: int = 16
    n_kv_heads: int = 0                # 0 = n_heads (multi-head)
    ffn_dim: int = 3072
    loop_start: int = 8
    loop_end: int = 14
    loop_iters: int = 2
    core_window: int = 0               # chunks; 0 = every core block global
    global_blocks: str = ""            # physical core blocks with full attention when core_window > 0
    d_enc: int = 384
    enc_layers: int = 2
    dec_layers: int = 2
    enc_heads: int = 6
    enc_window: int = 512              # bytes
    rope_theta_core: float = 10000.0
    rope_theta_bytes: float = 10000.0
    act_bits: int = 4
    ratio: float = 4.0                 # target bytes per chunk
    ratio_weight: float = 0.03

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown architecture keys {sorted(unknown)}")
        return cls(**d)

    def to_dict(self):
        return asdict(self)

    def core_config(self):
        cfg = Config(vocab_size=256, seq_len=4096, d_model=self.d_model, n_layers=self.n_layers,
                     n_heads=self.n_heads, ffn_dim=self.ffn_dim, quant="ternary", act_bits=self.act_bits,
                     loop_start=self.loop_start, loop_end=self.loop_end, loop_iters=self.loop_iters,
                     n_kv_heads=self.n_kv_heads, window=self.core_window, global_blocks=self.global_blocks,
                     rope_theta=self.rope_theta_core)
        cfg.check_attention()
        cfg.block_order()
        return cfg

    def param_counts(self):
        """Exact parameter counts of the built model (no build needed)."""
        d, hd = self.d_model, self.d_model // self.n_heads
        kv = (self.n_kv_heads or self.n_heads) * hd
        block = d * d + d * 2 * kv + d * d + d * 2 * self.ffn_dim + self.ffn_dim * d + 3 * d + self.ffn_dim   # + norm gains
        de = self.d_enc
        lblock = 4 * de * de + 3 * de * 3 * de + 6 * de
        core = self.n_layers * block
        byte = (self.enc_layers + self.dec_layers) * lblock
        fp32 = 2 * de * de + 2 * de * d + de * de           # wq, wk, up, down, res
        other = 256 * de + d + de                           # byte embedding (tied head), core_norm, norm
        executed = len(self.core_config().block_order()) * block
        return {"core": core, "byte_layers": byte, "fp32_projections": fp32, "embedding_norms": other,
                "total": core + byte + fp32 + other, "core_executed_per_chunk": executed}


def build_model(arch: HNetArch, seed=0):
    """A float ByteHNet in the layout RealTrainer converts: ternary encoder, core and decoder blocks; the core
    as `blocks` so the trainer finds the looped layers by their blocks.<index> prefix."""
    torch.manual_seed(seed)
    cfg = arch.core_config()
    m = ByteHNet(HNetConfig(core=cfg, seq_bytes=512, d_enc=arch.d_enc, enc_layers=arch.enc_layers,
                            dec_layers=arch.dec_layers, enc_heads=arch.enc_heads, enc_window=arch.enc_window,
                            enc_quant="ternary", ratio=arch.ratio, ratio_weight=arch.ratio_weight,
                            ratio_loss="convex"))
    m.blocks = m.core
    del m.core
    for name in ("rope_e", "rope_c"):               # positions come from HNetTrainer._rope (any length)
        delattr(m, name)
    m.cfg, m.lm_head = cfg, None
    return m


# ---- the moving average over chunks: tiled linear-memory scan with an exact reverse-scan gradient ---------------
class _EMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, p):
        y = _carry(z * p[..., None], 1 - p)
        ctx.save_for_backward(z, p, y)
        return y

    @staticmethod
    def backward(ctx, grad):
        z, p, y = ctx.saved_tensors
        r = F.pad(1 - p[:, 1:], (0, 1))
        adj = _carry(grad.flip(1), r.flip(1)).flip(1)
        return adj * p[..., None], (adj * (z - F.pad(y[:, :-1], (0, 0, 1, 0)))).sum(-1)


scan = _EMA.apply


def _carry(z, decay, tile=64):
    """y_i = z_i + decay_i * y_(i-1): triangular products inside tiles of 64, a parallel scan across tiles."""
    b, n, d = z.shape
    pad = (-n) % tile
    r = F.pad(decay, (0, pad)).reshape(b, -1, tile)
    v = F.pad(z, (0, 0, 0, pad)).reshape(b, -1, tile, d)
    log = r.clamp_min(1e-30).log().cumsum(-1)
    resets = (r == 0).int().cumsum(-1)
    same = resets.unsqueeze(-1) == resets.unsqueeze(-2)
    w = (log.unsqueeze(-1) - log.unsqueeze(-2)).clamp_max(0).exp().tril()
    local = (w * same) @ v
    prefix = r.cumprod(-1)
    u, g = local[:, :, -1], prefix[:, :, -1, None]
    stride = 1
    while stride < u.shape[1]:
        u = torch.cat((u[:, :stride], u[:, stride:] + g[:, stride:] * u[:, :-stride]), 1)
        g = torch.cat((g[:, :stride], g[:, stride:] * g[:, :-stride]), 1)
        stride *= 2
    carry = F.pad(u[:, :-1], (0, 0, 1, 0))
    return (local + prefix[..., None] * carry[:, :, None]).flatten(1, 2)[:, :n]


# ---- attention with document isolation -----------------------------------------------------------------------------
_FLEX_BWD = os.environ.get("TBT_FLEX_BWD", "1") != "0"
_FLEX_BWD_OPTS = (("BLOCK_M1", 32), ("BLOCK_N1", 64), ("BLOCK_M2", 64), ("BLOCK_N2", 32))


def _attention(seg, window, gqa):
    """Causal attention restricted to equal segment ids (and to the last `window` positions when window > 0).
    seg: [B, T] int. Returns f(q, k, v) for lean._block_forward's `attention` hook (replayed in backward)."""
    bsz, t = seg.shape
    if seg.is_cuda:
        from .model import _flex
        ops = _flex()

        def mask(b, h, q, k):
            ok = (q >= k) & (seg[b, q] == seg[b, k])
            return ok & (q - k < window) if window else ok
        bm = ops["mask"](mask, bsz, None, t, t, device=seg.device)
        if gqa and _FLEX_BWD:    # the core's grouped heads: a backward tiling 9% faster on an RTX 5060 Ti (same math)
            return partial(ops["fn"], block_mask=bm, enable_gqa=gqa, kernel_options=dict(_FLEX_BWD_OPTS))
        return partial(ops["fn"], block_mask=bm, enable_gqa=gqa)
    pos = torch.arange(t, device=seg.device)
    m = (pos[:, None] >= pos[None, :]) & (seg[:, :, None] == seg[:, None, :])
    if window:
        m = m & (pos[:, None] - pos[None, :] < window)
    m = m[:, None]

    def dense(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=gqa)
    return dense


def chunk_bound(t, n_docs, cap=48):
    """The most chunks a row of t bytes holding n_docs documents (padding counts as one) can send to the core under
    the boundary budget: each document of L bytes keeps at most min(L, 1 + floor(cap * (L - 1) / 128)), and the
    sum over documents is largest with n_docs - 1 one-byte documents and one long one (worst_case_docs)."""
    n_docs = max(1, min(int(n_docs), int(t)))
    return min(int(t), n_docs + (int(cap) * (int(t) - n_docs)) // 128)


def worst_case_docs(b, t, n_docs, device="cpu"):
    """Document ids [b, t] (int32) of the layout that reaches chunk_bound(t, n_docs) when every byte is a candidate
    (force_boundaries): n_docs - 1 one-byte documents, then one document for the rest of the row."""
    n_docs = max(1, min(int(n_docs), int(t)))
    pos = torch.arange(t, device=device)
    return torch.clamp(pos, max=n_docs - 1).to(torch.int32).expand(b, t).contiguous()


def _budget(raw, starts, cap):
    """Greedy causal admission of candidate boundaries, per document: a candidate at offset j is kept while the
    document has kept fewer than A(j) = 1 + floor(cap * j / 128) so far. With C(t) the document's candidates up to t,
    the kept count is K(t) = min(K(t - 1) + c_t, A(t)) = C(t) + min(0, min over s <= t of A(s) - C(s)): a cumulative
    minimum, reset at every document start. A document's first byte (a candidate with A(0) = 1) is always kept."""
    b, t = raw.shape
    pos = torch.arange(t, device=raw.device).expand(b, t)
    seg = starts.long().cumsum(1)                                     # 1, 2, ... per document in the row
    first = torch.cummax(torch.where(starts, pos, torch.zeros_like(pos)), 1).values
    c = raw.long()
    cs = c.cumsum(1)
    before = torch.cummax(torch.where(starts, cs - c, torch.zeros_like(cs)), 1).values
    cdoc = cs - before                                                # candidates of this document up to t
    allow = 1 + (int(cap) * (pos - first)) // 128
    big = 4 * (t + 1) * (1 + int(cap) // 128)                         # earlier documents never win the minimum
    m = torch.cummin(allow - cdoc - big * seg, 1).values + big * seg
    k = cdoc + m.clamp_max(0)
    k_prev = torch.where(starts, torch.zeros_like(k), F.pad(k[:, :-1], (1, 0)))
    return raw & (k > k_prev)


class HNetTrainer(RealTrainer):
    """RealTrainer for a build_model() H-Net. Inputs are Packed(bytes, docs) rows; targets [B, T] bytes (-100 for
    padding). Set boundary_cap (kept boundaries per 128 bytes of a document, see chunk_bound) and force_boundaries
    (fit check) as attributes. save / load / export round-trip the trainer (see `load` and `load_export`)."""
    extra_fp = frozenset(("wq.weight", "wk.weight", "up.weight", "down.weight", "res.weight"))

    def __init__(self, model, arch: HNetArch, **kw):
        super().__init__(model, **kw)
        self.arch = arch
        self.boundary_cap = 48
        self.force_boundaries = False
        self.compiled = False
        # Activation recompute (exact: the same forward runs again in backward). "loop": the second and later
        # passes of looped blocks keep only their input; "all": every core and byte block (long contexts);
        # "none": everything kept.
        self.recompute = "loop"
        self.route_stats = None
        self.core_chunks = 0
        self._ropes = {}
        self.aux = None

    # -- pieces ------------------------------------------------------------------------------------------------------
    def _layer(self, m, x, pre=None, recipe=None):
        tern, scale = self._ternary_source(m)
        cb = partial(self._on_weight_grad, m)
        cb.dw_sink = partial(self._weight_grad_sink, m)
        return lean.lean_layer(m, x, tern=tern, scale=scale, on_weight_grad=cb, pack=self.pack,
                               pre=pre, fast=self.compiled, recipe=recipe)

    def _rope(self, kind, n):
        a = self.arch
        hd = a.d_enc // a.enc_heads if kind == "bytes" else a.d_model // a.n_heads
        theta = a.rope_theta_bytes if kind == "bytes" else a.rope_theta_core
        have = self._ropes.get(kind)
        if have is None or have[0].shape[0] < n:
            size = 1 << max(10, math.ceil(math.log2(max(n, 1))))
            self._ropes[kind] = _rope_cache(size, hd, theta, self.device)
            have = self._ropes[kind]
        return have[0][:n], have[1][:n]

    def _byte_attention(self, docs):
        return _attention(docs, self.arch.enc_window, False)

    def _core(self, z, seg):
        """z [1, N, d] (N a multiple of 256, an isolated tail after the real chunks), seg [1, N] segment ids."""
        cfg = self.cfg
        c, s = self._rope("core", z.shape[1])
        gqa = cfg.kv_heads != cfg.n_heads
        kinds, seen = {}, set()
        for i in cfg.block_order():
            w = cfg.block_window(i)
            if w not in kinds:
                kinds[w] = _attention(seg, w, gqa)
            again = i in seen
            seen.add(i)

            def run(v, blk=self.model.blocks[i], bi=i, att=kinds[w]):
                return lean._block_forward(blk, v, c, s, self._layer, True, self.compiled, bi, attention=att)
            z = self._maybe_recompute(run, z, self.recompute == "all" or (self.recompute == "loop" and again))
        return z

    def _maybe_recompute(self, run, x, on):
        if on and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(run, x, use_reentrant=False)
        return run(x)

    def _byte_block(self, layer, h, ce, se, battn):
        def run(v):
            return lean._block_forward(layer, v, ce, se, self._layer, True, self.compiled, attention=battn)
        return self._maybe_recompute(run, h, self.recompute == "all")

    def hidden(self, x: Packed, valid=None):
        """valid: [B, T] bool, the positions with a target (default: all). The router's ratio loss and route_stats
        cover only those, so the contents of padding change neither."""
        m, a = self.model, self.arch
        xb, docs = x.bytes, x.docs
        b, t = xb.shape
        starts = torch.ones_like(docs, dtype=torch.bool)
        starts[:, 1:] = docs[:, 1:] != docs[:, :-1]
        battn = self._byte_attention(docs)
        ce, se = self._rope("bytes", t)
        h = m.embed(xb)
        for layer in m.enc:
            h = self._byte_block(layer, h, ce, se, battn)
        p = m.route(h)
        p = torch.where(starts, torch.ones_like(p), p)        # a document's first byte starts a chunk: p = 1
        raw = p >= 0.5
        if self.force_boundaries:
            raw = torch.ones_like(raw)
        raw = raw | starts                                            # p = 1 there already; made explicit
        keep = _budget(raw, starts, self.boundary_cap)                # causal, per document (see chunk_bound)
        ids = keep.flatten().nonzero().flatten()
        n = ids.numel()
        self.core_chunks = n                                          # what the core runs on (padding included)
        v = torch.ones_like(raw) if valid is None else valid.to(device=raw.device, dtype=torch.bool)
        sat = (((p < 0.05) | (p > 0.95)) & v).sum()
        # over positions with a target: kept, rejected by the budget, saturated (p < 0.05 or > 0.95), bytes
        self.route_stats = torch.stack(((keep & v).sum(), (raw & ~keep & v).sum(), sat, v.sum())).detach()
        seg = (docs.long() + torch.arange(b, device=xb.device)[:, None] * (t + 1)).flatten()[ids]
        tail = 256 - n % 256
        seg = F.pad(seg, (0, tail), value=-1)[None]
        with torch.autocast(xb.device.type, enabled=False):
            z = m.up(h.float().flatten(0, 1)[ids])
        z = self._core(F.pad(z, (0, 0, 0, tail))[None], seg)
        z = m.core_norm(z[0, :n])
        with torch.autocast(xb.device.type, enabled=False):
            ema = scan(z.float()[None], p.flatten()[ids][None])[0]    # resets at p = 1: every document start
            ci = keep.flatten().long().cumsum(0) - 1
            conf = torch.where(keep, p, 1 - p)
            u = ema[ci].view(b, t, -1) * (conf + (1 - conf).detach())[..., None]
            y = m.down(u) + m.res(h.float())
            w = v.float()
            nv = w.sum().clamp_min(1)
            f = (raw.float() * w).sum() / nv
            fs = (torch.sigmoid((p - .5) / .05) * w).sum() / nv
            pm = (p * w).sum() / nv
            self.aux = m.h.ratio_weight * 10 * ((f + fs - fs.detach() - 1 / m.h.ratio) ** 2
                                                + (pm - 1 / m.h.ratio) ** 2)
        for layer in m.dec:
            y = self._byte_block(layer, y, ce, se, battn)
        return y

    def _forward(self, x, y, reduction="mean"):
        self._de, self._de_scale, self._de_summed = None, None, False
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            h = self.hidden(x, valid=y != -100)
            norm = self.model.norm
            h = lean.lean_rmsnorm(h, norm.weight, norm.eps, fast=self.compiled,
                                  out_dtype=torch.bfloat16 if self.amp else None)
            loss = lean.chunked_ce(h, self.model.embed.weight, y, self.chunk,
                                   on_embed_grad=self._take_head_grad if torch.is_grad_enabled() else None,
                                   fast=self.compiled, reduction=reduction)
        if self.aux is not None and torch.is_grad_enabled():
            loss = loss + self.aux * ((y != -100).sum() if reduction == "sum" else 1)
        return loss

    @torch.no_grad()
    def logits(self, x: Packed):
        """Next-byte logits [B, T, 256] (evaluation and sampling)."""
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            h = self.hidden(x)
            norm = self.model.norm
            h = lean.lean_rmsnorm(h, norm.weight, norm.eps, fast=self.compiled,
                                  out_dtype=torch.bfloat16 if self.amp else None)
            return F.linear(h, self.model.embed.weight.to(h.dtype)).float()

    # -- checkpoints and export -----------------------------------------------------------------------------------------
    def state_dict(self):
        """RealTrainer's checkpoint dict (format tbt-real-v1, the layout a pretraining run's "trainer" entry holds),
        plus "hnet": the architecture and the boundary budget, so that `load` can rebuild the trainer alone."""
        sd = super().state_dict()
        sd["hnet"] = {"arch": self.arch.to_dict(), "boundary_cap": int(self.boundary_cap), "recompute": self.recompute}
        return sd

    def load_state_dict(self, sd):
        """RealTrainer.load_state_dict; a dict with an "hnet" entry must be for this architecture, and its boundary
        budget and recompute mode are taken over. A dict without one (a pretraining run's "trainer") loads as before."""
        h = sd.get("hnet")
        if h is not None and HNetArch.from_dict(h["arch"]) != self.arch:
            raise ValueError("the checkpoint's H-Net architecture differs from this trainer's")
        super().load_state_dict(sd)
        if h is not None:
            self.boundary_cap, self.recompute = int(h["boundary_cap"]), h.get("recompute", self.recompute)

    @classmethod
    def load(cls, ckpt, device="cpu", arch=None, **override):
        """Rebuild an HNetTrainer from a checkpoint: a path or a loaded dict, either this trainer's own `save` /
        `state_dict` (which carries its architecture) or a pretraining run's checkpoint (format
        tbt-hnet-pretrain-v1: {"arch", "trainer", ...}, whose "trainer" is the same dict without it). `arch` (an
        HNetArch or its dict) is needed only for a bare trainer dict without one. `override`: as RealTrainer.load.
        No float model is built (see real._skeleton)."""
        if isinstance(ckpt, (str, bytes)) or hasattr(ckpt, "__fspath__"):
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        else:
            sd = ckpt
        if isinstance(sd, dict) and sd.get("format") == PRETRAIN_FORMAT:
            arch = arch if arch is not None else sd["arch"]
            sd = sd["trainer"]
        _check_format(sd)
        if arch is None:
            arch = (sd.get("hnet") or {}).get("arch")
        if arch is None:
            raise ValueError("this checkpoint does not record its H-Net architecture: pass arch=")
        arch = arch if isinstance(arch, HNetArch) else HNetArch.from_dict(arch)
        hyper = {**sd["hyper"], **override}
        seed = hyper.pop("seed")
        tr = cls(_skeleton(arch, "HNetTrainer.load"), arch, device=device, seed=seed, **hyper)
        tr.load_state_dict(sd)
        return tr

    @torch.no_grad()
    def packed_state_dict(self):
        """RealTrainer.packed_state_dict (2-bit codes and one scale per ternary matrix, the embedding in fp16, norm
        gains) plus every other parameter on AdamW by name: the router (wq, wk), the width projections (up, down),
        the residual projection (res) and the core's norm, in fp32."""
        sd = super().packed_state_dict()
        for n, prm, _ in self.small:
            sd.setdefault(n, prm.detach().float().cpu().clone())
        return sd

    def export(self, path, meta=None):
        """The inference file (format tbt-hnet-export-v1, as a pretraining run's export writes it): {"format",
        "arch", "model": packed_state_dict(), "hnet": the boundary budget, "meta"}. Read back with load_export."""
        torch.save({"format": EXPORT_FORMAT, "arch": self.arch.to_dict(), "model": self.packed_state_dict(),
                    "hnet": {"boundary_cap": int(self.boundary_cap)}, "meta": meta}, path)


def _skeleton(arch, who):
    """The H-Net a checkpoint or an export is loaded into, without a float model (see real._skeleton)."""
    with torch.random.fork_rng(devices=[]):          # build_model seeds the global generator; leave it alone
        with torch.device("meta"):
            model = build_model(arch)
    return _fill_skeleton(model, who)


class _ExportedHNet(HNetTrainer):
    """An HNetTrainer around an export's weights: logits only. Each layer reads the exported ternary matrix and
    scale (the trainer's packed states are placeholders: about 2 bytes per weight that nothing reads)."""

    def _ternary_source(self, m):
        return self._exported[m]

    def step(self, *a, **k):
        raise RuntimeError("an H-Net export holds no training state: load the training checkpoint to train")


def load_export(path, device="cpu", **kw):
    """An export written by HNetTrainer.export (format tbt-hnet-export-v1) -> an object whose `logits(Packed)` gives
    the exported model's next-byte logits. Read with weights_only=True. `kw` go to the trainer (amp, chunk).
    There is no packed-inference runtime for the H-Net yet: this rebuilds a trainer around the exported weights."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != EXPORT_FORMAT:
        raise ValueError(f"{path}: not an H-Net export (format {ck.get('format')!r})")
    arch, sd = HNetArch.from_dict(ck["arch"]), ck["model"]
    tr = _ExportedHNet(_skeleton(arch, "load_export"), arch, device=device, **kw)
    with torch.no_grad():
        tr._exported = {}
        for e in tr.layers:
            tern = unpack_ternary(sd[e.prefix + ".packed"], e.module.in_features).to(tr.device)
            tr._exported[e.module] = (tern, sd[e.prefix + ".w_scale"].to(tr.device))
        tr.emb.w.copy_(sd["embed.weight"].to(tr.emb.w.dtype))
        for n, prm, _ in tr.small:
            prm.copy_(sd[n])
    tr.boundary_cap = int(ck.get("hnet", {}).get("boundary_cap", tr.boundary_cap))
    tr.model.eval()
    return tr


def single_doc(xb):
    """Packed input for rows that each hold one document."""
    return Packed(xb, torch.zeros_like(xb, dtype=torch.int32))
