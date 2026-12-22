"""Small Llama-style decoder whose projections are all BitLinear.

Kept in full precision (standard for BitNet): token embeddings, the LM head
(tied to the embeddings by default), and RMSNorm gains. Everything else --
q/k/v/o and the FFN -- is ternary.

Each BitLinear normalizes its own input, so the attention output and the FFN
hidden state are normalized before o_proj / down_proj (BitNet's "subln").
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import BitLinear, PackedBitLinear, RMSNorm


@dataclass
class Config:
    vocab_size: int = 50304
    seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_dim: int = 1536
    quant: str = "ternary"   # "ternary" or "none" (full-precision baseline)
    act_bits: int = 8         # 8, 4, or 16 (= no activation quant)
    hadamard: bool = False    # rotate activations before quant (helps A4)
    hadamard_layers: str = "od"  # "od": o_proj+down_proj inputs (BitNet v2); "d": down_proj only; "all": every BitLinear
    bias: bool = False        # full-precision output bias on every BitLinear
    ffn_act: str = "relu2"    # gate activation: "relu2" (BitNet) or "silu" (SwiGLU; no hard zero, units cannot die)
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    # Looped blocks (0.1.2): blocks loop_start .. loop_end - 1 (the core) run loop_iters times in a row with the same
    # weights, between the blocks before them (the prelude) and the blocks after them (the coda). No loop is written
    # loop_start = loop_end = 0 (an empty core elsewhere is refused); loop_iters = 1 runs as the plain model.
    # Inference may run the core more or fewer times than training did.
    loop_start: int = 0
    loop_end: int = 0
    loop_iters: int = 1
    # Long context (0.1.2). n_kv_heads: key/value heads (0: = n_heads, multi-head attention; fewer:
    # grouped-query attention, each kv head shared by n_heads / n_kv_heads query heads, never materialised per query
    # head). window: causal sliding window in positions for every block not in global_blocks (0: every block attends
    # to all earlier positions). global_blocks: physical block indices that keep full causal attention when window
    # > 0, e.g. "0,6,12,18" or "0-3". rope_scale: linear position interpolation (positions / rope_scale), for
    # extending a trained context; rope_theta is the RoPE base. Defaults reproduce the earlier model exactly.
    n_kv_heads: int = 0
    window: int = 0
    global_blocks: str = ""
    rope_scale: float = 1.0

    def __post_init__(self):
        self.check_loop()
        self.check_attention()

    @property
    def kv_heads(self):
        return self.n_kv_heads or self.n_heads

    def check_attention(self):
        kv = self.kv_heads
        if kv < 1 or self.n_heads % kv:
            raise ValueError(f"n_kv_heads = {self.n_kv_heads} must divide n_heads = {self.n_heads}")
        if self.window < 0:
            raise ValueError(f"window must be >= 0, not {self.window}")
        if self.rope_scale <= 0:
            raise ValueError(f"rope_scale must be > 0, not {self.rope_scale}")
        bad = [i for i in self.global_set() if not 0 <= i < self.n_layers]
        if bad:
            raise ValueError(f"global_blocks {bad} are not blocks of a {self.n_layers}-block model")

    def global_set(self):
        out = set()
        for part in str(self.global_blocks or "").replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-")
                out.update(range(int(a), int(b) + 1))
            else:
                out.add(int(part))
        return out

    def block_window(self, i):
        """The causal window of physical block i in positions, or 0 for full causal attention."""
        return 0 if (not self.window or i in self.global_set()) else int(self.window)

    def check_loop(self):
        """Refuse a loop setting that would not run as written, instead of training a plain model by mistake.
        No loop: loop_iters = 1 and loop_start = loop_end = 0. A loop: 0 <= loop_start < loop_end <= n_layers and
        loop_iters >= 1 (inference may set loop_iters = 1 on a looped model to run its core once)."""
        n, s, e, k = self.n_layers, self.loop_start, self.loop_end, self.loop_iters
        if int(k) != k or k < 1:
            raise ValueError(f"loop_iters must be a whole number of at least 1, not {k}")
        for name, v in (("loop_start", s), ("loop_end", e)):
            if int(v) != v:
                raise ValueError(f"{name} must be a whole number, not {v}")
        # a whole float (2.0 from a hand-written config) would break the list arithmetic in block_order
        self.loop_start, self.loop_end, self.loop_iters = s, e, k = int(s), int(e), int(k)
        if (s, e) == (0, 0):
            if k > 1:
                raise ValueError(f"loop_iters = {k} but no looped blocks: set loop_start and loop_end")
            return
        if not (0 <= s < e <= n):
            raise ValueError(f"looped blocks loop_start = {s} .. loop_end - 1 = {e - 1} are not a non-empty range "
                             f"within the model's {n} blocks")

    def block_order(self):
        """Indices of the blocks in the order the forward pass runs them."""
        self.check_loop()                                    # loop_iters may have been changed for inference
        n, s, e, k = self.n_layers, self.loop_start, self.loop_end, self.loop_iters
        if (s, e) == (0, 0):
            return list(range(n))
        return list(range(s)) + list(range(s, e)) * k + list(range(e, n))

    def block_uses(self):
        """{block index: how many times one forward pass runs it}."""
        uses = {i: 0 for i in range(self.n_layers)}
        for i in self.block_order():
            uses[i] += 1
        return uses

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        # checkpoints from before hadamard_layers existed rotated every BitLinear
        d.setdefault("hadamard_layers", "all")
        return cls(**d)


def _rope_cache(seq_len, head_dim, theta, device, scale=1.0):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    if scale != 1.0:
        t = t / scale
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    # x: [B, H, T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).type_as(x)


_ROTATE_SITES = {"all": None, "od": {"o", "down"}, "d": {"down"}}


def _lin(cfg: Config, i, o, site, packed=False):
    """site is one of qkv / o / gate_up / down; hadamard_layers picks which sites rotate. packed builds the
    PackedBitLinear directly, with no fp32 latent weight to allocate and initialise."""
    sites = _ROTATE_SITES[cfg.hadamard_layers]
    had = cfg.hadamard and (sites is None or site in sites)
    if packed:
        return PackedBitLinear(i, o, act_bits=cfg.act_bits, hadamard=had, bias=cfg.bias)
    return BitLinear(i, o, act_bits=cfg.act_bits, hadamard=had, quant=cfg.quant, bias=cfg.bias)


_FLEX = {}


def _flex():
    if "fn" not in _FLEX:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        _FLEX["fn"] = torch.compile(flex_attention, dynamic=False)
        _FLEX["mask"] = create_block_mask
        _FLEX["masks"] = {}
    return _FLEX


def _block_mask(t, window, device):
    f = _flex()
    key = (t, window, str(device))
    m = f["masks"].get(key)
    if m is None:
        if window:
            def mod(b, h, qi, ki):
                return (qi >= ki) & (qi - ki < window)
        else:
            def mod(b, h, qi, ki):
                return qi >= ki
        m = f["masks"][key] = f["mask"](mod, None, None, t, t, device=device)
    return m


def attend(q, k, v, window=0):
    """Causal self-attention, q [B, H, T, D], k and v [B, KV, T, D] (KV divides H), each position attending to
    itself and the `window` - 1 positions before it (window 0: all earlier positions). Multi-head without a window
    is PyTorch's SDPA, as before. Grouped heads or a window: FlexAttention on CUDA for bf16 / fp16 and T >= 128
    (kv heads are shared, not repeated; the window skips the blocks it masks out), masked SDPA otherwise (CPU,
    fp32, short sequences: small tests)."""
    h, kv = q.shape[1], k.shape[1]
    if kv == h and not window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    t = q.shape[2]
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and t >= 128 and not _FLEX.get("off"):
        try:
            f = _flex()
            return f["fn"](q, k, v, block_mask=_block_mask(t, window, q.device), enable_gqa=kv != h)
        except Exception as e:  # noqa: BLE001  no FlexAttention here (old torch, no Triton): the masked fallback
            _FLEX["off"] = True
            import warnings
            warnings.warn(f"tbt.model.attend: FlexAttention unavailable ({str(e).splitlines()[0][:120]}); using "
                          "masked SDPA with repeated kv heads (memory grows with T^2 and heads)", stacklevel=2)
    i = torch.arange(t, device=q.device)
    mask = i[:, None] >= i[None, :]
    if window:
        mask &= (i[:, None] - i[None, :]) < window
    if kv != h:
        k, v = k.repeat_interleave(h // kv, 1), v.repeat_interleave(h // kv, 1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Attention(nn.Module):
    def __init__(self, cfg: Config, packed=False, window=0):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.window = window
        self.qkv = _lin(cfg, cfg.d_model, cfg.d_model + 2 * self.n_kv_heads * self.head_dim, "qkv", packed)
        self.o = _lin(cfg, cfg.d_model, cfg.d_model, "o", packed)

    def split(self, y):
        """The qkv output [B, T, C + 2 KV D] -> q [B, H, T, D], k and v [B, KV, T, D] (k, q not yet rotated)."""
        b, t, _ = y.shape
        kvw = self.n_kv_heads * self.head_dim
        q, k, v = y.split([y.shape[-1] - 2 * kvw, kvw, kvw], dim=-1)
        return (q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2),
                k.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2),
                v.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2))

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q, k, v = self.split(self.qkv(x))
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        y = attend(q, k, v, self.window)
        return self.o(y.transpose(1, 2).reshape(b, t, c))


class FFN(nn.Module):
    """Gated squared-ReLU FFN (BitNet b1.58 2B4T uses ReLU^2; it gives sparse,
    low-outlier activations that suit low-bit quantization)."""

    def __init__(self, cfg: Config, packed=False):
        super().__init__()
        self.ffn_dim = cfg.ffn_dim
        assert cfg.ffn_act in ("relu2", "silu"), cfg.ffn_act
        self.act = cfg.ffn_act
        self.gate_up = _lin(cfg, cfg.d_model, 2 * cfg.ffn_dim, "gate_up", packed)
        self.down = _lin(cfg, cfg.ffn_dim, cfg.d_model, "down", packed)

    def forward(self, x):
        g, u = self.gate_up(x).split(self.ffn_dim, dim=-1)
        g = F.relu(g).square() if self.act == "relu2" else F.silu(g)
        return self.down(g * u)


class Block(nn.Module):
    def __init__(self, cfg: Config, packed=False, window=0):
        super().__init__()
        self.attn = Attention(cfg, packed, window)
        self.ffn = FFN(cfg, packed)

    def forward(self, x, cos, sin):
        x = x + self.attn(x, cos, sin)
        return x + self.ffn(x)


class TernaryLM(nn.Module):
    def __init__(self, cfg: Config, packed=False):
        """packed=True builds the inference model with PackedBitLinear layers (see build_packed)."""
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg, packed, cfg.block_window(i)) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
        cos, sin = _rope_cache(cfg.seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta, "cpu", cfg.rope_scale)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def rope(self, t, offset=0):
        """cos, sin for positions offset .. offset + t - 1, extending the table past seq_len when needed (inference
        beyond the training length: the angles are those of the same formula, with rope_theta and rope_scale)."""
        if offset + t > self.rope_cos.shape[0]:
            n = max(offset + t, 2 * self.rope_cos.shape[0])
            cos, sin = _rope_cache(n, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta,
                                   self.rope_cos.device, self.cfg.rope_scale)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[offset:offset + t], self.rope_sin[offset:offset + t]

    def forward(self, idx, targets=None):
        t = idx.shape[1]
        x = self.embed(idx)
        cos, sin = self.rope(t)
        for i in self.cfg.block_order():
            x = self.blocks[i](x, cos, sin)
        x = self.norm(x)
        w = self.embed.weight if self.lm_head is None else self.lm_head.weight
        logits = F.linear(x, w)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    # -- helpers -------------------------------------------------------------

    def bitlinears(self):
        return [m for m in self.modules() if isinstance(m, (BitLinear, PackedBitLinear))]

    def set_act_bits(self, bits: int):
        for m in self.bitlinears():
            m.act_bits = bits
        self.cfg.act_bits = bits

    @torch.no_grad()
    def to_packed(self) -> "TernaryLM":
        """Swap every BitLinear for a PackedBitLinear in place. Drops latent weights."""
        assert self.cfg.quant == "ternary", "only ternary models can be packed"
        for parent in list(self.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, BitLinear):
                    setattr(parent, name, PackedBitLinear.from_bitlinear(child))
        return self

    def param_report(self):
        """Weight counts: ternary projections, embedding + head, and the other full-precision values (norm gains
        and biases). A quant="none" baseline has no ternary weights; its projections count as other_fp. The
        counts are the same before and after to_packed (a packed layer keeps its bias as a buffer)."""
        bls = self.bitlinears()
        tern = sum(m.out_features * m.in_features for m in bls) if self.cfg.quant == "ternary" else 0
        emb = self.embed.weight.numel() + (0 if self.lm_head is None else self.lm_head.weight.numel())
        other = sum(p.numel() for p in self.parameters()) - emb
        for m in bls:
            if isinstance(m, BitLinear) and m.quant == "ternary":
                other -= m.weight.numel()
            elif isinstance(m, PackedBitLinear) and m.bias is not None:
                other += m.bias.numel()
        return {"ternary": tern, "embed_head": emb, "other_fp": other}


@torch.no_grad()
def build_packed(cfg: Config, state_dict) -> TernaryLM:
    """Construct a packed-inference model directly from a packed state dict. The projections are built packed,
    so loading never allocates the fp32 latent weights (4 bytes per ternary weight)."""
    model = TernaryLM(cfg, packed=True)
    model.load_state_dict(state_dict)
    return model


PACKED_FORMAT = "tbt-packed2-v1"
HEADER_KEY = "tbt"                # .safetensors header: one JSON object {"format", "cfg", "meta"}, keys sorted
REMAP_KEY = "tokenizer.new2old"   # small-vocabulary table (new id -> GPT-2 id, -1 for <unk>) in a .safetensors file


def save_packed_safetensors(packed: dict, path, new2old=None) -> None:
    """Write a packed export (the dict in a ``packed.pt`` file) as one ``.safetensors`` file.

    The file holds the packed state dict and, as one JSON object in its header, the format name, the model config
    and the tokenizer metadata. The small-vocabulary table ``new2old`` is stored too, so the file is complete on its
    own; it is required when the metadata names the ``gpt2_remap`` tokenizer. The same input always gives the same
    bytes. Loading the file runs no pickled code. Needs the ``safetensors`` package.
    """
    from safetensors.torch import save_file
    if not str(packed.get("format", "")).startswith("tbt-packed2"):
        raise ValueError(f"not a packed export (format {packed.get('format')!r})")
    meta = dict(packed.get("meta") or {})
    if meta.get("tokenizer") == "gpt2_remap" and new2old is None:
        raise ValueError("the gpt2_remap tokenizer needs its new2old table (the file named by meta['remap'])")
    meta.pop("remap", None)            # a path into the dataset folder; the table itself goes into the file
    tensors = {k: v.detach().cpu().contiguous() for k, v in packed["model"].items()}
    if new2old is not None:
        tensors[REMAP_KEY] = torch.as_tensor(new2old).to(torch.int32).contiguous()
    header = json.dumps({"format": packed["format"], "cfg": packed["cfg"], "meta": meta}, sort_keys=True)
    save_file(tensors, str(path), metadata={HEADER_KEY: header})


@torch.no_grad()
def load_packed(path, device="cpu"):
    """Load a packed model from a ``.safetensors`` file or a ``packed.pt`` export, without running pickled code.

    Returns ``(model, cfg, meta)``: a packed inference ``TernaryLM`` in eval mode, its ``Config`` and the
    tokenizer metadata. When the file carries the small-vocabulary table, ``meta["new2old"]`` holds it as a
    list of ints.
    """
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            header = json.loads((f.metadata() or {}).get(HEADER_KEY, "{}"))
            if not str(header.get("format", "")).startswith("tbt-packed2"):
                raise ValueError(f"{path}: not a TinyBitTern packed model (no '{HEADER_KEY}' header with a packed format)")
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        fmt, cfg_d, meta = header["format"], header["cfg"], dict(header.get("meta") or {})
        if REMAP_KEY in tensors:
            meta["new2old"] = tensors.pop(REMAP_KEY).tolist()
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        fmt = str(ck.get("format", "")) if isinstance(ck, dict) else ""
        if not fmt.startswith("tbt-packed2"):
            raise ValueError(f"{path}: not a packed model (format {fmt!r})")
        cfg_d, meta, tensors = ck["cfg"], dict(ck.get("meta") or {}), ck["model"]
    cfg = Config.from_dict(cfg_d)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in tensors.items()}
    return build_packed(cfg, sd).to(device).eval(), cfg, meta
