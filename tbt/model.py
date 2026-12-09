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

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        # checkpoints from before hadamard_layers existed rotated every BitLinear
        d.setdefault("hadamard_layers", "all")
        return cls(**d)


def _rope_cache(seq_len, head_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    # x: [B, H, T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).type_as(x)


_ROTATE_SITES = {"all": None, "od": {"o", "down"}, "d": {"down"}}


def _lin(cfg: Config, i, o, site):
    """site is one of qkv / o / gate_up / down; hadamard_layers picks which sites rotate."""
    sites = _ROTATE_SITES[cfg.hadamard_layers]
    had = cfg.hadamard and (sites is None or site in sites)
    return BitLinear(i, o, act_bits=cfg.act_bits, hadamard=had, quant=cfg.quant, bias=cfg.bias)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = _lin(cfg, cfg.d_model, 3 * cfg.d_model, "qkv")
        self.o = _lin(cfg, cfg.d_model, cfg.d_model, "o")

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=-1)
        q, k, v = (z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(b, t, c))


class FFN(nn.Module):
    """Gated squared-ReLU FFN (BitNet b1.58 2B4T uses ReLU^2; it gives sparse,
    low-outlier activations that suit low-bit quantization)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.ffn_dim = cfg.ffn_dim
        assert cfg.ffn_act in ("relu2", "silu"), cfg.ffn_act
        self.act = cfg.ffn_act
        self.gate_up = _lin(cfg, cfg.d_model, 2 * cfg.ffn_dim, "gate_up")
        self.down = _lin(cfg, cfg.ffn_dim, cfg.d_model, "down")

    def forward(self, x):
        g, u = self.gate_up(x).split(self.ffn_dim, dim=-1)
        g = F.relu(g).square() if self.act == "relu2" else F.silu(g)
        return self.down(g * u)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn = Attention(cfg)
        self.ffn = FFN(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(x, cos, sin)
        return x + self.ffn(x)


class TernaryLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
        cos, sin = _rope_cache(cfg.seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta, "cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx, targets=None):
        t = idx.shape[1]
        x = self.embed(idx)
        cos, sin = self.rope_cos[:t], self.rope_sin[:t]
        for blk in self.blocks:
            x = blk(x, cos, sin)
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
        tern = sum(m.out_features * m.in_features for m in self.bitlinears())
        emb = self.embed.weight.numel() + (0 if self.lm_head is None else self.lm_head.weight.numel())
        other = sum(p.numel() for n, p in self.named_parameters()) - emb
        if isinstance(self.bitlinears()[0], BitLinear):
            other -= tern
        return {"ternary": tern, "embed_head": emb, "other_fp": other}


@torch.no_grad()
def build_packed(cfg: Config, state_dict) -> TernaryLM:
    """Construct a packed-inference model directly from a packed state dict."""
    model = TernaryLM(cfg)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, BitLinear):
                setattr(parent, name, PackedBitLinear(child.in_features, child.out_features,
                                                      cfg.act_bits, child.use_hadamard,
                                                      child.bias is not None))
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
