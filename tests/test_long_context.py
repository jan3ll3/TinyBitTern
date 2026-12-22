"""Grouped-query attention, sliding windows, RoPE scaling and the preallocated cache (tbt.model, tbt.infer)."""
import pytest
import torch
import torch.nn.functional as F

from tbt.infer import KVCache, decode_step, prefill
from tbt.model import Config, TernaryLM, attend


def _cfg(**kw):
    base = dict(vocab_size=97, seq_len=64, d_model=64, n_layers=4, n_heads=4, quant="none", act_bits=16)
    base.update(kw)
    return Config(**base)


def test_defaults_are_the_earlier_model():
    c = Config.from_dict({k: v for k, v in Config().to_dict().items()
                          if k not in ("n_kv_heads", "window", "global_blocks", "rope_scale")})
    m = TernaryLM(_cfg())
    assert c.kv_heads == c.n_heads and c.window == 0 and c.rope_scale == 1.0
    assert m.blocks[0].attn.qkv.weight.shape == (3 * 64, 64)


def test_config_checks():
    with pytest.raises(ValueError):
        _cfg(n_kv_heads=3)
    with pytest.raises(ValueError):
        _cfg(window=8, global_blocks="7")
    assert _cfg(window=8, global_blocks="0,2-3").global_set() == {0, 2, 3}
    assert [_cfg(window=8, global_blocks="0").block_window(i) for i in range(4)] == [0, 8, 8, 8]


@pytest.mark.parametrize("kv,window", [(1, 0), (2, 0), (4, 5), (2, 5)])
def test_attend_equals_repeated_masked_reference(kv, window):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(2, 4, 19, 16, generator=g)
    k, v = torch.randn(2, kv, 19, 16, generator=g), torch.randn(2, kv, 19, 16, generator=g)
    i = torch.arange(19)
    mask = (i[:, None] >= i[None, :]) & (((i[:, None] - i[None, :]) < window) if window else True)
    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(4 // kv, 1), v.repeat_interleave(4 // kv, 1),
                                         attn_mask=mask)
    assert torch.allclose(attend(q, k, v, window), ref, atol=1e-6)


def test_no_future_leak_with_gqa_window_and_loop():
    m = TernaryLM(_cfg(n_kv_heads=2, window=6, global_blocks="3", loop_start=1, loop_end=3, loop_iters=2)).eval()
    x = torch.randint(0, 97, (1, 30))
    y = x.clone()
    y[0, 20:] = (y[0, 20:] + 1) % 97
    with torch.no_grad():
        a, b = m(x)[0], m(y)[0]
    assert torch.equal(a[:, :20], b[:, :20]) and not torch.equal(a[:, 20:], b[:, 20:])


def test_window_limits_reach():
    """A windowed model (no global block) cannot see further back than layers x window."""
    m = TernaryLM(_cfg(window=3, n_layers=2)).eval()
    x = torch.randint(0, 97, (1, 20))
    y = x.clone()
    y[0, 0] = (y[0, 0] + 1) % 97
    with torch.no_grad():
        a, b = m(x)[0], m(y)[0]
    assert not torch.equal(a[:, :5], b[:, :5])
    assert torch.equal(a[:, 2 * 2 + 1:], b[:, 2 * 2 + 1:])          # reach (window - 1) per layer: 4 positions


@pytest.mark.parametrize("kv_dtype,tol", [("fp32", 1e-4), ("int8", 5e-2)])
@pytest.mark.parametrize("chunk", [None, 7])
def test_cache_matches_full_forward(kv_dtype, tol, chunk):
    torch.manual_seed(0)
    m = TernaryLM(_cfg(n_kv_heads=2, window=6, global_blocks="0", loop_start=1, loop_end=3, loop_iters=2)).eval()
    x = torch.randint(0, 97, (2, 33))
    with torch.no_grad():
        full = m(x)[0]
    cache = KVCache(m, 2, 64, kv_dtype=kv_dtype)
    assert len(cache.entries) == len(m.cfg.block_order())            # one entry per pass of a looped block
    assert [e.cap for e in cache.entries][1] == 6                    # windowed: a ring of `window` slots
    got = [prefill(m, x[:, :20], cache, chunk=chunk)]
    for t in range(20, 33):
        got.append(decode_step(m, x[:, t], cache))
    got = torch.stack(got[:-1], 1)
    ref = full[:, 19:32]
    assert (got - ref).abs().max() / ref.abs().max() < tol


def test_rope_extends_past_seq_len_and_scale():
    m = TernaryLM(_cfg(seq_len=16))
    c, s = m.rope(8, 20)
    assert c.shape == (8, 8) and m.rope_cos.shape[0] >= 28
    m2 = TernaryLM(_cfg(seq_len=16, rope_scale=2.0))
    assert torch.allclose(m2.rope(1, 10)[0], m.rope(1, 5)[0])      # position 10 at scale 2 = position 5


def test_gqa_cache_is_smaller():
    m1, m2 = TernaryLM(_cfg()), TernaryLM(_cfg(n_kv_heads=1, window=8, global_blocks="0"))
    c1, c2 = KVCache(m1, 1, 64), KVCache(m2, 1, 64)
    assert c2.nbytes() < c1.nbytes() / 4
