"""Regression tests for the model, quantizer and simulated low-bit optimizer (CPU, tiny models).

  * LowBitAdamW: ECO feedback at lr = 0 stays finite; step() takes the optimizer closure
  * BitLinear eval under bf16 autocast matches the fp32 packed layer exactly, and compiles as one graph
  * Config: whole-float loop settings run, fractional ones are refused
  * build_packed builds packed layers directly (no fp32 latent weights) and matches to_packed
  * param_report: a quant="none" baseline has no ternary weights; packing does not change the counts
"""
from __future__ import annotations

import pytest
import torch

from tbt.lowbit_opt import LowBitAdamW
from tbt.model import Config, TernaryLM, build_packed
from tbt.quant import BitLinear, PackedBitLinear


def small_cfg(**kw):
    base = dict(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4, ffn_dim=64)
    return Config(**{**base, **kw})


@pytest.mark.parametrize("lat_round", ["eco", "eco_sr"])
def test_eco_lr_zero_stays_finite(lat_round):
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(64, 64) * 0.02)
    opt = LowBitAdamW([w], lr=0.0, lat_bits=8, lat_round=lat_round)
    for lr in (0.0, 0.0, 1e-3):
        opt.param_groups[0]["lr"] = lr
        w.grad = torch.randn_like(w)
        opt.step()
        assert torch.isfinite(opt.state[w]["m"]).all() and torch.isfinite(w).all()


def test_step_takes_closure():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(8, 8))
    opt = LowBitAdamW([w], lr=1e-2, lat_bits=8, lat_round="eco_sr")

    def closure():
        opt.zero_grad()
        loss = w.square().sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert torch.is_tensor(loss) and loss.item() > 0
    assert opt.step() is None


@pytest.mark.parametrize("act_bits", [8, 4])
def test_eval_under_autocast_matches_fp32_packed(act_bits):
    torch.manual_seed(0)
    m = BitLinear(512, 256, act_bits=act_bits)
    p = PackedBitLinear.from_bitlinear(m)
    x = torch.randn(4, 512)
    with torch.no_grad():
        ref = p(x)                                          # fp32 packed layer
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = m(x).float()
            yp = p(x).float()
    assert torch.equal(y, ref) and torch.equal(yp, ref)


@pytest.mark.parametrize("amp", [False, True])
def test_eval_compiles_without_graph_breaks(amp):
    """The autocast guard in the eval matmul must trace as one graph (train.py evaluates a compiled model)."""
    import torch._dynamo
    torch.manual_seed(0)
    m = BitLinear(64, 32, act_bits=8)
    p = PackedBitLinear.from_bitlinear(m)
    x = torch.randn(2, 64)
    for layer in (m, p):
        torch._dynamo.reset()
        f = torch.compile(layer, backend="eager", fullgraph=True)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            assert torch.equal(f(x).float(), layer(x).float())
    torch._dynamo.reset()


def test_loop_settings_whole_numbers():
    cfg = Config(n_layers=4, loop_start=1, loop_end=3, loop_iters=2.0)
    assert cfg.block_order() == [0, 1, 2, 1, 2, 3]
    assert isinstance(cfg.loop_iters, int)
    with pytest.raises(ValueError):
        Config(n_layers=4, loop_start=1, loop_end=3, loop_iters=2.5)
    with pytest.raises(ValueError):
        Config(n_layers=4, loop_start=1.5, loop_end=3, loop_iters=2)


@pytest.mark.parametrize("kw", [dict(), dict(bias=True, hadamard=True, hadamard_layers="od")])
def test_build_packed_matches_to_packed(kw):
    cfg = small_cfg(**kw)
    torch.manual_seed(0)
    ref = TernaryLM(cfg).to_packed().eval()
    built = build_packed(cfg, ref.state_dict()).eval()
    assert not any(isinstance(m, BitLinear) for m in built.modules())
    assert {n for n, p in built.named_parameters() if p.dim() > 1} == {"embed.weight"}
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    with torch.no_grad():
        assert torch.equal(built(idx)[0], ref(idx)[0])


def test_param_report():
    torch.manual_seed(0)
    base = TernaryLM(small_cfg(quant="none"))
    rep = base.param_report()
    assert rep["ternary"] == 0
    assert rep["embed_head"] + rep["other_fp"] == sum(p.numel() for p in base.parameters())

    m = TernaryLM(small_cfg(bias=True))
    before = m.param_report()
    assert before["ternary"] == sum(b.weight.numel() for b in m.bitlinears())
    assert m.to_packed().param_report() == before
