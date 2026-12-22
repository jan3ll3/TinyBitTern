"""Regression tests for tbt/lean.py (CPU, small tensors).

  * relu2_gate whose square ran in fp32 (CUDA bf16 autocast): the backward squares in fp32 too, so the gate and
    up gradients are autograd's bit for bit, both for relu2_gate and for the fused down layer (pre="relu2_gate").
    CPU autocast keeps pow in bf16, so the fp32 case is reached by stubbing the autocast probe.
  * the probe agrees with what relu(a).square() actually returns under the caller's autocast
  * weight_grad_sink: a sum of the wrong shape is refused; the sink also takes the gradient when the float latent is
    passed for ste_arith only (the callback, not the latent, gets the gradient); lean_forward refuses a sink without
    on_weight_grad
  * the fp32 relu2 input and the gate gradient are formed in place on fresh temporaries: the same bits as the
    out-of-place expressions, and _mul_into falls back to out-of-place when in place would change dtype or shape
"""
from __future__ import annotations

from functools import partial

import pytest
import torch
import torch.nn.functional as F

from tbt import lean
from tbt.model import Config, TernaryLM
from tbt.quant import BitLinear


def _bf(*shape):
    return torch.randn(*shape).to(torch.bfloat16)


def _ref_relu2_grads(g, u, d):
    """Autograd of relu(g)^2 * u with the square in fp32, as CUDA bf16 autocast runs it."""
    g_, u_ = g.clone().requires_grad_(), u.clone().requires_grad_()
    x = F.relu(g_).float().square() * u_
    x.backward(d)
    return x.detach(), g_.grad, u_.grad


def test_input_backward_fp32_square_is_autograd():
    torch.manual_seed(0)
    g, u, d = _bf(64, 256), _bf(64, 256), torch.randn(64, 256)
    _, rg, ru = _ref_relu2_grads(g, u, d)
    da, db = lean._input_backward(lean._RELU2_F32, g, u, d, True, True)
    assert da.dtype == g.dtype and db.dtype == u.dtype
    assert torch.equal(da, rg) and torch.equal(db, ru)


def test_relu2_gate_fp32_square(monkeypatch):
    monkeypatch.setattr(lean, "_autocast_squares_fp32", lambda a: a.dtype != torch.float32)
    torch.manual_seed(1)
    g, u, d = _bf(64, 256), _bf(64, 256), torch.randn(64, 256)
    x0, rg, ru = _ref_relu2_grads(g, u, d)
    g_, u_ = g.clone().requires_grad_(), u.clone().requires_grad_()
    x = lean.relu2_gate(g_, u_)
    assert x.dtype == torch.float32 and torch.equal(x.detach(), x0)
    x.backward(d)
    assert torch.equal(g_.grad, rg) and torch.equal(u_.grad, ru)


def test_fused_down_layer_fp32_square(monkeypatch):
    """The fused down layer recomputes its input in backward with autocast off: in fp32 when the forward formed it in
    fp32, so gradients match BitLinear on that fp32 input under bf16 autocast."""
    monkeypatch.setattr(lean, "_autocast_squares_fp32", lambda a: a.dtype != torch.float32)
    torch.manual_seed(2)
    m = BitLinear(256, 64, act_bits=4)
    with torch.no_grad():
        m.norm.weight.uniform_(0.5, 1.5)
    g, u = _bf(2, 16, 256), _bf(2, 16, 256)
    dy = torch.randn(2, 16, 64).to(torch.bfloat16)

    g0, u0 = g.clone().requires_grad_(), u.clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y0 = m(F.relu(g0).float().square() * u0)
    y0.backward(dy)
    ref = (g0.grad, u0.grad, m.norm.weight.grad.clone(), m.weight.grad.clone())
    m.zero_grad(set_to_none=True)

    g1, u1 = g.clone().requires_grad_(), u.clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y1 = lean.lean_layer(m, (g1, u1), pre="relu2_gate")
    assert torch.equal(y1, y0)
    y1.backward(dy)
    got = (g1.grad, u1.grad, m.norm.weight.grad, m.weight.grad)
    for name, a, b in zip(("gate", "up", "gain", "weight"), got, ref):
        assert a.dtype == b.dtype and torch.equal(a, b), name


def test_autocast_probe_matches_the_op():
    a = _bf(4, 8)
    for enabled in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            actual = F.relu(a).square().dtype == torch.float32
            assert lean._autocast_squares_fp32(a) == actual
            assert lean._relu2_pre(a) == (lean._RELU2_F32 if actual else "relu2_gate")


class _FakeSum:
    """Stands in for a GradAccumulator whose matmul add is available, and records the call."""

    def __init__(self, shape):
        self.shape, self.calls = tuple(shape), []

    def can_add_matmul(self, dy2, codes2, packed):
        return True

    def add_matmul(self, dy2, codes2, s1, packed, alpha=1.0):
        self.calls.append((dy2.shape, codes2.shape, s1.shape, packed))


def test_weight_grad_sink_refuses_wrong_shape():
    dy, codes, s = torch.randn(2, 3, 16), torch.zeros(2, 3, 128, dtype=torch.int8), torch.ones(2, 3, 1)
    cb = partial(lambda g: None)
    cb.dw_sink = lambda: _FakeSum((128, 16))                 # transposed
    with pytest.raises(ValueError, match="shape"):
        lean._weight_grad_sink(cb, dy, codes, s, False)
    cb.dw_sink = lambda: _FakeSum((16, 128))
    assert lean._weight_grad_sink(cb, dy, codes, s, False) is not None
    packed = torch.zeros(2, 3, 64, dtype=torch.uint8)
    assert lean._weight_grad_sink(cb, dy, packed, s, True) is not None
    cb.dw_sink = lambda: _FakeSum((16, 64))                  # the packed width, not the layer's
    with pytest.raises(ValueError, match="shape"):
        lean._weight_grad_sink(cb, dy, packed, s, True)


def test_weight_grad_sink_with_ste_latent():
    """Without ternary_source the latent is passed for ste_arith only; the callback takes the gradient, so the sink
    may take it too: no [out, in] gradient is formed, the callback gets None, the latent gets nothing."""
    torch.manual_seed(3)
    m = BitLinear(128, 16, act_bits=4)
    acc, seen = _FakeSum((16, 128)), []
    cb = partial(seen.append)
    cb.dw_sink = lambda: acc
    x = torch.randn(2, 5, 128, requires_grad=True)
    lean.lean_layer(m, x, on_weight_grad=cb).sum().backward()
    assert seen == [None] and len(acc.calls) == 1 and m.weight.grad is None


def test_lean_forward_sink_needs_callback():
    cfg = Config(vocab_size=64, seq_len=16, d_model=32, n_layers=1, n_heads=4, ffn_dim=64)
    model = TernaryLM(cfg)
    idx = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="on_weight_grad"):
        lean.lean_forward(model, idx, idx, weight_grad_sink=lambda m: None)


def test_fp32_relu2_in_place_is_the_out_of_place_bits():
    torch.manual_seed(1)
    g, u, d = _bf(64, 256), _bf(64, 256), torch.randn(64, 256)
    assert torch.equal(lean._layer_input(lean._RELU2_F32, g, u), F.relu(g).float().square() * u)
    da, _ = lean._input_backward(lean._RELU2_F32, g, u, d, True, False)
    assert torch.equal(da, ((d * u) * (2 * F.relu(g))).to(g.dtype))
    db16 = d.to(torch.bfloat16)               # the bf16 path, all operands bf16
    da, _ = lean._input_backward("relu2_gate", g, u, db16, True, False)
    assert torch.equal(da, (db16 * u) * (2 * F.relu(g)))


def test_mul_into_falls_back_when_in_place_would_differ():
    t = _bf(4, 8)
    o = torch.randn(4, 8)                     # fp32: out of place promotes, in place would round to bf16
    r = lean._mul_into(t.clone(), o)
    assert r.dtype == torch.float32 and torch.equal(r, t * o)
    t1 = torch.randn(1, 8)                    # broadcasts to a larger shape: cannot be written into t1
    r = lean._mul_into(t1.clone(), o)
    assert r.shape == (4, 8) and torch.equal(r, t1 * o)
    tt = t.float()
    r = lean._mul_into(tt, t)                 # same dtype and shape: written in place
    assert r.data_ptr() == tt.data_ptr()
