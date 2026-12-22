"""Numerical audit: target masking, non-finite inputs, the fp16 head's range, many gradient adds, drift over steps.
The CUDA cases carry the gpu marker."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from tbt.accum import GradAccumulator
from tbt.real import RealTrainer
from test_review_trainer import batch, cfg_of, float_model

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


def trainer(cfg, dev="cpu", **kw):
    return RealTrainer(float_model(cfg), dev, seed=3, **kw)


@pytest.mark.parametrize("accum", [1, 2])
def test_masked_targets_give_the_mean_over_valid_targets(accum):
    cfg = cfg_of()
    tr = trainer(cfg, amp=False, accum=accum, clip_passes="two")
    x, y = batch(cfg, torch.Generator().manual_seed(0))
    y = y.clone()
    y[:, ::3] = -100
    ref = F.cross_entropy(tr.eval_forward(x).float().flatten(0, 1), y.flatten(), ignore_index=-100).item()
    xx, yy = (x, y) if accum == 1 else (list(x.chunk(2)), list(y.chunk(2)))
    out = tr.step(xx, yy, 1e-3, 0.1)
    # the eval and training forwards round differently (1e-5); a wrong mask would be off by tens of percent
    assert math.isclose(out["loss"], ref, rel_tol=5e-5)
    assert math.isfinite(out["gnorm"])


def test_a_micro_batch_with_no_valid_target_adds_nothing():
    cfg = cfg_of()
    x, y = batch(cfg, torch.Generator().manual_seed(1))
    a, b = trainer(cfg, amp=False, accum=2), trainer(cfg, amp=False, accum=1)
    dead = torch.full_like(y[:2], -100)
    oa = a.step([x[:2], x[2:]], [dead, y[2:]], 1e-3, 0.1)
    ob = b.step(x[2:], y[2:], 1e-3, 0.1)
    assert math.isclose(oa["loss"], ob["loss"], rel_tol=1e-6) and math.isclose(oa["gnorm"], ob["gnorm"], rel_tol=1e-5)


def test_an_update_with_no_valid_target_is_refused_before_anything_changes():
    cfg = cfg_of()
    tr = trainer(cfg, amp=False, accum=2)
    x, y = batch(cfg, torch.Generator().manual_seed(2))
    codes = [e.state.codes.clone() for e in tr.layers]
    dead = torch.full_like(y, -100)
    with pytest.raises(ValueError):
        tr.step(list(x.chunk(2)), list(dead.chunk(2)), 1e-3, 0.1)
    assert all(torch.equal(c, e.state.codes) for c, e in zip(codes, tr.layers))


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_many_adds_stay_finite_and_unbiased(bits):
    """K = 64 adds (a long accumulation or a deeply looped layer): finite and no drift of the mean. Each add rounds
    the whole running sum again, so for independent gradients (the worst case: their sum grows only as sqrt(K)) the
    relative error grows as sqrt(K). Measured, K = 4 / 16 / 64: 8 bits 0.015 / 0.028 / 0.055; 4 bits 0.28 / 0.56 /
    1.2, where past about 16 adds the 4-bit sum is mostly rounding noise (see docs/limitations.md)."""
    g = torch.Generator().manual_seed(bits)
    acc = GradAccumulator((256, 384), bits=bits, seed=7)
    exact = torch.zeros(256, 384, dtype=torch.float64)
    for i in range(64):
        x = torch.randn(256, 384, generator=g) * (1 + (i % 5))
        acc.add(x)
        exact += x.double()
    v = acc.value().double()
    assert torch.isfinite(v).all()
    rel = ((v - exact).norm() / exact.norm()).item()
    assert rel < {16: 0.02, 8: 0.08, 4: 1.5}[bits]
    assert abs((v - exact).mean().item()) < 0.02 * exact.abs().mean().item()


def test_drift_over_steps():
    """200 steps on a learnable stream: scales finite, the loss falls, the share of zero weights stays sane."""
    cfg = cfg_of()
    tr = trainer(cfg, amp=False, clip_passes="auto")
    gen = torch.Generator().manual_seed(3)
    first = last = None
    for i in range(200):
        out = tr.step(*batch(cfg, gen), 3e-3, 0.1)
        first = out["loss"] if first is None else first
        last = out["loss"]
    assert last < 0.8 * first
    assert all(torch.isfinite(e.state.s).all() for e in tr.layers)
    z = tr.weight_stats()["zero_frac"]
    assert 0.05 < z < 0.8


@pytest.mark.gpu
@CUDA
def test_fp16_head_overflow_is_refused_not_trained_on():
    """The head runs in fp16 on CUDA (K5). Logits past fp16's range (65504) must stop the step with
    FloatingPointError, not train on inf: here the final norm's gain is raised until they do. On a two-pass step
    nothing was updated before the refusal."""
    cfg = cfg_of(vocab_size=256)
    tr = trainer(cfg, "cuda", clip_passes="two", one_pass_clip=False)
    with torch.no_grad():
        tr.model.norm.weight.fill_(1e5)
    x, y = batch(cfg, torch.Generator().manual_seed(4))
    codes = [e.state.codes.clone() for e in tr.layers]
    with pytest.raises(FloatingPointError):
        tr.step(x.cuda(), y.cuda(), 1e-3, 0.1)
    assert all(torch.equal(c, e.state.codes) for c, e in zip(codes, tr.layers))


@pytest.mark.gpu
@CUDA
def test_fp16_head_agrees_with_fp32_in_range():
    """In range, the fp16 head's loss is the fp32 head's to fp16 accuracy."""
    cfg = cfg_of(vocab_size=256)
    x, y = batch(cfg, torch.Generator().manual_seed(5))
    a = trainer(cfg, "cuda", amp=True).step(x.cuda(), y.cuda(), 1e-3, 0.1)
    b = trainer(cfg, "cuda", amp=False).step(x.cuda(), y.cuda(), 1e-3, 0.1)
    assert math.isclose(a["loss"], b["loss"], rel_tol=5e-3)
    assert math.isclose(a["gnorm"], b["gnorm"], rel_tol=5e-2)


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("bits", [8, 4])
def test_many_adds_in_the_kernels(bits):
    g = torch.Generator(device="cuda").manual_seed(bits)
    acc = GradAccumulator((512, 1536), bits=bits, device="cuda", seed=7)
    exact = torch.zeros(512, 1536, dtype=torch.float64, device="cuda")
    for i in range(64):
        x = torch.randn(512, 1536, generator=g, device="cuda") * (1 + (i % 5))
        acc.add(x)
        exact += x.double()
    v = acc.value().double()
    assert acc.kernels() and torch.isfinite(v).all()
    assert ((v - exact).norm() / exact.norm()).item() < {8: 0.08, 4: 1.5}[bits]
