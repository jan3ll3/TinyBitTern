"""Regressions from the 0.1.2 review of the packed trainer (tbt/real.py, tbt/accum.py). CPU, small models."""
from __future__ import annotations

import copy
import sys
import types

import numpy as np
import pytest
import torch

from tbt import real
from tbt.accum import GradAccumulator
from tbt.model import Config, TernaryLM
from tbt.real import RealTrainer, load_exported, process_memory

DEV = "cpu"


def cfg_of(**kw):
    base = dict(vocab_size=128, seq_len=32, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, act_bits=8)
    return Config(**{**base, **kw})


def float_model(cfg, seed=0):
    torch.manual_seed(seed)
    m = TernaryLM(cfg)
    for _, p in m.named_parameters():
        if p.dim() == 1:
            p.data.add_(0.1 * torch.randn_like(p))
    return m


def twin(cfg, seed=0, **kw):
    return RealTrainer(float_model(cfg, seed), DEV, seed=3, **kw)


def batch(cfg, gen, b=4, t=24):
    x = torch.randint(0, cfg.vocab_size, (b, t), generator=gen)
    return x, (x * 7 + 3) % cfg.vocab_size


def same_state(a, b):
    assert torch.equal(a.emb.w, b.emb.w)
    for ea, eb in zip(a.layers, b.layers):
        assert torch.equal(ea.state.codes, eb.state.codes) and torch.equal(ea.state.s, eb.state.s)
    for (_, pa, _), (_, pb, _) in zip(a.small, b.small):
        assert torch.equal(pa, pb)


# -- loading: no pickled code, settings, memory ------------------------------------------------------

_RAN = []


def _payload():
    _RAN.append(1)
    return {}


class _Evil:
    def __reduce__(self):
        return (_payload, ())


def test_load_exported_runs_no_pickled_code(tmp_path):
    tr = twin(cfg_of())
    tr.export(tmp_path / "packed.pt", meta={"note": "ok"})
    load_exported(tmp_path / "packed.pt")                      # a real export loads with weights_only=True
    torch.save({"format": "tbt-packed2-v1", "meta": _Evil()}, tmp_path / "evil.pt")
    with pytest.raises(Exception):
        load_exported(tmp_path / "evil.pt")
    torch.save({"format": "tbt-real-v1", "meta": _Evil()}, tmp_path / "evil_ck.pt")
    with pytest.raises(Exception):
        RealTrainer.load(str(tmp_path / "evil_ck.pt"))
    assert not _RAN


def test_checkpoint_with_train_real_extras_loads_weights_only(tmp_path):
    cfg = cfg_of()
    tr = twin(cfg)
    tr.step(*batch(cfg, torch.Generator().manual_seed(1)), 1e-3, 0.1)
    rng = np.random.default_rng(5)
    rng.random()
    tr.save(tmp_path / "ck.pt", step=1, val_loss=2.5, best=2.5, meta={"vocab_size": 128}, data_rng=rng.bit_generator.state)
    ck = torch.load(tmp_path / "ck.pt", map_location="cpu", weights_only=True)
    assert ck["data_rng"] == rng.bit_generator.state
    b = RealTrainer.load(str(tmp_path / "ck.pt"))
    same_state(tr, b)


def test_wrong_format_is_an_error_not_an_assert(tmp_path):
    torch.save({"format": "something-else"}, tmp_path / "x.pt")
    with pytest.raises(ValueError):
        load_exported(tmp_path / "x.pt")
    with pytest.raises(ValueError):
        RealTrainer.load(str(tmp_path / "x.pt"))


def test_load_keeps_clip_overrides():
    cfg = cfg_of()
    tr = twin(cfg, grad_clip=1.0, clip_passes="auto", clip_patience=100)
    tr.step(*batch(cfg, torch.Generator().manual_seed(2)), 1e-3, 0.1)
    tr.clip.patience = 400                                     # progress: doubled after a miss
    sd = tr.state_dict()
    a = RealTrainer.load(copy.deepcopy(sd), grad_clip=0.25, clip_passes="two", clip_patience=7, clip_mode="global",
                         clip_margin=0.5)
    assert (a.clip.clip, a.clip.passes, a.clip.patience, a.clip.patience0, a.clip.margin) == (0.25, "two", 7, 7, 0.5)
    assert a.hyper["grad_clip"] == 0.25 and a.hyper["clip_passes"] == "two"
    assert a.clip.steps == 1 and a.clip.exact_steps == 1        # the schedule's progress is the checkpoint's
    b = RealTrainer.load(copy.deepcopy(sd))                      # no override: everything as saved
    assert (b.clip.clip, b.clip.passes, b.clip.patience, b.clip.patience0) == (1.0, "auto", 400, 100)
    c = RealTrainer.load(copy.deepcopy(sd), clip_mode="none")
    assert c.clip.mode == "none" and not c.clip.two_pass()


# -- a refused step leaves nothing behind --------------------------------------------------------------

@pytest.mark.parametrize("accum", [1, 2])
def test_refused_step_leaves_no_gradients(monkeypatch, accum):
    cfg = cfg_of(loop_start=0, loop_end=2, loop_iters=2)
    x, y = batch(cfg, torch.Generator().manual_seed(3))
    kw = dict(clip_passes="two", accum=accum, accum_bits=8)
    tr, ref = twin(cfg, **kw), twin(cfg, **kw)
    monkeypatch.setattr(real, "GNORM_LIMIT", 0.0)
    with pytest.raises(FloatingPointError, match="nothing was updated"):
        tr.step(x, y, 1e-3, 0.1)
    assert tr._sums == {} and tr._de is None and all(p.grad is None for _, p, _ in tr.small)
    monkeypatch.setattr(real, "GNORM_LIMIT", 1e18)
    o1, o2 = tr.step(x, y, 1e-3, 0.1), ref.step(x, y, 1e-3, 0.1)
    assert o1["gnorm"] == o2["gnorm"] and o1["loss"] == o2["loss"]
    same_state(tr, ref)


# -- the two-pass clip, the head's gradient through the callback ----------------------------------------

@pytest.mark.parametrize("amp", [False, True])
def test_two_pass_clip_equals_held_gradients(amp):
    """The fused two-pass step (embedding sum formed once, in the measure pass) gives the bits of holding every
    gradient, clipping by clip_grad_norm_'s factor and stepping."""
    cfg = cfg_of()
    x, y = batch(cfg, torch.Generator().manual_seed(4))
    a = twin(cfg, clip_passes="two", grad_clip=0.05, amp=amp)
    b = twin(cfg, clip_passes="two", grad_clip=0.05, amp=amp)
    out = a.step(x, y, 1e-3, 0.1)
    assert out["clipped"] and a._de is None
    _, grads = b.gradients(x, y)
    norms = {n: torch.linalg.vector_norm(g) for n, g in grads.items()}
    total = torch.linalg.vector_norm(torch.stack([norms[n] for n in b.order]))
    assert total.item() == out["gnorm"]
    coef = (0.05 / (total + 1e-6)).clamp(max=1.0)
    for g in grads.values():
        g.mul_(coef)
    b.apply_gradients(grads, 1e-3, 0.1)
    same_state(a, b)


def test_head_gradient_is_not_stashed_in_the_loss_node():
    cfg = cfg_of()
    tr = twin(cfg)
    loss = tr._forward(*batch(cfg, torch.Generator().manual_seed(5)))
    assert loss.grad_fn.saved_tensors[1] is None and tr._de is not None and tr._de.shape == tr.emb.shape


# -- accumulation counts its clipped steps -------------------------------------------------------------

def test_accum_steps_are_counted_by_the_clip_schedule():
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(6)
    tr = twin(cfg, accum=2, grad_clip=1e-3)
    for _ in range(2):
        assert tr.step(*batch(cfg, gen), 1e-3, 0.1)["clipped"]
    c = tr.clip
    assert (c.steps, c.exact_steps, c.one_pass_exact_steps, c.two_pass_steps, c.clipped_steps, c.switches, c.missed) == (
        2, 2, 2, 0, 2, [], [])


# -- a looped core whose loop count changes between steps -------------------------------------------

def test_loop_iters_changed_between_steps():
    cfg = cfg_of(loop_start=0, loop_end=2, loop_iters=3)
    gen = torch.Generator().manual_seed(7)
    tr = twin(cfg)
    tr.cfg.loop_iters = 2
    tr.step(*batch(cfg, gen), 1e-3, 0.1)
    assert all(e.uses == 2 and e.state.t == 1 for e in tr.layers)  # every looped layer stepped once
    tr.cfg.loop_iters = 4
    tr.step(*batch(cfg, gen), 1e-3, 0.1)
    assert all(e.uses == 4 and e.state.t == 2 for e in tr.layers)


# -- eval: the packed layer's integer-exact matmul under autocast too --------------------------------------

@pytest.mark.parametrize("hadamard", [False, True])
def test_eval_layer_is_exact_under_autocast(hadamard):
    cfg = cfg_of(hadamard=hadamard, hadamard_layers="all")
    tr = twin(cfg)
    e = tr.layers[0]
    tern = e.state.ternary()
    x = torch.randn(3, 5, cfg.d_model, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        ref = tr._eval_layer(e.module, x, tern)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            amp = tr._eval_layer(e.module, x, tern)            # the rotation runs in bf16 here: codes may differ
    assert amp.dtype == ref.dtype and torch.isfinite(amp).all()
    if not hadamard:
        assert torch.equal(ref, amp)


# -- process_memory units ---------------------------------------------------------------------------------

@pytest.mark.parametrize("platform,scale", [("darwin", 1), ("linux", 1024)])
def test_process_memory_units(monkeypatch, platform, scale):
    fake = types.SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: types.SimpleNamespace(ru_maxrss=1000))
    monkeypatch.setitem(sys.modules, "resource", fake)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(real, "open", lambda *a, **k: (_ for _ in ()).throw(OSError("no /proc")), raising=False)
    assert process_memory() == {"current": 1000 * scale, "peak": 1000 * scale}


# -- GradAccumulator reads non-contiguous gradients without whole copies ----------------------------------

def test_fp32_add_of_another_rank_and_layout():
    g = torch.randn(64, 48, generator=torch.Generator().manual_seed(9)).t()   # [48, 64], not contiguous
    acc = GradAccumulator((48 * 64,), 32)
    acc.add(g, 0.5)
    acc.add(g)
    assert torch.equal(acc.value(), (g.reshape(-1) * 0.5 + g.reshape(-1)))


def test_low_bit_add_of_a_strided_vector():
    base = torch.randn(2 * 1000, generator=torch.Generator().manual_seed(10))
    g = base[::2]                                               # 1-d, not contiguous
    a = GradAccumulator((1000,), 8, generator=torch.Generator().manual_seed(0), chunk=256)
    b = GradAccumulator((1000,), 8, generator=torch.Generator().manual_seed(0), chunk=256)
    a.add(g)
    b.add(g.contiguous())
    assert torch.equal(a.value(), b.value())


# -- second review: eval through int8 codes, an error inside a step, load without a float model ----------

@pytest.mark.parametrize("act_bits", [8, 4])
def test_eval_matmul_runs_on_int8_codes_and_is_exact(monkeypatch, act_bits):
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(3, 5, 64, generator=gen)
    xq, _ = real.act_quant(x, act_bits)
    tern = torch.randint(-1, 2, (40, 64), generator=gen, dtype=torch.int8)
    ref = torch.nn.functional.linear(xq, tern.float())         # integer sums far below 2**24: exact in fp32
    monkeypatch.setattr(real, "_int_linear", lambda *a: pytest.fail("the fp32 path ran for int8-sized codes"))
    y = real._codes_matmul(xq, tern, act_bits)
    assert y.dtype == torch.float32 and torch.equal(y, ref)
    assert torch.equal(real._codes_matmul(xq.bfloat16(), tern, act_bits), ref)   # bf16 codes (autocast) too


def test_eval_matmul_keeps_fp32_for_16_bit_activations():
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(10))
    tern = torch.randint(-1, 2, (8, 64), generator=torch.Generator().manual_seed(11), dtype=torch.int8)
    assert torch.equal(real._codes_matmul(x, tern, 16), torch.nn.functional.linear(x, tern.float()))


@pytest.mark.parametrize("passes,accum", [("two", 1), ("one", 1), ("two", 2)])
def test_error_inside_a_step_drops_the_head_gradient(passes, accum):
    cfg = cfg_of(loop_start=0, loop_end=2, loop_iters=2)
    x, y = batch(cfg, torch.Generator().manual_seed(12))
    kw = dict(clip_passes=passes, accum=accum, accum_bits=8)
    tr, ref = twin(cfg, **kw), twin(cfg, **kw)
    seen = []

    def boom(idx, dx):                                         # the lookup's sink: the last node of backward
        seen.append(tr._de is not None)                        # the head's gradient is held at this point
        raise RuntimeError("simulated out of memory")

    tr._on_embed_grad = boom
    with pytest.raises(RuntimeError, match="simulated"):
        tr.step(x, y, 1e-3, 0.1)
    assert seen == [True]
    assert tr._de is None and tr._phase is None and tr._coef is None and not tr._de_summed
    assert tr._sums == {} and all(p.grad is None for _, p, _ in tr.small)
    if passes == "two":                                        # the error came before anything was applied
        del tr._on_embed_grad
        o1, o2 = tr.step(x, y, 1e-3, 0.1), ref.step(x, y, 1e-3, 0.1)
        assert o1["gnorm"] == o2["gnorm"] and o1["loss"] == o2["loss"]
        same_state(tr, ref)


@pytest.mark.parametrize("hadamard", [False, True])
def test_skeleton_holds_no_float_matrices(hadamard):
    cfg = cfg_of(hadamard=hadamard, hadamard_layers="all", bias=True)
    sk, fresh = real._skeleton(cfg), TernaryLM(cfg)
    lin = [m for m in sk.modules() if isinstance(m, real.BitLinear)]
    assert sk.embed.weight.is_meta and all(m.weight.is_meta for m in lin)
    names = {n for n, _ in fresh.named_parameters()}
    assert [n for n, _ in sk.named_parameters()] == [n for n, _ in fresh.named_parameters()]   # clip_grad_norm_ order
    for n, p in sk.named_parameters():
        assert n in names and p.is_meta == (p.dim() == 2)
    fb = dict(fresh.named_buffers())
    for n, b in sk.named_buffers():
        assert not b.is_meta and torch.equal(b, fb[n])         # rope tables and Hadamard matrices as built


@pytest.mark.parametrize("hadamard", [False, True])
def test_load_from_skeleton_resumes_exactly(tmp_path, hadamard):
    cfg = cfg_of(hadamard=hadamard, hadamard_layers="all", bias=True)
    gen = torch.Generator().manual_seed(13)
    tr = twin(cfg, clip_passes="two")
    tr.step(*batch(cfg, gen), 1e-3, 0.1)
    tr.save(tmp_path / "ck.pt")
    b = RealTrainer.load(str(tmp_path / "ck.pt"))
    same_state(tr, b)
    x, y = batch(cfg, gen)
    o1, o2 = tr.step(x, y, 1e-3, 0.1), b.step(x, y, 1e-3, 0.1)
    assert o1["gnorm"] == o2["gnorm"] and o1["loss"] == o2["loss"]
    same_state(tr, b)
    assert torch.equal(tr.eval_forward(x), b.eval_forward(x))
