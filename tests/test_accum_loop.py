"""0.1.2: gradient accumulation and looped blocks on the packed path (CPU, small models, well under 5 GB).

  * GradAccumulator: exact in 32 bits; unbiased in 16, 8 and 4 bits, with the measured error of each
  * Config.block_order: the order of a looped core, and old configs without the loop fields
  * a looped core: the float model's forward, the packed path's gradients against plain autograd (with and without
    block recomputation), one optimizer step per layer per update, eval and export
  * accumulation: accum micro-batches give the gradient of the whole batch (32 bits: to fp32 rounding, clip
    included), the low precisions stay close to it, a resumed run repeats the uninterrupted one, a model learns
  * the process's peak memory stays under 5 GB through every test of the module that ran (checked after the last)
"""
from __future__ import annotations

import copy
import os

import pytest
import torch
import torch.nn.functional as F

from tbt import lean
from tbt.accum import BITS, GradAccumulator, bytes_per_weight, workspace_bytes
from tbt.model import Config, TernaryLM
from tbt.quant import BitLinear, act_quant, apply_hadamard, ternary_quant
from tbt.real import RealTrainer, load_exported, process_memory

DEV = os.environ.get("TBT_TEST_DEVICE", "cpu")     # TBT_TEST_DEVICE=cuda runs the trainer tests on the GPU
if DEV != "cpu":                                    # ... as GPU tests: TBT_GPU_TESTS=1 TBT_TEST_DEVICE=cuda pytest -m gpu
    pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def peak_memory_under_5gb():
    """The process's peak memory (a high-water mark for its whole life) is read after the module's last test, so it
    covers every test of the module that ran, in whatever order or selection; on the GPU the device's peak too."""
    yield
    peak = process_memory()["peak"]
    print(f"process peak {peak / 2 ** 30:.2f} GiB")
    assert peak < 5 * 2 ** 30
    if DEV != "cpu":
        assert torch.cuda.max_memory_allocated(DEV) < 5 * 2 ** 30


def cfg_of(**kw):
    base = dict(vocab_size=256, seq_len=48, d_model=64, n_layers=4, n_heads=4, ffn_dim=128, act_bits=4)
    return Config(**{**base, **kw})


LOOP = dict(loop_start=1, loop_end=3, loop_iters=3)


def float_model(cfg, seed=0):
    torch.manual_seed(seed)
    m = TernaryLM(cfg)
    for _, p in m.named_parameters():                     # gains and biases away from 1 and 0
        if p.dim() == 1:
            p.data.add_(0.1 * torch.randn_like(p))
    return m


def batch(cfg, gen, b=8, t=40):
    x = torch.randint(0, cfg.vocab_size, (b, t), generator=gen)
    return x.to(DEV), ((x * 7 + 3) % cfg.vocab_size).to(DEV)   # a fixed function of the token: learnable


# ----------------------------------------------------------------------------------------------
# GradAccumulator
# ----------------------------------------------------------------------------------------------

def test_accumulator_fp32_is_the_sum():
    g = torch.Generator().manual_seed(0)
    parts = [torch.randn(37, 129, generator=g) for _ in range(5)]
    acc = GradAccumulator((37, 129), 32)
    for p in parts:
        acc.add(p, 0.25)
    want = sum(parts) * 0.25
    assert torch.allclose(acc.value(), want, rtol=1e-6, atol=1e-6)
    assert torch.allclose(acc.norm(), torch.linalg.vector_norm(want), rtol=1e-6)
    assert torch.allclose(acc.take(), want, rtol=1e-6, atol=1e-6) and acc.nbytes() == 0


@pytest.mark.parametrize("bits,rms_tol", [(16, 0.01), (8, 0.05), (4, 0.5)])
def test_accumulator_low_bits_unbiased(bits, rms_tol):
    """Eight adds of gradients of similar size. The relative RMS error of the sum stays under a bound for its
    precision, and its mean over many repetitions is near zero (stochastic rounding: no bias)."""
    g = torch.Generator().manual_seed(1)
    shape, reps, adds = (16, 256), 200, 8
    parts = [torch.randn(shape, generator=g) for _ in range(adds)]
    exact = sum(parts) / adds
    err_sum = torch.zeros(shape)
    rms = []
    for r in range(reps):
        acc = GradAccumulator(shape, bits, generator=torch.Generator().manual_seed(100 + r))
        for p in parts:
            acc.add(p, 1 / adds)
        e = acc.value() - exact
        err_sum += e
        rms.append((e.square().mean().sqrt() / exact.square().mean().sqrt()).item())
    mean_err = (err_sum / reps).abs().mean() / exact.abs().mean()
    print(f"{bits}-bit sum of {adds}: relative RMS error {sum(rms) / reps:.2e}, mean error over {reps} repetitions "
          f"{mean_err:.2e}, {GradAccumulator(shape, bits).__class__.__name__} {bytes_per_weight(bits):.3f} B/weight")
    assert sum(rms) / reps < rms_tol
    assert mean_err < max(sum(rms) / reps, 1e-3) * 0.2         # the bias is a small part of the noise
    acc.add(parts[0])
    assert abs(acc.nbytes() / acc.numel - bytes_per_weight(bits)) < 0.02


def test_accumulator_rejects_unknown_bits():
    with pytest.raises(ValueError):
        GradAccumulator((4, 4), 2)
    assert set(BITS) == {32, 16, 8, 4}


# ----------------------------------------------------------------------------------------------
# Config.block_order and the float model
# ----------------------------------------------------------------------------------------------

def test_block_order():
    assert cfg_of().block_order() == [0, 1, 2, 3]
    assert cfg_of(**LOOP).block_order() == [0, 1, 2, 1, 2, 1, 2, 3]
    assert cfg_of(**LOOP).block_uses() == {0: 1, 1: 3, 2: 3, 3: 1}
    assert cfg_of(loop_start=0, loop_end=4, loop_iters=2).block_order() == [0, 1, 2, 3] * 2
    with pytest.raises(ValueError):
        cfg_of(loop_start=2, loop_end=6, loop_iters=2).block_order()
    old = {k: v for k, v in cfg_of().to_dict().items() if not k.startswith("loop_")}   # a 0.1.1 config
    assert Config.from_dict(old).block_order() == [0, 1, 2, 3]


def test_looped_float_forward_is_the_chain():
    cfg = cfg_of(**LOOP)
    m = float_model(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        logits = m(x)[0]
        h = m.embed(x)
        cos, sin = m.rope_cos[:24], m.rope_sin[:24]
        for i in [0, 1, 2, 1, 2, 1, 2, 3]:
            h = m.blocks[i](h, cos, sin)
        want = F.linear(m.norm(h), m.embed.weight)
    assert torch.equal(logits, want)


# ----------------------------------------------------------------------------------------------
# The looped core on the packed path
# ----------------------------------------------------------------------------------------------

class CleanBitLinear(BitLinear):
    """Plain autograd, matmul operands exactly codes * scale (as in tests/scripts/test_real.py)."""

    def forward(self, x):
        x = self.norm(x)
        if self.use_hadamard:
            x = apply_hadamard(x, self.h)
        dtype = x.dtype
        xf = x.float()
        if self.act_bits < 16:
            xq, xs = act_quant(xf, self.act_bits)
            xf = (xq * xs).detach() + (xf - xf.detach())
        wf = self.weight.float()
        wq, ws = ternary_quant(wf)
        wf = (wq * ws).detach() + (wf - wf.detach())
        b = None if self.bias is None else self.bias.to(dtype)
        return F.linear(xf.to(dtype), wf.to(dtype), b)


def float_mirror(tr):
    """A float TernaryLM holding exactly the weights the packed states represent."""
    m = TernaryLM(Config.from_dict(tr.cfg.to_dict())).to(DEV)
    with torch.no_grad():
        for e in tr.layers:
            layer = m.get_submodule(e.prefix)
            layer.__class__ = CleanBitLinear
            layer.weight.copy_(e.state.latent())
            layer.norm.weight.copy_(e.module.norm.weight)
            if layer.bias is not None:
                layer.bias.copy_(e.module.bias)
        m.embed.weight.copy_(tr.emb.w.float())
        m.norm.weight.copy_(tr.model.norm.weight)
    return m.to(DEV).train()


@pytest.mark.parametrize("recompute", [False, True])
def test_looped_gradients_match_autograd(recompute):
    """The packed path's gradient of every parameter (a looped layer's uses summed) equals plain autograd on a
    float mirror, which shares the weights across the uses by construction."""
    cfg = cfg_of(**LOOP, bias=True)
    gen = torch.Generator().manual_seed(0)
    tr = RealTrainer(float_model(cfg), DEV, seed=7, amp=False, chunk=37)
    for _ in range(2):
        tr.step(*batch(cfg, gen), 2e-3, 0.1)
    x, y = batch(cfg, gen)
    ref = float_mirror(tr)
    loss_ref = ref(x, y)[1]
    loss_ref.backward()
    old = lean.configure()["recompute"]
    lean.configure(recompute=recompute)
    try:
        loss, grads = tr.gradients(x, y)
    finally:
        lean.configure(recompute=old)
    errs = {n: ((grads[n] - p.grad).abs().max() / p.grad.abs().max().clamp_min(1e-30)).item()
            for n, p in ref.named_parameters()}
    worst = max(errs, key=errs.get)
    print(f"recompute={recompute}: loss diff {abs(loss - loss_ref.item()):.1e}, worst gradient error {errs[worst]:.1e} "
          f"({worst})")
    assert abs(loss - loss_ref.item()) < 1e-5 and errs[worst] < 2e-5
    assert len(tr.cb_order) == len(set(tr.cb_order)) == len(tr.layers), "a looped layer was reported more than once"


@pytest.mark.parametrize("bits", [32, 4])
@pytest.mark.parametrize("recompute", [False, True])
def test_looped_layers_step_once_per_update(bits, recompute):
    cfg = cfg_of(**LOOP)
    gen = torch.Generator().manual_seed(0)
    tr = RealTrainer(float_model(cfg), DEV, seed=3, accum_bits=bits, clip_passes="two")
    assert {e.prefix.split(".")[1]: e.uses for e in tr.layers} == {"0": 1, "1": 3, "2": 3, "3": 1}
    old = lean.configure()["recompute"]
    lean.configure(recompute=recompute)
    try:
        for _ in range(3):
            out = tr.step(*batch(cfg, gen), 3e-3, 0.1)       # two passes: measure, then apply
            assert out["passes"] == 2 and torch.isfinite(torch.tensor(out["loss"]))
    finally:
        lean.configure(recompute=old)
    assert all(e.state.t == 3 for e in tr.layers), [e.state.t for e in tr.layers]
    assert tr._sums == {} and tr._uses_seen == {}
    assert tr.accum_bytes() == int(sum(e.state.numel for e in tr.layers if e.uses > 1) * bytes_per_weight(bits))


def test_looped_eval_export_and_more_iterations(tmp_path):
    cfg = cfg_of(**LOOP)
    gen = torch.Generator().manual_seed(0)
    tr = RealTrainer(float_model(cfg), DEV, seed=3)
    for _ in range(3):
        tr.step(*batch(cfg, gen), 3e-3, 0.1)
    path = tmp_path / "packed.pt"
    tr.export(path)
    x = batch(cfg, gen)[0][:2]
    diff, agree = tr.verify_export(path, x)
    assert diff == 0.0 and agree == 1.0
    model = load_exported(path, DEV)
    assert model.cfg.block_order() == [0, 1, 2, 1, 2, 1, 2, 3]
    with torch.no_grad():
        a = model(x)[0]
        model.cfg.loop_iters = 5                          # inference may run the core more times than training did
        b = model(x)[0]
    assert a.shape == b.shape and torch.isfinite(b).all() and not torch.equal(a, b)


# ----------------------------------------------------------------------------------------------
# Accumulation over micro-batches
# ----------------------------------------------------------------------------------------------

def _given(g, k):
    """The gradient a state's step applies: g times the prescale and the clip factor the trainer passes (fp32, one
    rounding per factor, as the step rounds them)."""
    out = (g.value() if hasattr(g, "bits") and hasattr(g, "take") else g).detach().float().clone()   # a sum (G7) or a tensor
    for key in ("prescale", "coef"):
        if k.get(key) is not None:
            out = out * k[key]
    return out


def capture_steps(tr):
    """Wrap every state's step to record the gradient it applies (clipped: the trainer's coef applied)."""
    seen = {}
    for e in tr.layers:
        def wrap(st, name, f=e.state.step):
            def step(g, *a, **k):
                seen[name] = _given(g, k)
                return f(g, *a, **k)
            st.step = step
        wrap(e.state, e.name)
    f_emb = tr.emb.step

    def emb_step(g, *a, **k):
        seen["embed.weight"] = _given(g, k)
        return f_emb(g, *a, **k)
    tr.emb.step = emb_step
    return seen


def twin(cfg, seed=5, **kw):
    base = float_model(cfg)
    return RealTrainer(copy.deepcopy(base), DEV, seed=seed, amp=False, **kw)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("clip", [1e9, 0.05])
def test_accum_fp32_equals_one_big_batch(loop, clip):
    """4 micro-batches of 4 against one batch of 16, from the same weights: the gradient each state steps from
    (clipped by the global norm when `clip` binds) agrees to fp32 rounding, and so do the loss and the norm."""
    cfg = cfg_of(**(LOOP if loop else {}))
    gen = torch.Generator().manual_seed(2)
    x, y = batch(cfg, gen, b=16)
    one = twin(cfg, grad_clip=clip, clip_passes="two")
    four = twin(cfg, grad_clip=clip, accum=4, accum_bits=32)
    s1, s4 = capture_steps(one), capture_steps(four)
    o1 = one.step(x, y, 2e-3, 0.1)
    o4 = four.step(x, y, 2e-3, 0.1)
    assert o4["micro_batches"] == 4 and o4["passes"] == 1
    assert abs(o1["loss"] - o4["loss"]) < 1e-5 and abs(o1["gnorm"] - o4["gnorm"]) / o1["gnorm"] < 1e-5
    assert o1["clipped"] == o4["clipped"] == (clip < 1)
    assert set(s1) == set(s4)
    worst = max(((s1[n] - s4[n]).abs().max() / s1[n].abs().max()).item() for n in s1)
    print(f"loop={loop}, clip={clip}: gnorm {o1['gnorm']:.4f} vs {o4['gnorm']:.4f}, worst gradient difference {worst:.1e}")
    assert worst < 2e-5
    for p1, p4 in zip(one.small, four.small):
        assert torch.allclose(p1[1], p4[1], rtol=1e-5, atol=1e-6)


def _rel(a, b):
    return {n: ((a[n] - b[n]).square().sum().sqrt() / b[n].square().sum().sqrt()).item() for n in b}


@pytest.mark.parametrize("bits,tol", [(16, 0.015), (8, 0.06), (4, 0.8)])
def test_accum_low_bits_close_to_fp32(bits, tol):
    """The error a low-precision sum adds to the gradient of one update (8 micro-batches of 2 sequences), with the
    sampling noise for scale: how far the exact gradient of another batch of the same size lies from this one's.
    Bounds are the measured errors with some room; they are not a claim that a precision is good enough.
    The error bound alone would let a trainer that scales the low-bit sum pass (half the gradient is 0.5 off), so the
    projection of each stepped gradient on the exact one must also be 1: an unbiased sum keeps it within 0.031 at 4
    bits (3 seeds), where an extra factor or a dropped micro-batch of the 8 moves it by about 1/8 or more."""
    cfg = cfg_of(**LOOP)
    gen = torch.Generator().manual_seed(2)
    x, y = batch(cfg, gen, b=16)
    x2, y2 = batch(cfg, gen, b=16)
    ref, low = twin(cfg, accum=8, accum_bits=32, clip_mode="none"), twin(cfg, accum=8, accum_bits=bits, clip_mode="none")
    other = twin(cfg, accum=8, accum_bits=32, clip_mode="none")
    sr, sl, so = capture_steps(ref), capture_steps(low), capture_steps(other)
    ref.step(x, y, 2e-3, 0.1)
    low.step(x, y, 2e-3, 0.1)
    other.step(x2, y2, 2e-3, 0.1)
    rel, noise = _rel(sl, sr), _rel(so, sr)
    worst = max(rel, key=rel.get)
    mean = lambda d: sum(d.values()) / len(d)  # noqa: E731
    print(f"{bits}-bit sums of 8 micro-batches: relative error of the stepped gradient, worst {rel[worst]:.2e} ({worst}), "
          f"mean {mean(rel):.2e}; another batch of the same size differs by {mean(noise):.2e} on average")
    assert rel[worst] < tol
    coef = {n: ((sl[n].double() * sr[n].double()).sum() / sr[n].double().square().sum()).item() for n in sr}
    off = max(coef, key=lambda n: abs(coef[n] - 1))
    assert abs(coef[off] - 1) < 0.06, f"{bits}-bit sum is scaled: projection on the exact gradient {coef[off]:.3f} ({off})"


def test_accum_resume_repeats_the_run(tmp_path):
    cfg = cfg_of(**LOOP)
    kw = dict(accum=2, accum_bits=8)
    gen = torch.Generator().manual_seed(4)
    data = [batch(cfg, gen) for _ in range(4)]
    a = RealTrainer(float_model(cfg), DEV, seed=9, **kw)
    for x, y in data[:2]:
        a.step(x, y, 2e-3, 0.1)
    a.save(tmp_path / "ck.pt")
    b = RealTrainer.load(str(tmp_path / "ck.pt"), device=DEV)
    assert b.accum == 2 and b.accum_bits == 8 and b.cfg.block_order() == cfg.block_order()
    for x, y in data[2:]:
        la = a.step(x, y, 2e-3, 0.1)["loss"]
        lb = b.step(x, y, 2e-3, 0.1)["loss"]
        assert la == lb
    for ea, eb in zip(a.layers, b.layers):
        assert torch.equal(ea.state.codes, eb.state.codes)


@pytest.mark.parametrize("bits", [32, 4])
def test_accum_and_loop_learn(bits):
    """A looped model trained with 4-bit (or fp32) gradient sums over 4 micro-batches learns the token map."""
    cfg = cfg_of(**LOOP, vocab_size=64)
    gen = torch.Generator().manual_seed(6)
    tr = RealTrainer(float_model(cfg), DEV, seed=11, accum=4, accum_bits=bits)
    losses = [tr.step(*batch(cfg, gen, b=16, t=32), 5e-3, 0.0)["loss"] for _ in range(60)]
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    print(f"{bits}-bit sums: loss {first:.3f} -> {last:.3f}")
    assert last < 0.6 * first


# ----------------------------------------------------------------------------------------------
# Regressions from the 0.1.2 review
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [8, 4])
def test_two_pass_clip_measures_what_it_applies(bits):
    """A looped model, no accumulation, the exact two-pass clip binding, low-bit loop sums: the norm the measure
    pass takes of each looped layer must be the norm of the gradient the apply pass steps with (before the clip
    factor). Both passes round their sums stochastically, so they must draw the same random numbers."""
    cfg = cfg_of(**LOOP)
    gen = torch.Generator().manual_seed(8)
    tr = RealTrainer(float_model(cfg), DEV, seed=3, accum_bits=bits, clip_passes="two", grad_clip=0.05, amp=False)
    seen = capture_steps(tr)
    for _ in range(2):
        out = tr.step(*batch(cfg, gen), 2e-3, 0.1)
        assert out["clipped"]
        plain = [e for e in tr.layers if e.uses == 1]
        coef = (torch.linalg.vector_norm(seen[plain[0].name]) / tr._norms[plain[0].slot]).item()
        for e in tr.layers:
            measured = tr._norms[e.slot].item()
            applied = torch.linalg.vector_norm(seen[e.name]).item() / coef
            assert abs(applied - measured) <= 1e-5 * measured, (e.name, e.uses, measured, applied)


def test_unequal_micro_batches_are_weighted_by_tokens():
    """Micro-batches of 8 and 2 sequences give the gradient of the 10 sequences as one batch (not 50/50)."""
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(9)
    x, y = batch(cfg, gen, b=10)
    one = twin(cfg, clip_mode="none")
    two = twin(cfg, clip_mode="none", accum=2)
    s1, s2 = capture_steps(one), capture_steps(two)
    o1 = one.step(x, y, 2e-3, 0.1)
    o2 = two.step([x[:8], x[8:]], [y[:8], y[8:]], 2e-3, 0.1)
    assert abs(o1["loss"] - o2["loss"]) < 1e-5
    worst = max(((s1[n] - s2[n]).abs().max() / s1[n].abs().max()).item() for n in s1)
    assert worst < 2e-5, worst


def test_micro_batches_from_an_iterator():
    """step() takes an iterator of (x, y) pairs, so the caller can build each micro-batch when it is needed."""
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(10)
    parts = [batch(cfg, gen, b=4) for _ in range(3)]
    a, b = twin(cfg, accum=3), twin(cfg, accum=3)
    sa, sb = capture_steps(a), capture_steps(b)
    oa = a.step([p[0] for p in parts], [p[1] for p in parts], 2e-3, 0.1)
    ob = b.step(iter(parts), None, 2e-3, 0.1)
    assert oa["loss"] == ob["loss"] and ob["micro_batches"] == 3
    assert all(torch.equal(sa[n], sb[n]) for n in sa)


@pytest.mark.parametrize("kw", [dict(loop_start=3, loop_end=1, loop_iters=3), dict(loop_start=1, loop_end=1, loop_iters=2),
                                dict(loop_start=2, loop_end=6, loop_iters=2), dict(loop_start=-1, loop_end=2, loop_iters=2),
                                dict(loop_iters=0), dict(loop_start=3, loop_end=1)])
def test_invalid_loop_configs_are_rejected(kw):
    with pytest.raises(ValueError):
        cfg_of(**kw)


def test_low_bit_add_workspace_is_bounded(run, tmp_path):
    """Adds work through the tensor in chunks: the extra memory beyond the gradient itself and the stored sum does
    not grow with the tensor (16M against 48M weights), for a contiguous and a transposed gradient. Measured as the
    process's peak private bytes, which on the CPU also holds freed chunks the heap keeps (up to about 40 MiB here
    on the first add); hence the allowance on top of workspace_bytes."""
    slack = 48
    script = tmp_path / "ws.py"
    script.write_text('''
import gc, sys, torch
from tbt.accum import GradAccumulator
from tbt.real import process_memory
bits, layout, mw = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
g = torch.randn(mw * 1024, 1024) if layout == "plain" else torch.randn(4096, mw * 256).t()   # .t(): not contiguous
gc.collect()
base = max(process_memory()["peak"], process_memory()["current"])   # g exists; the sum does not yet
acc = GradAccumulator(g.shape, bits)
for _ in range(4):
    acc.add(g, 0.5)
n_out = acc.norm()
peak = process_memory()["peak"]
print(f"RESULT {bits} {(peak - base - acc.nbytes()) / 2 ** 20:.1f} {acc.nbytes() / 2 ** 20:.1f}")
''')
    for bits in (32, 8, 4):
        for layout, row_len in (("plain", 0), ("transposed", 4096)):
            extras = []
            for mw in (16, 48):                                   # millions of weights; one fresh process each
                out = run([script, str(bits), layout, str(mw)])
                line = [l for l in out.splitlines() if l.startswith("RESULT")][0].split()
                extras.append(float(line[2]))
            bound = workspace_bytes(bits, row_len=row_len) / 2 ** 20
            print(f"{bits}-bit add, {layout}: peak grew {extras[0]:.1f} MiB (16M weights) and {extras[1]:.1f} MiB "
                  f"(48M) beyond the gradient and the stored sum; workspace_bytes {bound:.0f} MiB")
            # before the reviews, 16M weights: 594.5 MiB (8-bit, plain), 87.9 MiB (8-bit, transposed)
            assert max(extras) < bound + slack, extras
            assert extras[1] < extras[0] + 16, extras             # does not grow with the tensor


# ----------------------------------------------------------------------------------------------
# Regressions from the second review
# ----------------------------------------------------------------------------------------------

def test_fully_masked_micro_batch_contributes_nothing():
    """8 sequences whose first 4 have every target masked (-100): two micro-batches of 4 give the update one batch
    of 8 gives (the masked micro-batch adds no loss and no gradient, instead of a NaN)."""
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(12)
    x, y = batch(cfg, gen, b=8)
    y = y.clone()
    y[:4] = -100
    one, two = twin(cfg, clip_mode="none"), twin(cfg, clip_mode="none", accum=2)
    s1, s2 = capture_steps(one), capture_steps(two)
    o1 = one.step(x, y, 2e-3, 0.1)
    o2 = two.step(x, y, 2e-3, 0.1)
    assert abs(o1["loss"] - o2["loss"]) < 1e-5, (o1["loss"], o2["loss"])
    worst = max(((s1[n] - s2[n]).abs().max() / s1[n].abs().max()).item() for n in s1)
    assert worst < 2e-5, worst


def test_update_without_any_target_is_refused():
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(13)
    x, y = batch(cfg, gen, b=4)
    tr = twin(cfg, accum=2)
    before = [e.state.codes.clone() for e in tr.layers]
    with pytest.raises(ValueError, match="no target tokens"):
        tr.step(x, torch.full_like(y, -100), 2e-3, 0.1)
    assert all(torch.equal(b, e.state.codes) for b, e in zip(before, tr.layers)) and tr.steps_done == 0
    tr.step(x, y, 2e-3, 0.1)                                # and the trainer is usable afterwards
    assert tr.steps_done == 1


def test_micro_batch_count_must_match_accum():
    import itertools
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(14)
    p = batch(cfg, gen, b=4)
    tr = twin(cfg, accum=2)
    before = [e.state.codes.clone() for e in tr.layers]
    with pytest.raises(ValueError, match="2 micro-batches"):
        tr.step(iter([p]), None, 2e-3, 0.1)                 # an iterator that ends early
    with pytest.raises(ValueError, match="2 micro-batches"):
        tr.step([p[0]] * 3, [p[1]] * 3, 2e-3, 0.1)           # too many in a list
    assert all(torch.equal(b, e.state.codes) for b, e in zip(before, tr.layers)) and tr.steps_done == 0
    out = tr.step(itertools.repeat(p), None, 2e-3, 0.1)     # an endless iterator: exactly accum are taken
    assert out["micro_batches"] == 2


def test_workspace_estimate_covers_fp32():
    assert workspace_bytes(32) > 0 and workspace_bytes(8, row_len=4096) > workspace_bytes(8)


def test_tokens_seen_counts_every_update(tmp_path):
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(15)
    tr = twin(cfg, accum=2)
    tr.step(*batch(cfg, gen, b=4, t=40), 2e-3, 0.1)
    tr.step(*batch(cfg, gen, b=6, t=32), 2e-3, 0.1)
    assert tr.tokens_seen == 4 * 40 + 6 * 32
    tr.save(tmp_path / "ck.pt")
    tr2 = RealTrainer.load(str(tmp_path / "ck.pt"), device=DEV, accum=1)
    assert tr2.tokens_seen == tr.tokens_seen
    tr2.step(*batch(cfg, gen, b=2, t=40), 2e-3, 0.1)
    assert tr2.tokens_seen == 4 * 40 + 6 * 32 + 2 * 40


def test_one_pass_exact_clip_matches_two_passes():
    """G5a: an exact-clip step in one backward pass, holding each layer's gradient until the norm is known: one pass
    instead of two, and the two-pass result (loss, norm, weights) to the bit wherever two two-pass runs agree."""
    cfg = Config(vocab_size=97, seq_len=24, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, act_bits=4)
    gen = torch.Generator().manual_seed(0)
    data = [torch.randint(0, 97, (4, 24), generator=gen) for _ in range(4)]
    runs = {}
    for key, one in (("two", False), ("two again", False), ("one", True)):
        tr = RealTrainer(float_model(cfg), DEV, seed=5, grad_clip=0.05, one_pass_clip=one)   # auto: exact steps first
        outs = [tr.step(x.to(DEV), ((x * 7 + 3) % 97).to(DEV), 2e-3, 0.1) for x in data]
        runs[key] = (outs, {e.name: e.state.latent() for e in tr.layers})
    (two, w2), (one, w1), (_, w3) = runs["two"], runs["one"], runs["two again"]
    assert [o["passes"] for o in two] == [2] * 4 and [o["passes"] for o in one] == [1] * 4
    assert [o["clipped"] for o in two] == [o["clipped"] for o in one] == [True] * 4
    assert one[0]["gnorm"] == two[0]["gnorm"] and one[0]["loss"] == two[0]["loss"]
    # on CUDA two two-pass runs can differ (attention's backward is not deterministic): then within that spread
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    for n in w2:
        assert rel(w1[n], w2[n]) <= 3 * rel(w3[n], w2[n]), n
