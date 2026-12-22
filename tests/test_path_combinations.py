"""The optimization paths together, on CUDA (GPU tests): integer forward, rebuild from codes, block recompute, one-
and two-pass exact clip, gradient sums at every precision with and without the fused kernels, looped blocks.

What each combination must give:
  * finite losses and updates, and exactly one optimizer step per physical matrix per training step (a looped
    layer's uses are summed first; a matrix updated before all its uses' backward would trip the codes check);
  * bit-identical results where the arithmetic is the same by design: rebuild on/off, block recompute on/off, one-
    or two-pass exact clip (fp32, where CUDA here is deterministic);
  * where the arithmetic differs by design (integer forward against the float matmul, low-bit sums, the PyTorch
    path's random numbers against the kernels'), results within a stated bound of the reference combination.
"""
from __future__ import annotations

import itertools

import pytest
import torch

import tbt.accum as A
import tbt.lean as L
from tbt.model import Config, TernaryLM
from tbt.real import RealTrainer
from tbt import tern_kernels as TK

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and TK.triton is not None), reason="CUDA + Triton")]
DEV = "cuda"


def _cfg(loop):
    kw = dict(loop_start=1, loop_end=3, loop_iters=3) if loop else {}
    return Config(vocab_size=97, seq_len=32, d_model=128, n_layers=4, n_heads=4, ffn_dim=384, act_bits=4, **kw)


def _data(n):
    g = torch.Generator().manual_seed(0)
    xs = [torch.randint(0, 97, (4, 32), generator=g) for _ in range(n)]
    return [(x.to(DEV), ((x * 7 + 3) % 97).to(DEV)) for x in xs]


def _run(loop, steps=3, *, int_mm=True, rebuild=True, recompute=False, fast=False, kernels=True, amp=False, **kw):
    """Train `steps` steps; returns (step outputs, latents after, per-step update counts per matrix)."""
    old = L.configure()
    old_k = A.KERNELS
    L.configure(int_mm=int_mm, rebuild=rebuild, recompute=recompute, fast=fast)
    A.KERNELS = kernels
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        tr = RealTrainer(TernaryLM(_cfg(loop)), DEV, seed=3, amp=amp, chunk=37, **kw)
        counts = []
        for e in tr.layers:
            def wrap(name, f=e.state.step):
                def step(*a, **k):
                    counts[-1][name] = counts[-1].get(name, 0) + 1
                    return f(*a, **k)
                return step
            e.state.step = wrap(e.name)
        outs = []
        for x, y in _data(steps):
            counts.append({})
            xx, yy = (x, y) if tr.accum == 1 else (list(x.chunk(tr.accum)), list(y.chunk(tr.accum)))
            outs.append(tr.step(xx, yy, 3e-3, 0.1))
        return outs, {e.name: e.state.latent() for e in tr.layers}, counts, tr
    finally:
        L.configure(**{k: old[k] for k in ("int_mm", "rebuild", "recompute", "fast")})
        A.KERNELS = old_k
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _once_each(tr, counts):
    names = {e.name for e in tr.layers}
    return all(c.keys() == names and set(c.values()) == {1} for c in counts)


@pytest.mark.parametrize("loop", [False, True])
def test_same_arithmetic_gives_the_same_bits(loop):
    """Rebuild, block recompute and the one-pass clip change what is kept and how often backward runs, not the
    arithmetic: every combination equals the reference (all off, two passes) to the bit."""
    ref_out, ref_w, ref_c, tr = _run(loop, rebuild=False, recompute=False, clip_passes="two", grad_clip=0.05)
    assert _once_each(tr, ref_c) and all(o["passes"] == 2 and o["clipped"] for o in ref_out)
    for rebuild, recompute, one_pass in itertools.product((False, True), (False, True), (False, True)):
        out, w, c, tr = _run(loop, rebuild=rebuild, recompute=recompute, grad_clip=0.05,
                             clip_passes="auto", clip_patience=10 ** 6, one_pass_clip=one_pass)
        what = f"rebuild={rebuild} recompute={recompute} one_pass={one_pass}"
        assert _once_each(tr, c), what
        assert [o["passes"] for o in out] == [1 if one_pass else 2] * len(out), what
        assert [(o["loss"], o["gnorm"]) for o in out] == [(o["loss"], o["gnorm"]) for o in ref_out], what
        for n in ref_w:
            assert torch.equal(w[n], ref_w[n]), (what, n)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("bits", [32, 16, 8, 4])
@pytest.mark.parametrize("kernels", [True, False])
def test_accumulation_every_precision_and_backend(loop, bits, kernels):
    """accum=2 at every sum precision, fused kernels on and off, plain and looped: finite, one update per physical
    matrix per step, an exact clip on every update, and close to the 32-bit result (low-bit sums add unbiased noise:
    the bound is loose at 4 bits, which is experimental)."""
    out, w, c, tr = _run(loop, kernels=kernels, accum=2, accum_bits=bits, grad_clip=0.05)
    assert _once_each(tr, c)
    assert all(torch.isfinite(torch.tensor([o["loss"], o["gnorm"]])).all() and o["exact"] for o in out)
    assert all(torch.isfinite(v).all() for v in w.values())
    ref_out, ref_w, _, _ = _run(loop, kernels=False, accum=2, accum_bits=32, grad_clip=0.05)
    assert out[0]["loss"] == ref_out[0]["loss"]                  # the first forward sees the same weights
    tol = {32: 1e-6, 16: 0.02, 8: 0.1, 4: 1.0}[bits]
    assert abs(out[0]["gnorm"] - ref_out[0]["gnorm"]) <= tol * ref_out[0]["gnorm"] + 1e-7
    if bits == 32:   # the 32-bit sum is one in-place add on either backend: the same update
        for n in ref_w:
            assert torch.equal(w[n], ref_w[n]), n


@pytest.mark.parametrize("loop", [False, True])
def test_integer_forward_against_the_float_matmul(loop):
    """The integer forward differs from the float matmul by design (see docs/limitations.md). Both are measured
    against the float matmul in fp32 (the reference): the integer path must be at least as close to it as the bf16
    float matmul it replaces, and within 0.2% on the first loss (the same weights). Measured at this size: integer
    0.04%, bf16 float 0.5%."""
    ref = _run(loop, steps=1, int_mm=False, amp=False)[0][0]["loss"]
    (i, _, ci, ti), (f, _, cf, tf) = _run(loop, steps=2, int_mm=True, amp=True), _run(loop, steps=2, int_mm=False, amp=True)
    assert _once_each(ti, ci) and _once_each(tf, cf)
    assert abs(i[0]["loss"] - ref) <= abs(f[0]["loss"] - ref) + 1e-6
    assert abs(i[0]["loss"] - ref) < 2e-3 * ref
    assert all(torch.isfinite(torch.tensor([o["loss"], o["gnorm"]])).all() for o in i + f)


def test_compiled_path_with_everything_on():
    """Compiled layers + integer forward + rebuild + looped core + 8-bit sums: finite, one update per matrix, and
    the first loss within 0.2% of the fp32 float reference (compiled fusion rounds differently from the eager path)."""
    out, w, c, tr = _run(True, steps=3, fast=True, amp=True, accum=2, accum_bits=8)
    assert _once_each(tr, c) and all(torch.isfinite(torch.tensor([o["loss"], o["gnorm"]])).all() for o in out)
    ref = _run(True, steps=1, int_mm=False, amp=False, accum=2, accum_bits=32)[0][0]["loss"]
    assert abs(out[0]["loss"] - ref) < 2e-3 * ref


@pytest.mark.parametrize("accum", [1, 2])
def test_resume_and_export_with_everything_on(accum, tmp_path):
    """Integer forward + rebuild + recompute + looped core (+ 8-bit sums): 2 steps, save, load, 2 more equals 4
    straight steps bit for bit (fp32: deterministic here), and the export reproduces the trainer's eval logits."""
    from tbt.real import load_exported
    old = L.configure()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    L.configure(int_mm=True, rebuild=True, recompute=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        def fresh():
            torch.manual_seed(0)
            return RealTrainer(TernaryLM(_cfg(True)), DEV, seed=3, amp=False, chunk=37, accum=accum, accum_bits=8)

        def go(tr, batches):
            return [tr.step(*((x, y) if accum == 1 else (list(x.chunk(2)), list(y.chunk(2)))), 3e-3, 0.1)
                    for x, y in batches]

        data = _data(4)
        a = fresh()
        oa = go(a, data)
        b = fresh()
        ob = go(b, data[:2])
        b.save(tmp_path / "ck.pt")
        b = RealTrainer.load(str(tmp_path / "ck.pt"), device=DEV)
        ob += go(b, data[2:])
        assert [(o["loss"], o["gnorm"]) for o in oa] == [(o["loss"], o["gnorm"]) for o in ob]
        for ea, eb in zip(a.layers, b.layers):
            assert torch.equal(ea.state.codes, eb.state.codes) and torch.equal(ea.state.s, eb.state.s), ea.name
        assert b.tokens_seen == a.tokens_seen and b.micro_batches_seen == a.micro_batches_seen
        b.export(tmp_path / "p.pt")
        m = load_exported(str(tmp_path / "p.pt"), device=DEV)
        x = data[0][0]
        assert torch.allclose(m(x)[0].float(), b.eval_forward(x).float(), atol=1e-4, rtol=1e-4)
    finally:
        L.configure(**{k: old[k] for k in ("int_mm", "rebuild", "recompute")})
        torch.backends.cuda.matmul.allow_tf32 = tf32


def test_rebuild_policy_changes_across_resume(tmp_path):
    """Rebuild policies hold no state: 4 steps under one per-site, per-block policy equal 2 steps under another, a
    checkpoint, and 2 more under a third, bit for bit (looped core, fp32); the export reproduces the eval logits."""
    from tbt.real import load_exported
    old = L.configure()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        def fresh():
            torch.manual_seed(0)
            return RealTrainer(TernaryLM(_cfg(True)), DEV, seed=3, amp=False, chunk=37)

        data = _data(4)
        L.configure(int_mm=True, rebuild="ffn,resid", rebuild_blocks="0")
        a = fresh()
        oa = [a.step(x, y, 3e-3, 0.1) for x, y in data]
        L.configure(rebuild="none", rebuild_blocks=None)
        b = fresh()
        ob = [b.step(x, y, 3e-3, 0.1) for x, y in data[:2]]
        b.save(tmp_path / "ck.pt")
        L.configure(rebuild="attention")
        b = RealTrainer.load(str(tmp_path / "ck.pt"), device=DEV)
        ob += [b.step(x, y, 3e-3, 0.1) for x, y in data[2:]]
        assert [(o["loss"], o["gnorm"]) for o in oa] == [(o["loss"], o["gnorm"]) for o in ob]
        for ea, eb in zip(a.layers, b.layers):
            assert torch.equal(ea.state.codes, eb.state.codes) and torch.equal(ea.state.s, eb.state.s), ea.name
        b.export(tmp_path / "p.pt")
        m = load_exported(str(tmp_path / "p.pt"), device=DEV)
        x = data[0][0]
        assert torch.allclose(m(x)[0].float(), b.eval_forward(x).float(), atol=1e-4, rtol=1e-4)
    finally:
        L.configure(rebuild_blocks=None, **{k: old[k] for k in ("int_mm", "rebuild")})
        torch.backends.cuda.matmul.allow_tf32 = tf32
