"""The fused GPU kernels of the gradient sums (tbt/accum_kernels.py). CUDA only: skipped elsewhere.

GPU tests, opt-in like the others: TBT_GPU_TESTS=1 pytest -m gpu (a plain `pytest` deselects them)."""
import pytest
import torch

import tbt.accum as A
from tbt.accum import GradAccumulator
from tbt.lean import pack_nibbles
from tbt.model import Config, TernaryLM
from tbt.real import RealTrainer

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and A._K.available("cuda")), reason="needs CUDA and Triton")]
DEV = "cuda"


def _given(g, k):
    """The gradient a state's step applies: g times the prescale and the clip factor the trainer passes (fp32, one
    rounding per factor, as the step rounds them). g may be the gradient sum itself, which the step reads in place."""
    out = (g.value() if hasattr(g, "bits") and hasattr(g, "take") else g).detach().float().clone()
    for key in ("prescale", "coef"):
        if k.get(key) is not None:
            out = out * k[key]
    return out


@pytest.fixture
def kernels():
    old = A.KERNELS
    yield
    A.KERNELS = old


def _sum(bits, kern, seed=1, shape=(256, 384)):
    A.KERNELS = kern
    return GradAccumulator(shape, bits, DEV, torch.Generator(device=DEV).manual_seed(seed), seed=1000 + seed)


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_kernel_add_matches_the_pytorch_path(kernels, bits):
    """Same format, same arithmetic, other random numbers: the same block scales after a first add, the same size
    of error, and the same strided reads (a transposed view)."""
    torch.manual_seed(0)
    g1 = torch.randn(256, 384, device=DEV) * torch.rand(256, 1, device=DEV)
    g2 = torch.randn(384, 256, device=DEV).t()                       # not contiguous
    ref = g1 + 0.5 * g2
    errs, scales = {}, {}
    for kern in (False, True):
        acc = _sum(bits, kern)
        acc.add(g1)
        scales[kern] = None if acc.scale is None else acc.scale.clone()
        acc.add(g2, torch.tensor(0.5, device=DEV))
        assert acc.kernels() == kern
        v = acc.value()
        assert torch.allclose(acc.norm(), v.norm(), rtol=1e-5)
        errs[kern] = ((v - ref).norm() / ref.norm()).item()
    if bits != 16:
        assert torch.equal(scales[False], scales[True])
    assert errs[True] < 1.25 * errs[False] + 1e-4, errs


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_kernel_rounding_is_unbiased(kernels, bits):
    A.KERNELS = True
    x = torch.randn(4096, device=DEV) * torch.rand(4096, device=DEV) ** 3
    mean = torch.zeros_like(x)
    for s in range(300):
        a = GradAccumulator((4096,), bits, DEV, seed=7000 + s)
        a.add(x)
        mean += a.value()
    one = ((a.value() - x).norm() / x.norm()).item()
    bias = ((mean / 300 - x).norm() / x.norm()).item()
    assert bias < one / 8, (bias, one)                              # independent noise averages out (1 / sqrt(300))


def test_kernel_bits_depend_only_on_seed_and_adds(kernels):
    A.KERNELS = True
    g = torch.randn(256, 384, device=DEV)
    a, b = (GradAccumulator((256, 384), 4, DEV, seed=99) for _ in range(2))
    for acc in (a, b):
        acc.add(g)
        acc.add(g, 0.25)
    assert torch.equal(a.q, b.q) and torch.equal(a.scale, b.scale)


@pytest.mark.parametrize("bits", [32, 16, 8, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_matmul_epilogue_equals_forming_the_gradient(kernels, bits, packed):
    """add_matmul(dy, codes, s) adds dy^T @ (codes * s) without forming it: the same sum as add() of the formed
    gradient (same seed, same add numbers), up to the matmul's summation order."""
    A.KERNELS = True
    torch.manual_seed(1)
    n, o, i = 600, 200, 384                                         # n, o not multiples of the tiles
    dy = (torch.randn(n, o, device=DEV) * 0.01).bfloat16()
    q = torch.randint(-8, 8, (n, i), device=DEV, dtype=torch.int8)
    s = torch.rand(n, 1, device=DEV) * 0.1
    dw = dy.float().t().mm((q.float() * s).bfloat16().float())
    codes = pack_nibbles(q) if packed else q
    a, b = (GradAccumulator((o, i), bits, DEV, seed=5) for _ in range(2))
    assert a.can_add_matmul(dy, codes, packed)
    a.add_matmul(dy, codes, s.view(-1), packed)
    a.add_matmul(dy, codes, s.view(-1), packed, 0.5)
    b.add(dw)
    b.add(dw, 0.5)
    va, vb = a.value(), b.value()
    assert ((va - vb).norm() / vb.norm()).item() < 3e-3
    if bits != 32:
        assert (va == vb).float().mean().item() > 0.99              # the same rounding wherever the inputs agree


def _trainer(accum, bits, d=128, seed=0, **kw):
    cfg = Config(vocab_size=512, seq_len=64, d_model=d, n_layers=3, n_heads=4, ffn_dim=256, act_bits=4)
    torch.manual_seed(seed)
    return RealTrainer(TernaryLM(cfg), DEV, seed=3, accum=accum, accum_bits=bits, **kw)


def _batches(n, b=4, t=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randint(0, 512, (b, t), generator=g)
        out.append((x.to(DEV), ((x * 7 + 3) % 512).to(DEV)))
    return out


def test_trainer_adds_every_layer_in_the_matmul(kernels, monkeypatch):
    """At d_model 128 every ternary layer's `in` is a multiple of 128: during accumulation no layer forms its
    weight gradient (on_weight_grad sees only None), and the update matches the PyTorch path's to within its
    rounding noise."""
    A.KERNELS = True
    seen = []
    orig = RealTrainer._on_weight_grad
    monkeypatch.setattr(RealTrainer, "_on_weight_grad", lambda self, m, g: (seen.append(g is None), orig(self, m, g)))
    tr = _trainer(2, 32)
    xb = _batches(2)
    out = tr.step(xb, None, 2e-3, 0.1)
    assert seen and all(seen), f"{seen.count(False)} of {len(seen)} layer gradients were formed"
    monkeypatch.setattr(RealTrainer, "_on_weight_grad", orig)
    A.KERNELS = False
    ref = _trainer(2, 32).step(xb, None, 2e-3, 0.1)
    assert abs(out["loss"] - ref["loss"]) < 1e-6
    assert abs(out["gnorm"] - ref["gnorm"]) / ref["gnorm"] < 2e-3, (out["gnorm"], ref["gnorm"])


def test_trainer_matmul_sums_match_formed_gradients_layer_by_layer(kernels):
    """The gradient each layer steps with, kernels (every layer through the epilogue) against the PyTorch path: the
    same tensor to within the bf16 rounding the formed path applies to dW (a gradient added to the wrong layer's sum,
    or transposed, would differ by order 1)."""
    xb = _batches(2, seed=4)
    got = {}
    for kern in (True, False):
        A.KERNELS = kern
        tr = _trainer(2, 32)
        seen = got[kern] = {}
        for e in tr.layers:
            def wrap(name, f=e.state.step):
                def step(g, *a, **k):
                    seen[name] = _given(g, k)
                    return f(g, *a, **k)
                return step
            e.state.step = wrap(e.name)
        tr.step(xb, None, 2e-3, 0.1)
    assert got[True].keys() == got[False].keys() and got[True]
    for name, g in got[False].items():
        rel = ((got[True][name] - g).norm() / g.norm()).item()
        assert rel < 1e-2, (name, rel)


@pytest.mark.parametrize("bits", [8, 4])
def test_two_pass_clip_with_kernels_measures_what_it_applies(kernels, bits):
    """A 128-wide looped model on the GPU, no accumulation, the exact two-pass clip binding: the looped layers sum
    their uses in the matmul kernels, and the apply pass must round exactly as the measure pass did."""
    A.KERNELS = True
    cfg = Config(vocab_size=512, seq_len=64, d_model=128, n_layers=4, n_heads=4, ffn_dim=256, act_bits=4,
                 loop_start=1, loop_end=3, loop_iters=3)
    torch.manual_seed(0)
    tr = RealTrainer(TernaryLM(cfg), DEV, seed=3, accum_bits=bits, clip_passes="two", grad_clip=0.05)
    sunk = []
    orig_mm = GradAccumulator.add_matmul
    GradAccumulator.add_matmul = lambda self, *a, **k: (sunk.append(1), orig_mm(self, *a, **k))[1]
    seen = {}
    for e in tr.layers:
        def wrap(name, f=e.state.step):
            def step(g, *a, **k):
                seen[name] = _given(g, k)
                return f(g, *a, **k)
            return step
        e.state.step = wrap(e.name)
    for x, y in _batches(2):
        out = tr.step(x, y, 2e-3, 0.1)
        assert out["clipped"]
        plain = [e for e in tr.layers if e.uses == 1]
        coef = (torch.linalg.vector_norm(seen[plain[0].name]) / tr._norms[plain[0].slot]).item()
        assert any(e.uses > 1 for e in tr.layers)
        for e in tr.layers:
            measured = tr._norms[e.slot].item()
            applied = torch.linalg.vector_norm(seen[e.name]).item() / coef
            assert abs(applied - measured) <= 1e-5 * measured, (e.name, e.uses, measured, applied)
    GradAccumulator.add_matmul = orig_mm
    assert sunk, "the looped layers never added through the matmul epilogue"


@pytest.mark.parametrize("bits", [32, 8, 4])
def test_kernels_learn_like_the_pytorch_path(kernels, bits):
    """4 micro-batches, sums in the kernels (every layer through the matmul epilogue) against the PyTorch path."""
    xb = _batches(4, seed=2)
    final = {}
    for kern in (True, False):
        A.KERNELS = kern
        tr = _trainer(4, bits, seed=1)
        losses = [tr.step(xb, None, 1e-2, 0.0)["loss"] for _ in range(40)]
        final[kern] = (sum(losses[:3]) / 3, sum(losses[-3:]) / 3)
    print(f"{bits}-bit sums: kernels {final[True][0]:.3f} -> {final[True][1]:.3f}, "
          f"PyTorch path {final[False][0]:.3f} -> {final[False][1]:.3f}")
    assert final[True][1] < 0.6 * final[True][0]
    assert final[True][1] < 1.25 * final[False][1] + 0.05


@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize("numel", [1000, 1001, 128 * 9])
def test_kernel_and_pytorch_paths_share_one_format(kernels, bits, numel):
    """Written by the kernels and read by the PyTorch path, and the reverse: the same values (to an ulp), including
    partial last blocks and an odd number of 4-bit weights."""
    x = torch.randn(numel, device=DEV) * torch.rand(numel, device=DEV) ** 2
    for writer in (True, False):
        A.KERNELS = writer
        acc = GradAccumulator((numel,), bits, DEV, torch.Generator(device=DEV).manual_seed(0), seed=11)
        acc.add(x)
        acc.add(x, 0.5)
        A.KERNELS = writer
        v_w = acc.value()
        A.KERNELS = not writer
        v_r = acc.value()
        assert torch.allclose(v_w, v_r, rtol=1e-6, atol=0), (writer, (v_w - v_r).abs().max().item())
        assert torch.allclose(acc.norm(), v_w.norm(), rtol=1e-5)
        err = ((v_w - 1.5 * x).norm() / (1.5 * x).norm()).item()
        assert err < {16: 0.01, 8: 0.05, 4: 0.6}[bits], err


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_each_add_draws_fresh_random_numbers(kernels, bits):
    """The add number is part of the random counter: rounding the same value at add 0 and at add 1 uses other draws
    (a kernel that ignored it would round every add of a sum with the same numbers, correlating the noise)."""
    A.KERNELS = True
    x = torch.randn(4096, device=DEV)
    a = GradAccumulator((4096,), bits, DEV, seed=21)
    a.add(x)
    b = GradAccumulator((4096,), bits, DEV, seed=21)
    b.add(torch.zeros_like(x))
    b.add(x)
    assert not torch.equal(a.value(), b.value())


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_re_rounding_and_epilogue_are_unbiased(kernels, bits):
    """The mean over independent seeds of a two-add sum (the second add re-rounds the stored first), through add()
    and through the matmul epilogue, converges to the exact sum."""
    A.KERNELS = True
    torch.manual_seed(3)
    n, o, i = 256, 64, 128
    dy = (torch.randn(n, o, device=DEV) * 0.01).bfloat16()
    q = torch.randint(-8, 8, (n, i), device=DEV, dtype=torch.int8)
    s = torch.rand(n, device=DEV) * 0.1
    dw = dy.float().t().mm((q.float() * s[:, None]).bfloat16().float())
    first = torch.randn(o, i, device=DEV) * dw.abs().mean() * 3
    exact = first + dw
    runs = 300
    for how in ("add", "epilogue"):
        mean = torch.zeros_like(exact)
        for k in range(runs):
            acc = GradAccumulator((o, i), bits, DEV, seed=50_000 + k)
            acc.add(first)
            if how == "add":
                acc.add(dw)
            else:
                acc.add_matmul(dy, q, s, False)
            mean += acc.value()
        one = ((acc.value() - exact).norm() / exact.norm()).item()
        bias = ((mean / runs - exact).norm() / exact.norm()).item()
        assert bias < 2.5 * one / runs ** 0.5 + 1e-4, (how, bias, one)       # ~ one / sqrt(runs) if unbiased


@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize("how", ["add", "epilogue"])
def test_nan_gradients_make_the_sum_nan(kernels, bits, how):
    """A NaN in the gradient must reach norm() (the trainer's non-finite check), not be stored as a 0 code."""
    A.KERNELS = True
    o, i, n = 64, 128, 32
    acc = GradAccumulator((o, i), bits, DEV, seed=3)
    if how == "add":
        g = torch.randn(o, i, device=DEV)
        g[5, 7] = float("nan")
        acc.add(g)
    else:
        dy = torch.randn(n, o, device=DEV).bfloat16()
        dy[3, 5] = float("nan")
        acc.add_matmul(dy, torch.ones(n, i, dtype=torch.int8, device=DEV), torch.ones(n, device=DEV), False)
    assert torch.isnan(acc.norm()), acc.norm()


def test_epilogue_reads_strided_inputs(kernels):
    A.KERNELS = True
    torch.manual_seed(5)
    n, o, i = 300, 96, 256
    dy = (torch.randn(o, n, device=DEV) * 0.01).bfloat16().t()               # [n, o], column-major
    q = torch.randint(-8, 8, (i, n), device=DEV, dtype=torch.int8).t()       # [n, i], column-major
    s = (torch.rand(n, 2, device=DEV) * 0.1)[:, 0]                           # stride 2
    a, b = (GradAccumulator((o, i), 32, DEV, seed=1) for _ in range(2))
    a.add_matmul(dy, q, s, False)
    b.add_matmul(dy.contiguous(), q.contiguous(), s.contiguous(), False)
    assert torch.allclose(a.value(), b.value(), rtol=1e-5, atol=1e-7)
