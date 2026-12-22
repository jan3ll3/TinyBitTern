"""The changes of the revised 0.1.2 (docs/0.1.2-revision.md), on the GPU. CUDA with Triton only: skipped elsewhere.

* the fused optimizer step reads gradient sums made with device="cuda" (packed_opt._same_device);
* decode_ternary_t is decode_ternary(...).t().contiguous(), bit for bit;
* the contiguous 8- and 16-bit sum add writes the same bits as the strided read;
* the split + RoPE kernels and their backward are bit-identical to the compiled functions they replace;
* TBT_ACCUM_PHILOX4 (on by default): one Philox call per 4 weights in the 8-bit add, the same unbiased rounding;
* TBT_KEEP_INT8 (opt-in): off, the gradients are the same bits; on, within 1% of them.

GPU tests, opt-in like the others: TBT_GPU_TESTS=1 pytest -m gpu (a plain `pytest` deselects them)."""
import types

import pytest
import torch

import tbt.accum as A
import tbt.lean as L
from tbt import fused_kernels as FK
from tbt import packed_opt as PO
from tbt import tern_kernels as TK
from tbt.accum import GradAccumulator

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and TK.triton is not None), reason="CUDA + Triton")]
DEV = "cuda"


# -- packed_opt._same_device ----------------------------------------------------------------------------------------

def test_same_device_treats_bare_cuda_as_the_current_device():
    cur = torch.cuda.current_device()
    assert PO._same_device("cuda", f"cuda:{cur}")
    assert PO._same_device(torch.device(f"cuda:{cur}"), "cuda")
    assert PO._same_device("cuda", "cuda")
    assert not PO._same_device("cuda", "cpu")
    assert PO._same_device("cpu", "cpu")


@pytest.mark.parametrize("bits", [32, 16, 8])
def test_fused_step_reads_a_sum_made_with_device_cuda(bits):
    """A trainer built with device="cuda" makes its sums there; a state's tensors report cuda:N. The fused step
    must still read the sum in place (it used to refuse every one and fall back to the chunked step)."""
    acc = GradAccumulator((1000,), bits, "cuda", seed=3)
    acc.add(torch.randn(1000, device="cuda"))
    state = types.SimpleNamespace(numel=1000, device=torch.device(f"cuda:{torch.cuda.current_device()}"),
                                  v_q=torch.zeros(1, device="cuda"))
    assert str(acc.device) == "cuda"
    assert PO._sum_view(acc, state) is not None


# -- decode_ternary_t -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("O,I", [(1280, 3840), (3840, 1280), (129, 1000), (7, 64), (64, 7)])
def test_decode_ternary_t_is_the_transposed_decode(O, I):
    g = torch.Generator(device=DEV).manual_seed(O * I)
    j = torch.randint(-128, 128, (O, I), device=DEV, dtype=torch.int8, generator=g)
    zm1 = torch.tensor(37, dtype=torch.int8, device=DEV)
    ref = TK.decode_ternary(j, zm1).t().contiguous()
    got = TK.decode_ternary_t(j, zm1)
    assert got.shape == (I, O) and got.is_contiguous() and torch.equal(got, ref)
    assert torch.equal(TK.decode_ternary_t(j.t().contiguous().t(), zm1), ref)       # a non-contiguous input


# -- contiguous sum add ---------------------------------------------------------------------------------------------

@pytest.fixture
def sum_switches():
    old = (A.KERNELS, A._K._CONTIG_ADD, A._K._PHILOX4)
    yield
    A.KERNELS, A._K._CONTIG_ADD, A._K._PHILOX4 = old


@pytest.mark.parametrize("bits", [16, 8])
@pytest.mark.parametrize("shape", [(256, 384), (1001,), (3, 129)])
def test_contiguous_add_writes_the_strided_reads_bits(sum_switches, bits, shape):
    A.KERNELS = True
    g1 = torch.randn(shape, device=DEV) * torch.rand(shape, device=DEV)
    g2 = torch.randn(shape, device=DEV)
    out = {}
    for contig in (False, True):
        A._K._CONTIG_ADD = contig
        acc = GradAccumulator(shape, bits, DEV, seed=5)
        acc.add(g1)
        acc.add(g2, torch.tensor(0.5, device=DEV))
        assert acc.kernels()
        out[contig] = (acc.buf.clone() if acc.buf is not None else None,
                       acc.q.clone() if acc.q is not None else None,
                       acc.scale.clone() if acc.scale is not None else None)
    for a, b in zip(out[False], out[True]):
        assert (a is None and b is None) or torch.equal(a, b)


# -- TBT_ACCUM_PHILOX4 (default on) -------------------------------------------------------------------------------------

def test_philox4_is_on_by_default():
    import os
    if "TBT_ACCUM_PHILOX4" not in os.environ:
        assert A._K._PHILOX4 is True


def test_philox4_rounds_unbiased_with_another_stream(sum_switches):
    A.KERNELS = True
    x = torch.randn(4096, device=DEV) * torch.rand(4096, device=DEV) ** 3
    vals = {}
    for p4 in (False, True):
        A._K._PHILOX4 = p4
        mean = torch.zeros_like(x)
        for s in range(300):
            a = GradAccumulator((4096,), 8, DEV, seed=7000 + s)
            a.add(x)
            mean += a.value()
        one = ((a.value() - x).norm() / x.norm()).item()
        bias = ((mean / 300 - x).norm() / x.norm()).item()
        assert bias < one / 8, (p4, bias, one)
        vals[p4] = (a.value(), one)
    assert not torch.equal(vals[False][0], vals[True][0])                   # another random stream
    assert abs(vals[True][1] - vals[False][1]) < 0.1 * vals[False][1]       # the same size of error


# -- RoPE kernels ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("B,T,H,D", [(2, 512, 20, 64), (4, 256, 4, 32), (1, 2048, 16, 128), (2, 100, 8, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rope_kernels_equal_the_compiled_functions(B, T, H, D, dtype):
    from tbt.model import _rope_cache
    g = torch.Generator(device=DEV).manual_seed(T + H)
    y = torch.randn(B, T, 3 * H * D, device=DEV, generator=g).to(dtype)
    cos, sin = _rope_cache(4096, D, 10000.0, DEV)
    cos, sin = cos[:T], sin[:T]
    assert FK.rope_ok(y, cos, H, H)
    split = L._fast(L._core_split_rope, str(y.dtype), tuple(y.shape[1:]), H, check=L._check_floats)
    ref = split(y, cos, sin, H)
    got = FK.split_rope(y, cos, sin, H, H)
    for a, b in zip(got, ref):
        assert a.shape == b.shape and torch.equal(a, b)
    gq, gk, gv = (torch.randn(B, H, T, D, device=DEV, generator=g).to(dtype) for _ in range(3))
    merge = L._fast(L._core_unrope_merge, str(dtype), tuple(gq.shape[1:]), check=L._check_floats)
    assert torch.equal(FK.unrope_merge(gq, gk, gv, cos, sin), merge(gq, gk, gv, cos, sin))
    gq_t = torch.randn(B, T, H, D, device=DEV, generator=g).to(dtype).transpose(1, 2)        # strided gradients
    assert torch.equal(FK.unrope_merge(gq_t, gk, gv, cos, sin), merge(gq_t.contiguous(), gk, gv, cos, sin))


def test_rope_kernels_refuse_what_they_do_not_cover():
    from tbt.model import _rope_cache
    cos, _ = _rope_cache(64, 64, 10000.0, DEV)
    y = torch.randn(1, 64, 3 * 4 * 64, device=DEV, dtype=torch.bfloat16)
    assert FK.rope_ok(y, cos, 4, 4)
    assert not FK.rope_ok(y.cpu(), cos.cpu(), 4, 4)
    assert not FK.rope_ok(y[:, :, :-64], cos, 4, 4)                             # not contiguous
    assert not FK.rope_ok(y, cos.half(), 4, 4)
    assert not FK.rope_ok(y, cos[:32], 4, 4)
    y_gqa = torch.randn(1, 64, (4 + 2 * 2) * 64, device=DEV, dtype=torch.bfloat16)
    assert not FK.rope_ok(y_gqa, cos, 4, 2)                                     # grouped kv heads: not taken


# -- whole model: RoPE kernels and TBT_KEEP_INT8 --------------------------------------------------------------------

def _grads(m, x, y, names):
    from tbt.lean import lean_forward, ternary_codes
    for p in m.parameters():
        p.grad = None
    got = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = lean_forward(m, x, y, chunk=40, pack=True, fuse=True, fast=True,
                            on_weight_grad=lambda l, g: got.__setitem__(names[l], g.float().clone()),
                            ternary_source=lambda mm: ternary_codes(mm.weight))
    loss.backward()
    got.update({n: p.grad.float().clone() for n, p in m.named_parameters() if p.grad is not None})
    return loss.item(), got


@pytest.fixture
def small_model():
    from tbt.model import Config, TernaryLM
    cfg = Config(vocab_size=97, seq_len=128, d_model=256, n_layers=2, n_heads=4, ffn_dim=512, act_bits=4)
    torch.manual_seed(3)
    m = TernaryLM(cfg).cuda()
    x = torch.randint(0, 97, (4, 128), device="cuda")
    y = torch.randint(0, 97, (4, 128), device="cuda")
    old = (FK.ROPE_KERNELS, L._KEEP8, L.configure())
    L.configure(fast=True)
    yield m, x, y, {mm: n for n, mm in m.named_modules()}
    FK.ROPE_KERNELS, L._KEEP8 = old[0], old[1]
    L.configure(fast=old[2]["fast"])


def test_rope_kernels_leave_the_model_gradients_unchanged(small_model):
    m, x, y, names = small_model
    L._KEEP8 = ""
    FK.ROPE_KERNELS = False
    ref = _grads(m, x, y, names)
    FK.ROPE_KERNELS = True
    got = _grads(m, x, y, names)
    assert got[0] == ref[0]
    for n, g in ref[1].items():
        assert torch.equal(got[1][n], g), n


@pytest.mark.parametrize("mode", ["row", "64"])
def test_keep_int8_off_is_exact_and_on_is_close(small_model, mode):
    m, x, y, names = small_model
    L._KEEP8 = ""
    ref = _grads(m, x, y, names)
    again = _grads(m, x, y, names)
    for n, g in ref[1].items():
        assert torch.equal(again[1][n], g), n
    L._KEEP8 = mode
    got = _grads(m, x, y, names)
    assert got[0] == ref[0]                                                     # the forward does not change
    worst = max(((got[1][n] - g).norm() / g.norm().clamp(min=1e-30)).item() for n, g in ref[1].items())
    assert 0 < worst < 1e-2, worst                                            # it ran, and is close
