"""The experimental int8 backward (tbt/int_backward.py, lean grad_mm): the kernels against exact integer and fp64
references, and the layer backward through lean against the bf16 one."""
import pytest
import torch

import tbt.lean as L
from tbt import int_backward as IB

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and IB.triton is not None), reason="CUDA + Triton")]


def _blocked_ref(a, sa, b_nk, block):
    """sum over blocks k of (a[:, k] @ b[:, k]^T) * sa[:, k] in fp64 (the integer sums are exact in fp64)."""
    m, k = a.shape
    out = torch.zeros(m, b_nk.shape[0], dtype=torch.float64, device=a.device)
    for j in range(k // block):
        sl = slice(j * block, (j + 1) * block)
        out += (a[:, sl].double() @ b_nk[:, sl].double().t()) * sa[:, j:j + 1].double()
    return out


@pytest.mark.parametrize("m,n,k", [(256, 384, 64), (512, 320, 1024), (192, 200, 256)])
def test_block_mm_sums_each_block_exactly(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8, generator=g)
    b = torch.randint(-8, 8, (n, k), device="cuda", dtype=torch.int8, generator=g)
    one = torch.ones(m, k // IB.BLOCK, device="cuda")
    got = IB.block_mm(a, one, b, torch.tensor(1.0, device="cuda"), torch.float32)
    assert torch.equal(got.double(), _blocked_ref(a, one, b, IB.BLOCK))      # integers below 2^24: exact in fp32
    sa = torch.rand(m, k // IB.BLOCK, device="cuda", generator=g) + 0.5
    got = IB.block_mm(a, sa, b, torch.tensor(0.25, device="cuda"), torch.float32)
    ref = _blocked_ref(a, sa, b, IB.BLOCK) * 0.25
    # only the fp32 scaling and adds of the blocks round: an error relative to the whole result (elementwise it is
    # relative to the blocks' partial sums, which can cancel)
    assert ((got.double() - ref).norm() / ref.norm()).item() < 1e-6


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_quant_grad_is_round_to_nearest_per_block(dtype):
    g = torch.Generator(device="cuda").manual_seed(1)
    t, o = 256, 192
    dy = (torch.randn(t, o, device="cuda", generator=g) * torch.rand(t, 1, device="cuda", generator=g)).to(dtype)
    dy[3, :64] = 0                                            # an all-zero block: scale 0, codes 0
    sx = torch.rand(t, device="cuda", generator=g) + 0.1
    (q, s), (zt, sz) = IB.quant_grad(dy, sx, True, True)
    f = dy.float()
    q127 = torch.tensor(127.0, device="cuda")            # a tensor: correctly rounded division, as the kernel
    sref = f.reshape(t, o // 64, 64).abs().amax(-1) / q127
    assert torch.equal(s, sref)
    qref = torch.where(sref.repeat_interleave(64, 1) > 0, torch.round(f / sref.clamp(min=1e-30).repeat_interleave(64, 1)), 0)
    assert torch.equal(q.float(), qref)
    assert s[3, 0] == 0 and (q[3, :64] == 0).all()
    z = (f * sx[:, None]).t()                                 # [O, T]
    szref = z.reshape(o, t // 64, 64).abs().amax(-1) / q127
    assert torch.equal(sz, szref)
    zref = torch.where(szref.repeat_interleave(64, 1) > 0, torch.round(z / szref.clamp(min=1e-30).repeat_interleave(64, 1)), 0)
    assert torch.equal(zt.float(), zref)


@pytest.mark.parametrize("pack", [True, False])
def test_codes_t_unpacks_and_transposes(pack):
    g = torch.Generator(device="cuda").manual_seed(2)
    t, i = 192, 160
    q = torch.randint(-7, 8, (t, i), device="cuda", dtype=torch.int8, generator=g)
    codes = L.pack_nibbles(q) if pack else q
    assert torch.equal(IB.codes_t(codes, pack, i), q.t())


@pytest.mark.parametrize("mode", ["int8_dx", "int8_dw", "int8"])
def test_layer_backward_tracks_bf16(mode):
    """The whole layer backward through lean with grad_mm against the bf16 one: same shapes, every gradient within
    a few percent (int8 codes of the gradient, blocks of 64: about 2-5 times the bf16 path's own error), and
    the gradients the mode leaves in bf16 bit-identical."""
    from tbt.lean import _fast_layer_backward
    g = torch.Generator(device="cuda").manual_seed(3)
    t, i, o = 256, 384, 320
    a = torch.randn(2, t // 2, i, device="cuda", generator=g).to(torch.bfloat16)
    gain = (torch.rand(i, device="cuda", generator=g) + 0.5)
    tern = torch.randint(-1, 2, (o, i), device="cuda", dtype=torch.int8, generator=g)
    wscale = torch.tensor(0.02, device="cuda")
    qmax = torch.tensor(7.0, device="cuda")
    _, codes, s, r = L._fast_layer_prep_in(a, None, gain, None, qmax, 1e-6, 4, True, None)   # the forward's
    dy = torch.randn(2, t // 2, o, device="cuda", generator=g).to(torch.bfloat16)
    flags = (False, True, False, True, True, True)   # need_bias, need_a, need_b, need_gain, need_w, dw_f32
    old = L.configure()
    try:
        L.configure(fast=True, grad_mm="bf16")
        ref = _fast_layer_backward(dy, a, None, gain, tern, wscale, None, None, codes, s, r, None, True, flags)
        L.configure(grad_mm=mode)
        got = _fast_layer_backward(dy, a, None, gain, tern, wscale, None, None, codes, s, r, None, True, flags)
    finally:
        L.configure(fast=old["fast"], grad_mm=old["grad_mm"])
    names = ("da", "db", "dgain", "dbias", "dw")
    int_x, int_w = mode in ("int8_dx", "int8"), mode in ("int8_dw", "int8")
    for nm, u, v in zip(names, got, ref):
        assert (u is None) == (v is None), nm
        if u is None:
            continue
        assert u.shape == v.shape and u.dtype == v.dtype, nm
        rel = ((u.float() - v.float()).norm() / v.float().norm()).item()
        changed = int_w if nm == "dw" else int_x
        if changed:
            assert rel < 3e-2, (nm, rel)
        else:
            assert rel < 1e-6, (nm, rel)             # the bf16 matmuls: the same compiled operations
