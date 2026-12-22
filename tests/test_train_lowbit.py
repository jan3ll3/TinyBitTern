"""Gradients that stay in the matmul dtype and the head without a 16-bit copy of the embedding (items G1-G4, K4-K7
and G9 of the low-bit plan). CPU tests run by default; the CUDA ones carry the `gpu` marker (TBT_GPU_TESTS=1
pytest -m gpu) and are skipped without CUDA.

What is asserted, against the reference path each change replaces:
  G1/G2  a packed step given a bf16 gradient, the clip factor as `coef` and norm=True equals widening to fp32,
         measuring, scaling, then stepping, bit for bit (plain paths; the fused kernels on CUDA); the norm is exact on
         the plain paths and within 2e-6 from the kernels' partial sums. The layer callback gets the matmul's dtype and
         its widened values are the float latent's gradient.
  G4     relu2_gate on the unsplit gate_up output (lean.configure(ffn_unsplit=True), off by default: measured slower
         on the compiled path, see tbt/lean.py): no SplitBackward in the graph, gradients bit-identical to the split
         form.
  K4     the final norm emits the autocast dtype: forward bits and h's gradient as before.
  G3/K5  (CUDA) chunked_ce accumulating de in fp32 and, for an fp16 weight, running the head in fp16: against an fp64
         reference no worse than the bf16 arithmetic it replaces (loss, d/dh, d/de), with stated bounds.
  K6     (CUDA) the fp32 row gather equals F.embedding(...).float().
  G9     (CUDA) a RealTrainer with its drift bank gives the same states as one without.
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from tbt import lean
from tbt.lean import chunked_ce, lean_bitlinear, lean_rmsnorm, ternary_codes
from tbt.model import Config, TernaryLM
from tbt.packed_opt import DriftBank, PackedFP16State, PackedTernaryState, fused_available, rows_f32

CUDA = torch.cuda.is_available() and fused_available("cuda")
gpu = [pytest.mark.gpu, pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")]
STORED = ("codes", "s", "g_ref", "m_q", "m_scale", "v_q", "v_scale")


def _old_sequence(g, coef, pre=None):
    """What the trainer did before G1: widen, (scale by the head's 1/n,) measure, clip in place."""
    g32 = g.float()
    if pre is not None:
        g32.mul_(pre)
    n = torch.linalg.vector_norm(g32)
    if coef is not None:
        g32.mul_(coef)
    return g32, n


def _pair_steps(A, B, shape, dev, steps, kernel):
    worst = 0.0
    for i in range(steps):
        g = (torch.randn(shape, device=dev) * 1e-3 * 10 ** (i % 3)).to(torch.bfloat16)
        coef = None if i % 4 == 0 else torch.tensor(0.25 + 0.1 * (i % 6), device=dev)
        pre = torch.tensor(1 / 4093, device=dev) if i % 3 == 1 else None
        n = A.step(g, 2e-3, 0.1, consume_grad=True, coef=coef, norm=True, prescale=pre)
        g32, nref = _old_sequence(g, coef, pre)
        B.step(g32, 2e-3, 0.1, consume_grad=True)
        for st in (A, B):
            if hasattr(st, "_read_drift"):
                st._read_drift()
        if kernel:
            worst = max(worst, abs(n.item() / nref.item() - 1))
        else:
            assert torch.equal(n, nref), i
        yield i
    assert worst <= 2e-6, worst


def _tern(dev, kernel, seed):
    torch.manual_seed(seed)
    w0 = torch.randn(48, 80, device=dev) * 0.02
    ga, gb = (torch.Generator(device=dev).manual_seed(seed) for _ in range(2))
    kw = dict(fast=True) if kernel else {}
    return (PackedTernaryState.from_latent(w0, generator=ga, fast_rng="torch", **kw),
            PackedTernaryState.from_latent(w0, generator=gb, fused=False, **kw), w0.shape)


def _fp16(dev, kernel, seed):
    torch.manual_seed(seed)
    w0 = torch.randn(37, 53, device=dev) * 0.02
    (ga, gb), (wa, wb) = ((torch.Generator(device=dev).manual_seed(s) for _ in range(2)) for s in (seed, seed + 1))
    kw = dict(fast=True, fast_rng="torch") if kernel else {}
    return (PackedFP16State.from_tensor(w0, generator=ga, w_generator=wa, chunk=None, **kw),
            PackedFP16State.from_tensor(w0, generator=gb, w_generator=wb, chunk=None), w0.shape)


# ----------------------------------------------------------------------------------------------
# G1 / G2: the packed steps take bf16 gradients, the clip factor and the norm
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [_tern, _fp16])
def test_step_bf16_coef_norm_plain_path_is_the_old_sequence(make):
    A, B, shape = make("cpu", False, 11)
    keys = STORED if isinstance(A, PackedTernaryState) else ("w",) + STORED[3:]
    for i in _pair_steps(A, B, shape, "cpu", 10, kernel=False):
        for k in keys:
            assert torch.equal(getattr(A, k), getattr(B, k)), (i, k)


@pytest.mark.parametrize("make", [_tern, _fp16])
@pytest.mark.parametrize("run", [pytest.param(0, marks=gpu)])
def test_step_bf16_coef_norm_fused_kernel_is_the_old_sequence(make, run):
    A, B, shape = make("cuda", True, 12)
    assert A._use_kernel()
    keys = STORED if isinstance(A, PackedTernaryState) else ("w",) + STORED[3:]
    for i in _pair_steps(A, B, shape, "cuda", 12, kernel=True):
        for k in keys:
            assert torch.equal(getattr(A, k), getattr(B, k)), (i, k)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=gpu)])
def test_callback_gets_matmul_dtype_and_its_widening_is_the_latent_gradient(dev):
    """Under bf16 autocast the on_weight_grad callback receives bf16 (no fp32 copy formed in the layer); widened it
    is exactly what the float latent's .grad gets on the latent path."""
    torch.manual_seed(3)
    lin = torch.nn.Linear(64, 96, bias=False).to(dev)
    latent = lin.weight.detach().clone().requires_grad_()
    tern, scale = ternary_codes(latent)
    gain = torch.ones(64, device=dev)
    x = torch.randn(4, 9, 64, device=dev)
    got = []
    with torch.autocast(dev, dtype=torch.bfloat16):
        y1 = lean_bitlinear(x, tern, scale, gain, on_weight_grad=got.append, latent=latent, ste_arith=True)
    y1.float().square().sum().backward()
    assert latent.grad is None and len(got) == 1 and got[0].dtype == torch.bfloat16
    with torch.autocast(dev, dtype=torch.bfloat16):
        y2 = lean_bitlinear(x, tern, scale, gain, latent=latent, ste_arith=True)
    y2.float().square().sum().backward()
    assert latent.grad.dtype == torch.float32 and torch.equal(got[0].float(), latent.grad)


# ----------------------------------------------------------------------------------------------
# G4: one gradient for the unsplit gate_up output
# ----------------------------------------------------------------------------------------------

def _graph_names(t):
    seen, stack, out = set(), [t.grad_fn], set()
    while stack:
        f = stack.pop()
        if f is None or f in seen:
            continue
        seen.add(f)
        out.add(type(f).__name__)
        stack.extend(n for n, _ in f.next_functions)
    return out


@pytest.fixture
def cpu_compile():
    """The compiled path on the CPU through aot_eager (inductor would need a C++ compiler here)."""
    old = lean.configure()
    lean.configure(backend="aot_eager")
    yield
    lean.configure(backend=old["backend"])


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_relu2_gate_unsplit_is_bit_identical_and_has_no_split_node(amp, fast, cpu_compile):
    torch.manual_seed(5)
    F_ = 96
    tern, scale = ternary_codes(torch.randn(48, F_) * 0.02)
    gain = torch.rand(F_) + 0.5
    base = torch.randn(3, 7, 2 * F_)
    grads, outs = [], []
    for unsplit in (False, True):
        gu = base.clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            src = (gu * 1.0).to(torch.bfloat16) if amp else gu * 1.0   # a node in front, as the gate_up layer
            x = src if unsplit else tuple(src.split(F_, dim=-1))
            y = lean_bitlinear(x, tern, scale, gain, pre="relu2_gate", pack=True, on_weight_grad=lambda g: None,
                               fast=fast)
        names = _graph_names(y)
        assert ("SplitBackward0" in names) != unsplit, names
        y.float().square().sum().backward()
        grads.append(gu.grad)
        outs.append(y)
    assert torch.equal(outs[0], outs[1]) and torch.equal(grads[0], grads[1])


def _count_nodes(t, *names):
    seen, stack, n = set(), [t.grad_fn], 0
    while stack:
        f = stack.pop()
        if f is None or f in seen:
            continue
        seen.add(f)
        n += type(f).__name__ in names
        stack.extend(g for g, _ in f.next_functions)
    return n


# a split into equal parts or into listed sizes (the qkv split takes sizes since grouped-query attention)
_SPLITS = ("SplitBackward0", "SplitWithSizesBackward0")


@pytest.fixture
def ffn_unsplit():
    old = lean.configure()["ffn_unsplit"]
    lean.configure(ffn_unsplit=True)
    yield
    lean.configure(ffn_unsplit=old)


def test_lean_forward_fused_ffn_has_no_split_backward(ffn_unsplit):
    """configure(ffn_unsplit=True) with fuse=True: the only splits left are the attention's q/k/v (one per block on the
    uncompiled path); the FFN's gate/up split is gone, and the gradients are bit-identical to the split path.
    fuse=False keeps both splits."""
    cfg = Config(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=2, ffn_dim=64, act_bits=4)
    torch.manual_seed(0)
    model = TernaryLM(cfg)
    x = torch.randint(0, 64, (2, 16))
    grads = []
    for unsplit in (True, False):
        lean.configure(ffn_unsplit=unsplit)
        model.zero_grad(set_to_none=True)
        loss = lean.lean_forward(model, x, x, chunk=8, pack=True, fuse=True)
        assert _count_nodes(loss, *_SPLITS) == cfg.n_layers * (1 if unsplit else 2)
        loss.backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters()})
    assert all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])
    loss2 = lean.lean_forward(model, x, x, chunk=8, pack=True, fuse=False)
    assert _count_nodes(loss2, *_SPLITS) == 2 * cfg.n_layers


# ----------------------------------------------------------------------------------------------
# K4: the final norm in the head's dtype
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fast", [False, True])
def test_final_norm_out_dtype_same_bits(fast, cpu_compile):
    torch.manual_seed(8)
    x0 = torch.randn(5, 11, 40)
    gain = torch.rand(40) + 0.5
    res = []
    for od in (None, torch.bfloat16):
        x = x0.clone().requires_grad_()
        n = lean_rmsnorm(x, gain, 1e-6, fast=fast, out_dtype=od)
        dn = torch.randn(n.shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
        hb = n.to(torch.bfloat16)                              # what the head casts to (a no-op for out_dtype bf16)
        (hb.float() * dn.float()).sum().backward()             # h's gradient arrives as bf16 dn either way
        res.append((hb, x.grad))
    assert res[1][0].dtype == torch.bfloat16 and torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])


# ----------------------------------------------------------------------------------------------
# G3 / K5 / K7: the head on CUDA
# ----------------------------------------------------------------------------------------------

def _old_head(h, w16, tg):
    """The arithmetic before G3/K5: a bf16 copy of the weight, dl scaled and rounded to bf16, a bf16 [V, d] product
    per chunk added into a zero-filled fp32 de."""
    V, d = w16.shape
    e = w16.bfloat16()
    de, dh = torch.zeros(V, d, device=h.device), torch.empty(h.shape, dtype=torch.bfloat16, device=h.device)
    valid = tg != -100
    inv = 1.0 / valid.sum()
    tot = 0
    for i in range(0, h.shape[0], 256):
        hc = h[i:i + 256].bfloat16()
        lp = F.log_softmax(F.linear(hc, e).float(), -1)
        idx, v = tg[i:i + 256].clamp(min=0).unsqueeze(1), valid[i:i + 256]
        tot = tot + (-lp.gather(1, idx).squeeze(1) * v).sum()
        lp.exp_().mul_(inv)
        lp.scatter_add_(1, idx, (-inv).expand(idx.shape))
        lp.mul_(v.unsqueeze(1))
        dl = lp.bfloat16()
        dh[i:i + 256] = dl.mm(e)
        de.add_(dl.t().mm(hc))
    return tot * inv, dh, de


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("run", [pytest.param(0, marks=gpu)])
def test_head_fp16_and_fp32_accumulation_against_fp64(fast, run):
    torch.manual_seed(0)
    N, d, V = 1024, 256, 8192
    w16 = (torch.randn(V, d, device="cuda") * 0.02).half()
    h = torch.randn(N, d, device="cuda").bfloat16().requires_grad_()
    tg = torch.randint(0, V, (N,), device="cuda")
    tg[::37] = -100
    hd, ed = h.detach().double().requires_grad_(), w16.double().requires_grad_()
    ref = F.cross_entropy(hd @ ed.t(), tg)
    ref.backward()

    def rel(a, b):
        return ((a.double() - b).norm() / b.norm()).item()

    lo, dho, deo = _old_head(h.detach(), w16, tg)
    old = (abs(lo.item() - ref.item()), rel(dho, hd.grad), rel(deo, ed.grad))
    box = []

    def cb(de, scale=None):
        box.append((de, scale))
    cb.takes_scale = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = chunked_ce(h, w16, tg, 256, on_embed_grad=cb, fast=fast)
    loss.backward()
    de, sc = box[0]
    assert sc is not None and de.dtype == torch.float32               # K5 ran: the 1/n is left to the callback
    new = (abs(loss.item() - ref.item()), rel(h.grad, hd.grad), rel(de * sc, ed.grad))
    # measured at this shape: loss 3e-5 -> 4e-6, d/dh 4e-3 -> 1.7e-3, d/de 3e-3 -> 2e-5 (fp16 keeps 3 more bits)
    assert new[0] <= max(old[0], 1e-5) and new[1] <= old[1] and new[2] <= old[2], (old, new)
    assert new[1] < 3e-3 and new[2] < 2e-4, new
    # G3 alone (a bf16 weight, so no K5): de accumulated in fp32 is no worse than the per-chunk bf16 product
    box.clear()
    h.grad = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = chunked_ce(h, w16.bfloat16(), tg, 256, on_embed_grad=box.append, fast=fast)
    loss.backward()
    assert rel(box[0], ed.grad) <= old[2] and rel(h.grad, hd.grad) <= old[1] * 1.001


@pytest.mark.parametrize("run", [pytest.param(0, marks=gpu)])
def test_rows_f32_equals_embedding(run):
    w = (torch.randn(1000, 1280, device="cuda") * 0.02).half()
    for shape in ((8, 512), (3, 7), (0, 4)):
        idx = torch.randint(0, 1000, shape, device="cuda")
        assert torch.equal(rows_f32(w, idx), F.embedding(idx, w).float())
    w2 = torch.randn(50, 3000, device="cuda").bfloat16()
    idx = torch.randint(0, 50, (33,), device="cuda")
    assert torch.equal(rows_f32(w2, idx), F.embedding(idx, w2).float())


# ----------------------------------------------------------------------------------------------
# The trainer: G1 + G2 + K5 + G9 together on CUDA
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("run", [pytest.param(0, marks=gpu)])
def test_trainer_with_and_without_drift_bank_is_identical_and_norms_match(run):
    from tbt.real import RealTrainer
    cfg = Config(vocab_size=512, seq_len=64, d_model=128, n_layers=2, n_heads=4, ffn_dim=256, act_bits=4)
    torch.manual_seed(0)
    base = TernaryLM(cfg)
    trs = [RealTrainer(copy.deepcopy(base), "cuda", seed=1, clip_passes="one", grad_clip=0.5) for _ in range(2)]
    for tr in trs:
        tr.set_fast(True)
    for e in trs[1].layers:                                  # the second trainer: each state its own host copy
        e.state.attach_drift_bank(None, None)
    g = torch.Generator().manual_seed(4)
    outs = [[], []]
    for _ in range(4):
        x = torch.randint(0, 512, (4, 64), generator=g).cuda()
        y = torch.randint(0, 512, (4, 64), generator=g).cuda()
        for k, tr in enumerate(trs):
            outs[k].append(tr.step(x, y, 3e-3, 0.1))
    assert [o["loss"] for o in outs[0]] == [o["loss"] for o in outs[1]]
    assert [o["gnorm"] for o in outs[0]] == [o["gnorm"] for o in outs[1]]
    for ea, eb in zip(trs[0].layers, trs[1].layers):
        for k in STORED:
            assert torch.equal(getattr(ea.state, k), getattr(eb.state, k)), (ea.name, k)
    assert torch.equal(trs[0].emb.w, trs[1].emb.w)
    # the one-pass norm (from the kernels' sums, and the head's scale folded in) against held gradients
    x = torch.randint(0, 512, (4, 64), generator=g).cuda()
    loss, held = trs[0].gradients(x, x)                     # every gradient formed and held (fp32)
    ref = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(held[n].float()) for n in trs[0].order]))
    out = trs[1].step(x, x, 0.0, 0.0)                        # the same state: norms from the kernels' sums
    assert abs(out["gnorm"] / ref.item() - 1) < 1e-4, (out["gnorm"], ref.item())
    assert isinstance(trs[0]._drift_bank, DriftBank) and trs[0].layers[0].state._bank is not None
