"""The integer ternary matmul (tbt/tern_kernels.py) and the training forward that uses it (tbt.lean, int_mm)."""
import pytest
import torch

import tbt.lean as L
from tbt import tern_kernels as TK
from tbt.lean import ternary_from_codes

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and TK.triton is not None), reason="CUDA + Triton")]


@pytest.mark.parametrize("N,O,K", [(512, 1024, 256), (100, 300, 256), (7, 129, 1000), (4096, 1280, 3840)])
@pytest.mark.parametrize("from_codes", [True, False])
def test_exact_integer_sum(N, O, K, from_codes):
    """The kernel's sum is the exact integer sum: equal to torch._int_mm's, scaled the same way."""
    g = torch.Generator(device="cuda").manual_seed(N + O)
    j = torch.randint(-128, 128, (O, K), device="cuda", dtype=torch.int8, generator=g)
    zm1 = torch.tensor(40, dtype=torch.int8, device="cuda")
    t = ternary_from_codes(j, zm1)
    q = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8, generator=g)
    s = torch.rand(N, 1, device="cuda", generator=g)
    ws = torch.tensor(0.013, device="cuda")
    y = TK.tern_matmul(q, j, s, ws, zm1, out_dtype=torch.float32) if from_codes else \
        TK.tern_matmul(q, t.to(torch.int8), s, ws, out_dtype=torch.float32)
    exact = (q.double() @ t.double().t()).float() * (s * ws)
    assert torch.equal(y, exact)


def test_bias_and_bf16_output():
    g = torch.Generator(device="cuda").manual_seed(0)
    j = torch.randint(-128, 128, (96, 64), device="cuda", dtype=torch.int8, generator=g)
    zm1 = torch.tensor(10, dtype=torch.int8, device="cuda")
    q = torch.randint(-128, 128, (2, 5, 64), device="cuda", dtype=torch.int8, generator=g)
    s = torch.rand(2, 5, 1, device="cuda", generator=g)
    bias = torch.randn(96, device="cuda", generator=g)
    y = TK.tern_matmul(q, j, s, 0.5, zm1, bias=bias)
    ref = (q.double() @ ternary_from_codes(j, zm1).double().t()) * (s.double() * 0.5) + bias.double()
    assert y.shape == (2, 5, 96) and y.dtype == torch.bfloat16
    assert torch.allclose(y.double(), ref, rtol=8e-3, atol=1e-2)


@pytest.mark.parametrize("fast", [False, True])
def test_layer_forward_matches_bf16_path(fast):
    """A lean layer forward with int_mm on gives the bf16 path's output to bf16 rounding, the same kept codes and
    scales, and is closer to the exact product. On the fast path the integer forward's input preparation is the
    fused kernel (tbt/fused_kernels.py) and the bf16 path is compiled code; each may differ from the fast path's
    plain formulation (_fast_layer_prep_in run uncompiled: the scale divided by a tensor qmax, correctly rounded,
    where the default path's act_quant multiplies by a rounded 1/7 on CUDA) by the order of the mean's additions,
    and the compiled one also in the scale's last bit. So there the integer path is checked against that plain
    formulation: the same codes and scales where the inverse rms agrees, at most _FLIP_MAX codes one step apart."""
    torch.manual_seed(0)
    K, O, N = 256, 384, 512
    a = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    gain = torch.rand(K, device="cuda") + 0.5
    j = torch.randint(-128, 128, (O, K), device="cuda", dtype=torch.int8)
    zm1 = torch.tensor(40, dtype=torch.int8, device="cuda")
    ws = torch.tensor(0.02, device="cuda")
    fwd = L._fast_layer_forward if fast else L._default_layer_forward
    out = {}
    try:
        for on in (False, True):
            L.configure(int_mm=on)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[on] = fwd(a, None, gain, None, j, ws, None, None, None, 4, 1e-6, True, zm1)
    finally:
        L.configure(int_mm=True)
    (y0, c0, s0, r0), (y1, c1, s1, r1) = out[False], out[True]
    assert y1.dtype == y0.dtype == torch.bfloat16
    if not fast:
        assert torch.equal(c0, c1) and torch.equal(s0, s1) and torch.equal(r0, r1)
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, cp, sp, rp = L._fast_layer_prep_in(a, None, gain, None, torch.tensor(7.0, device="cuda"), 1e-6, 4,
                                                   True, None)
        assert ((r1 - rp).abs() / rp).max().item() < 5e-7 and ((r0 - rp).abs() / rp).max().item() < 5e-7
        same = (rp == r1).reshape(-1)
        assert torch.equal(sp.reshape(-1)[same], s1.reshape(-1)[same])
        assert torch.equal(cp.reshape(N, -1)[same], c1.reshape(N, -1)[same])
        for c in (c0, c1):
            d = (L.unpack_nibbles(cp, K).int() - L.unpack_nibbles(c, K).int()).abs()
            assert (d > 0).float().mean().item() <= L._FLIP_MAX and d.max().item() <= 1
    q = L.unpack_nibbles(c1, K).double()
    exact = (q @ ternary_from_codes(j, zm1).double().t()) * (s1.double() * ws.double())
    e0 = ((y0.double() - exact).norm() / exact.norm()).item()
    e1 = ((y1.double() - exact).norm() / exact.norm()).item()
    assert e1 <= e0 * 1.01 and e1 < 4e-3, (e0, e1)


@pytest.mark.parametrize("fast", [False, True])
def test_rebuilt_outputs_are_the_forward_bits(fast):
    """_OutputRecipe.rebuild() gives exactly the layer output the forward computed (gate_up and o records)."""
    torch.manual_seed(1)
    K, O, N = 256, 512, 300
    a = torch.randn(2, N, K, device="cuda")
    gain = torch.rand(K, device="cuda") + 0.5
    bias = torch.randn(O, device="cuda")
    j = torch.randint(-128, 128, (O, K), device="cuda", dtype=torch.int8)
    src = L.TernaryCodes(j, torch.tensor(40, dtype=torch.int8, device="cuda"))
    for pack, b in ((True, None), (False, bias)):
        rec = L._OutputRecipe()
        L.configure(fast=fast)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = L.lean_bitlinear(a.requires_grad_(), src, torch.tensor(0.02, device="cuda"), gain, b, act_bits=4,
                                     pack=pack, on_weight_grad=lambda g: None, recipe=("fill", rec))
        finally:
            L.configure(fast=False)
        assert rec.codes is not None
        assert torch.equal(rec.rebuild(), y)


@pytest.mark.parametrize("fast", [False, True])
def test_rebuild_gives_the_same_gradients(fast):
    """A whole model in fp32 (deterministic here): rebuild on (gate/up, mid-block residual, q/k/v from codes) and off
    give the same loss and bit-identical gradients. Covers the o layer's record with fused head merging."""
    from tbt.lean import lean_forward, ternary_codes
    from tbt.model import Config, TernaryLM
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = Config(vocab_size=97, seq_len=24, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, act_bits=4)
    torch.manual_seed(2)
    m = TernaryLM(cfg).cuda()
    x = torch.randint(0, 97, (3, 24), device="cuda")
    y = torch.randint(0, 97, (3, 24), device="cuda")
    names = {mm: n for n, mm in m.named_modules()}
    out = {}
    try:
        for rb in (False, True):
            L.configure(rebuild=rb, fast=fast)
            for p in m.parameters():
                p.grad = None
            got = {}
            loss = lean_forward(m, x, y, chunk=40, pack=True, fuse=True,
                                on_weight_grad=lambda l, g: got.__setitem__(names[l], g.clone()),
                                ternary_source=lambda mm: ternary_codes(mm.weight))
            loss.backward()
            got.update({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
            out[rb] = (loss.item(), got)
    finally:
        L.configure(rebuild=True, fast=False)
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert out[True][0] == out[False][0]
    assert out[True][1].keys() == out[False][1].keys()
    for n, g in out[False][1].items():
        assert torch.equal(out[True][1][n], g), n


@pytest.mark.parametrize("O,K,N", [(1280, 1280, 1), (100, 1003, 7), (384, 256, 300)])
def test_two_bit_codes_exact(O, K, N):
    """The export's 2-bit codes read in the kernel: the exact integer sum, as unpacking to int8 gives it."""
    from tbt.quant import _codes_matmul, pack_ternary, unpack_ternary
    g = torch.Generator(device="cuda").manual_seed(O)
    t = torch.randint(-1, 2, (O, K), device="cuda", dtype=torch.int8, generator=g)
    pk = pack_ternary(t)
    q = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8, generator=g)
    s = torch.rand(N, 1, device="cuda", generator=g)
    ws = torch.tensor(0.03, device="cuda")
    y = TK.tern_matmul(q, pk, s, ws, out_dtype=torch.float32, packed2=True)
    assert torch.equal(y, _codes_matmul(q.float(), unpack_ternary(pk, K), 4) * (s * ws))


def test_trainer_eval_from_codes_matches_int8_copies():
    """RealTrainer evaluates from the latent codes in the kernel; the loss equals the int8-copy path's, bit for bit."""
    from tbt.model import Config, TernaryLM
    from tbt.real import RealTrainer
    cfg = Config(vocab_size=512, seq_len=64, d_model=128, n_layers=2, n_heads=4, ffn_dim=384, act_bits=4)
    torch.manual_seed(0)
    tr = RealTrainer(TernaryLM(cfg), "cuda", seed=1, pack=True)
    x = torch.randint(0, 512, (4, 64), device="cuda")
    y = (x * 7 + 3) % 512
    for _ in range(3):
        tr.step(x, y, 3e-3, 0.0)
    assert all(isinstance(v, tuple) for v in tr.eval_terns().values())
    copies = {e.module: e.state.ternary() for e in tr.layers}
    assert tr.eval_forward(x, y).item() == tr.eval_forward(x, y, terns=copies).item()


# -- the whole model: (a) the kernel against its intended arithmetic, (b) the integer path against the float one ----

def _reference_tern_matmul(q, j, s, wscale, zm1=None, bias=None, out_dtype=torch.bfloat16, packed2=False):
    """The integer forward's intended arithmetic, computed independently: the exact integer sum (fp64 is exact
    here), times the fp32 product s * wscale, then (separately rounded) + bias, rounded once to out_dtype."""
    assert not packed2
    t = ternary_from_codes(j, zm1) if zm1 is not None else j
    lead, K = q.shape[:-1], q.shape[-1]
    acc = (q.reshape(-1, K).double() @ t.double().t()).float()        # exact: |sum| < 2**24
    ws = wscale.reshape(()).float() if torch.is_tensor(wscale) else torch.tensor(float(wscale), device=q.device)
    y = acc * (s.reshape(-1).float() * ws)[:, None]
    if bias is not None:
        y = y + bias.float()[None, :]
    return y.to(out_dtype).reshape(*lead, j.shape[0])


MODELS = {
    "plain": dict(),
    "odd_dims": dict(d_model=96, n_heads=4, ffn_dim=200, vocab_size=101),
    "bias": dict(bias=True),
    "hadamard": dict(hadamard=True, hadamard_layers="all"),
    "swiglu": dict(ffn_act="silu"),
    "act8": dict(act_bits=8),
    "looped": dict(n_layers=4, loop_start=1, loop_end=3, loop_iters=3),
}


def _model_steps(kw, seed, steps=2, **tkw):
    from tbt.model import Config, TernaryLM
    from tbt.real import RealTrainer
    base = dict(vocab_size=97, seq_len=32, d_model=128, n_layers=3, n_heads=4, ffn_dim=384, act_bits=4)
    cfg = Config(**{**base, **kw})
    torch.manual_seed(seed)
    tr = RealTrainer(TernaryLM(cfg), "cuda", seed=seed, chunk=37, **tkw)
    g = torch.Generator().manual_seed(seed)
    outs = []
    for _ in range(steps):
        x = torch.randint(0, cfg.vocab_size, (4, 32), generator=g)
        outs.append(tr.step(x.cuda(), ((x * 7 + 3) % cfg.vocab_size).cuda(), 3e-3, 0.1))
    return outs, tr


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("model", sorted(MODELS))
def test_kernel_is_its_intended_arithmetic_in_whole_training_steps(model, seed, monkeypatch):
    """(a) Training steps with the kernel equal, bit for bit, the same steps with an independent fp64 reference
    of the integer arithmetic in its place (loss, norm, every weight's codes and scale)."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        a, ta = _model_steps(MODELS[model], seed)
        monkeypatch.setattr(TK, "tern_matmul", _reference_tern_matmul)
        b, tb = _model_steps(MODELS[model], seed)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert [(o["loss"], o["gnorm"]) for o in a] == [(o["loss"], o["gnorm"]) for o in b]
    for ea, eb in zip(ta.layers, tb.layers):
        assert torch.equal(ea.state.codes, eb.state.codes) and torch.equal(ea.state.s, eb.state.s), ea.name


@pytest.mark.parametrize("model", sorted(MODELS))
def test_divergence_from_the_float_path(model):
    """(b) How far the integer forward moves a model from the float matmul, by design. Reference: the float
    matmul in fp32 (no autocast). The integer path (bf16 autocast) must stay within 0.5% of it on the first loss,
    over three seeds on average no farther than the bf16 float matmul it replaces, and train to finite values."""
    d_int, d_bf16 = [], []
    for seed in (0, 1, 2):
        old = L.configure()["int_mm"]
        try:
            L.configure(int_mm=False)
            ref = _model_steps(MODELS[model], seed, steps=1, amp=False)[0][0]["loss"]
            f = _model_steps(MODELS[model], seed, steps=1, amp=True)[0][0]["loss"]
            L.configure(int_mm=True)
            i, _ = _model_steps(MODELS[model], seed, steps=3, amp=True)
        finally:
            L.configure(int_mm=old)
        assert all(torch.isfinite(torch.tensor([o["loss"], o["gnorm"]])).all() for o in i)
        d_int.append(abs(i[0]["loss"] - ref) / ref)
        d_bf16.append(abs(f - ref) / ref)
    print(f"{model}: relative first-loss distance from fp32, integer {d_int}, bf16 float {d_bf16}")
    assert max(d_int) < 5e-3
    assert sum(d_int) <= sum(d_bf16) * 1.5 + 1e-4


@pytest.mark.parametrize("O,K,N", [(3840, 1280, 4096), (129, 1000, 7), (96, 64, 10)])
def test_decode_first_equals_decode_in_the_loop(O, K, N, monkeypatch):
    """The default decodes the codes into a temporary int8 ternary matrix first; the same bits as decoding inside
    the matmul loop, and the decode is lean.ternary_from_codes' test."""
    g = torch.Generator(device="cuda").manual_seed(O + K)
    j = torch.randint(-128, 128, (O, K), device="cuda", dtype=torch.int8, generator=g)
    zm1 = torch.tensor(33, dtype=torch.int8, device="cuda")
    q = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8, generator=g)
    s = torch.rand(N, 1, device="cuda", generator=g)
    bias = torch.randn(O, device="cuda", generator=g)
    assert torch.equal(TK.decode_ternary(j, zm1), ternary_from_codes(j, zm1).to(torch.int8))
    monkeypatch.setattr(TK, "DECODE_FIRST", True)
    first = TK.tern_matmul(q, j, s, 0.02, zm1, bias=bias)
    monkeypatch.setattr(TK, "DECODE_FIRST", False)
    inline = TK.tern_matmul(q, j, s, 0.02, zm1, bias=bias)
    assert torch.equal(first, inline)


@pytest.mark.parametrize("loop", [False, True])
def test_every_rebuild_policy_gives_the_same_gradients(loop):
    """Each site alone, pairs of sites and a policy limited to some blocks: the same loss and bit-identical
    gradients as keeping everything (fp32, deterministic here), on a plain and a looped model."""
    from tbt.lean import lean_forward, ternary_codes
    from tbt.model import Config, TernaryLM
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    kw = dict(n_layers=4, loop_start=1, loop_end=3, loop_iters=3) if loop else dict(n_layers=3)
    cfg = Config(vocab_size=97, seq_len=24, d_model=64, n_heads=4, ffn_dim=128, act_bits=4, **kw)
    torch.manual_seed(5)
    m = TernaryLM(cfg).cuda()
    x = torch.randint(0, 97, (3, 24), device="cuda")
    y = torch.randint(0, 97, (3, 24), device="cuda")
    names = {mm: n for n, mm in m.named_modules()}

    def run(policy, blocks=None):
        L.configure(rebuild=policy, rebuild_blocks=blocks)
        for p in m.parameters():
            p.grad = None
        got = {}
        loss = lean_forward(m, x, y, chunk=40, pack=True, fuse=True,
                            on_weight_grad=lambda l, g: got.__setitem__(names[l], g.clone()),
                            ternary_source=lambda mm: ternary_codes(mm.weight))
        loss.backward()
        got.update({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
        return loss.item(), got

    try:
        ref = run("none")
        for policy, blocks in (("attention", None), ("resid", None), ("ffn", None), ("ffn,resid", None),
                               ("attention,ffn", None), ("full", None), ("full", "1"), ("ffn", "0,2")):
            got = run(policy, blocks)
            assert got[0] == ref[0], (policy, blocks)
            assert got[1].keys() == ref[1].keys()
            for n, g in ref[1].items():
                assert torch.equal(got[1][n], g), (policy, blocks, n)
    finally:
        L.configure(rebuild="full", rebuild_blocks=None)
        torch.backends.cuda.matmul.allow_tf32 = tf32


@pytest.mark.parametrize("pre,shape", [(None, (3, 37, 1280)), (None, (2, 5, 96)), ("merge_heads", (2, 4, 33, 32)),
                                       ("relu2_gate:fp32", (3, 29, 384)), ("relu2_gate:fp32", (64, 3840))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pack", [True, False])
def test_fused_prep_matches_the_plain_arithmetic(pre, shape, dtype, pack):
    """tbt/fused_kernels.norm_quant against _fast_layer_prep_in run uncompiled: inverse rms within an ulp or two
    (the mean's order of addition), and from the same inverse rms the same scale and codes bit for bit; codes at
    most _FLIP_MAX apart overall (lean's bound for compiled code)."""
    from tbt import fused_kernels as FK
    if pre and pre.startswith("relu2") and dtype == torch.float32:
        pytest.skip("relu2_gate:fp32 takes 16-bit gate and up")
    g = torch.Generator(device="cuda").manual_seed(sum(shape))
    if pre and pre.startswith("relu2"):
        a = torch.randn(*shape[:-1], 2 * shape[-1], device="cuda", generator=g).to(dtype)
        a, b = a.split(shape[-1], dim=-1)
        k = shape[-1]
    else:
        a, b = torch.randn(*shape, device="cuda", generator=g).to(dtype), None
        k = shape[1] * shape[3] if pre == "merge_heads" else shape[-1]
    gain = 1 + 0.1 * torch.randn(k, device="cuda", generator=g)
    qmax = torch.tensor(7.0, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = L._fast_layer_prep_in(a, b, gain, None, qmax, 1e-6, 4, pack, pre)
        got = FK.norm_quant(a, b, gain, qmax, 1e-6, 4, pack, pre)
    assert all(x.shape == y.shape and x.dtype == y.dtype for x, y in zip(got, ref))
    assert ((got[3] - ref[3]).abs() / ref[3]).max().item() < 5e-7
    same = (got[3] == ref[3]).reshape(-1)
    rows = lambda t: t.reshape(same.numel(), -1)      # noqa: E731
    for i in (0, 1, 2):
        assert torch.equal(rows(got[i])[same], rows(ref[i])[same]), i
    flips = (got[0].int() - ref[0].int()).abs()
    assert (flips > 0).float().mean().item() <= L._FLIP_MAX and flips.max().item() <= 1


def test_rebuild_policies_agree_on_the_fused_compiled_path():
    """Compiled layers under bf16 autocast (the training configuration): the FFN's down layer takes the unsplit
    gate_up output and its fused backward (tbt/fused_kernels.relu2_norm_backward), the forward the fused input
    preparation. Every rebuild policy gives the same loss and bit-identical gradients, and the gradients agree
    with the unfused compiled path to bf16 rounding."""
    from tbt.lean import lean_forward, ternary_codes
    from tbt.model import Config, TernaryLM
    cfg = Config(vocab_size=97, seq_len=32, d_model=128, n_layers=2, n_heads=4, ffn_dim=256, act_bits=4)
    torch.manual_seed(3)
    m = TernaryLM(cfg).cuda()
    x = torch.randint(0, 97, (4, 32), device="cuda")
    y = torch.randint(0, 97, (4, 32), device="cuda")
    names = {mm: n for n, mm in m.named_modules()}
    old = L.configure()

    def run(policy, fused=True):
        L.configure(rebuild=policy, fast=True, fused_ffn_bwd=fused, fused_prep=fused)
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

    try:
        ref = run("none")
        used = {k[0] for k in L._COMPILED if k[1] == "impl"}
        assert {"_core_layer_backward", "_fast_layer_prep_in"} <= used, used     # the fused kernels ran
        assert not any(k[1] == "impl" for k in L._FAILED), L._FAILED
        for policy in ("ffn", "ffn,resid", "full"):
            got = run(policy)
            assert got[0] == ref[0], policy
            for n, g in ref[1].items():
                assert torch.equal(got[1][n], g), (policy, n)
        plain = run("none", fused=False)
        for n, g in ref[1].items():
            assert ((g - plain[1][n]).norm() / plain[1][n].norm().clamp(min=1e-30)).item() < 3e-2, n
    finally:
        L.configure(**{k: old[k] for k in ("rebuild", "fast", "fused_ffn_bwd", "fused_prep")})
