"""Grouped-query and windowed attention through the training paths on CUDA (lean, rebuild, compiled layers,
integer forward, looped core): losses agree with the model's own forward, gradients with the fp32 eager path,
and the rebuild policies stay bit-identical."""
import pytest
import torch

import tbt.lean as L
from tbt import tern_kernels as TK
from tbt.model import Config, TernaryLM
from tbt.real import RealTrainer

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and TK.triton is not None), reason="CUDA + Triton")]


def _cfg():
    return Config(vocab_size=97, seq_len=256, d_model=256, n_layers=4, n_heads=4, ffn_dim=512, act_bits=4,
                  n_kv_heads=1, window=64, global_blocks="3", loop_start=1, loop_end=3, loop_iters=2)


def _grads(fast, int_mm, amp, rebuild="full"):
    old = L.configure()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    L.configure(fast=fast, int_mm=int_mm, rebuild=rebuild)
    try:
        torch.manual_seed(0)
        tr = RealTrainer(TernaryLM(_cfg()), "cuda", seed=3, amp=amp, chunk=37)
        g = torch.Generator().manual_seed(1)
        x = torch.randint(0, 97, (2, 256), generator=g).cuda()
        y = ((x * 7 + 3) % 97)
        loss, held = tr.gradients(x, y)
        ev = tr.eval_forward(x, y).item()
        return loss, ev, held, tr
    finally:
        L.configure(**{k: old[k] for k in ("fast", "int_mm", "rebuild")})
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _rel(a, b):
    return (sum(((a[n].float() - b[n].float()) ** 2).sum() for n in b) ** 0.5
            / sum((b[n].float() ** 2).sum() for n in b) ** 0.5).item()


@pytest.mark.parametrize("kv,window", [(1, 0), (2, 64), (4, 64)])
def test_flex_attention_gradients_against_fp32_reference(kv, window):
    """attend on CUDA in bf16 (FlexAttention: shared kv heads, block-sparse window) against masked fp32 SDPA with
    repeated kv heads: outputs and all three gradients within bf16 rounding."""
    from tbt.model import attend
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(2, 8, 256, 64, device="cuda", generator=g)
    k, v = (torch.randn(2, kv, 256, 64, device="cuda", generator=g) for _ in range(2))
    dy = torch.randn(2, 8, 256, 64, device="cuda", generator=g)
    i = torch.arange(256, device="cuda")
    mask = (i[:, None] >= i[None, :]) & ((i[:, None] - i[None, :] < window) if window else True)
    ins = [t.clone().requires_grad_() for t in (q, k, v)]
    ref = torch.nn.functional.scaled_dot_product_attention(ins[0], ins[1].repeat_interleave(8 // kv, 1),
                                                           ins[2].repeat_interleave(8 // kv, 1), attn_mask=mask)
    gr = torch.autograd.grad(ref, ins, dy)
    hb = [t.to(torch.bfloat16).requires_grad_() for t in (q, k, v)]
    y = attend(*hb, window)
    gh = torch.autograd.grad(y, hb, dy.to(torch.bfloat16))
    for a, b in [(y, ref)] + list(zip(gh, gr)):
        assert ((a.float() - b).norm() / b.norm()).item() < 1e-2


def test_gqa_window_training_paths_agree():
    """Same precision (bf16 autocast, integer forward), eager against compiled layers: the gradients agree as
    closely as they do for plain multi-head attention (the control). Across precisions they do not, for MHA either:
    at a random initialisation the 4-bit activation codes flip between fp32 and bf16 (measured ~50% gradient
    difference with MHA), so that comparison bounds nothing."""
    ref_loss, ref_ev, _, _ = _grads(fast=False, int_mm=False, amp=False)
    # the eval forward is its own implementation; it differs from the training forward by ~5e-4 with plain
    # multi-head attention too (measured), so this bounds the new attention, not that difference
    assert abs(ref_loss - ref_ev) < 1e-3 * ref_loss
    l0, _, g0, tr = _grads(fast=False, int_mm=True, amp=True)
    l1, _, g1, _ = _grads(fast=True, int_mm=True, amp=True)
    assert abs(l0 - ref_loss) < 3e-3 * ref_loss and abs(l1 - ref_loss) < 3e-3 * ref_loss
    assert tuple(tr._by_module[tr.model.blocks[0].attn.qkv].state.shape) == (256 + 2 * 64, 256)   # q + 1 kv head
    global _cfg
    keep = _cfg
    try:
        _cfg = lambda: Config(**{**keep().to_dict(), "n_kv_heads": 0, "window": 0, "global_blocks": ""})  # noqa: E731
        m0, m1 = _grads(fast=False, int_mm=True, amp=True)[2], _grads(fast=True, int_mm=True, amp=True)[2]
    finally:
        _cfg = keep
    assert _rel(g1, g0) < max(3e-2, 2 * _rel(m1, m0)), (_rel(g1, g0), _rel(m1, m0))


def test_gqa_window_rebuild_policies_bit_identical():
    a = _grads(fast=True, int_mm=True, amp=True, rebuild="full")
    b = _grads(fast=True, int_mm=True, amp=True, rebuild="none")
    assert a[0] == b[0]
    for n in a[2]:
        assert torch.equal(a[2][n], b[2][n]), n
