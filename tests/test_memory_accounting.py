"""Memory accounting (CUDA): the measured transient memory of a gradient add against add_workspace_bytes, per
layout and per backend (fused kernels and the PyTorch path), the sums' exact storage with block padding, and the
trainer's step_memory against what a step holds."""
from __future__ import annotations

import pytest
import torch

import tbt.accum as A
from tbt.accum import GradAccumulator, add_workspace_bytes, storage_bytes

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]

LAYOUTS = {
    "contiguous": lambda: torch.randn(1280, 3840, device="cuda"),
    "transposed": lambda: torch.randn(3840, 1280, device="cuda").t(),
    "3d_noncontiguous": lambda: torch.randn(20, 64, 3840, device="cuda").transpose(0, 1),
    "bf16_contiguous": lambda: torch.randn(1280, 3840, device="cuda", dtype=torch.bfloat16),
}


def _measure(g, bits, kernels):
    old = A.KERNELS
    A.KERNELS = kernels
    try:
        acc = GradAccumulator(g.shape, bits=bits, device="cuda", seed=1)
        acc.add(g)                                   # allocates the sum and compiles the kernels
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        acc.add(g)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base, acc
    finally:
        A.KERNELS = old


@pytest.mark.parametrize("kernels", [True, False])
@pytest.mark.parametrize("bits", [32, 16, 8, 4])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_add_stays_within_its_workspace_bound(layout, bits, kernels):
    g = LAYOUTS[layout]()
    used, acc = _measure(g, bits, kernels)
    bound = add_workspace_bytes(g, bits)
    print(f"{layout} {bits}-bit {'fused' if kernels else 'pytorch'}: {used / 2**20:.2f} MiB (bound {bound / 2**20:.2f})")
    assert used <= bound + (1 << 20), (used, bound)    # + one allocator granule of slack
    assert acc.nbytes() == storage_bytes(g.numel(), bits)


@pytest.mark.parametrize("numel", [128 * 7, 128 * 7 + 1, 1000003])
@pytest.mark.parametrize("bits", [8, 4])
def test_storage_includes_block_padding(numel, bits):
    acc = GradAccumulator((numel,), bits=bits, device="cuda", seed=0)
    acc.add(torch.randn(numel, device="cuda"))
    assert acc.nbytes() == storage_bytes(numel, bits)
    nblocks = -(-numel // 128)
    assert storage_bytes(numel, bits) == nblocks * (128 if bits == 8 else 64) + 2 * nblocks


@pytest.mark.parametrize("accum", [1, 2])
def test_step_memory_bounds_what_a_step_holds(accum):
    """Peak allocated during a step, above the state, is at least the reported held parts (they are real) and the
    report's parts are what the step can hold beyond activations."""
    from tbt.model import Config, TernaryLM
    from tbt.real import RealTrainer
    cfg = Config(vocab_size=512, seq_len=64, d_model=256, n_layers=4, n_heads=4, ffn_dim=768, act_bits=4)
    torch.manual_seed(0)
    tr = RealTrainer(TernaryLM(cfg), "cuda", seed=0, accum=accum, accum_bits=8)   # auto: exact steps first
    x = torch.randint(0, 512, (4, 64), device="cuda")
    xx, yy = (x, x) if accum == 1 else (list(x.chunk(2)), list(x.chunk(2)))
    tr.step(xx, yy, 1e-3, 0.1)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    tr.step(xx, yy, 1e-3, 0.1)
    peak = torch.cuda.max_memory_allocated() - base
    mem = tr.step_memory()
    held = mem["gradient_sums"] + mem["one_pass_held_gradients"]
    print(f"accum {accum}: peak above state {peak / 2**20:.2f} MiB, report {mem}")
    assert mem["persistent_state"] == tr.stored_bytes()["total"]
    assert peak >= held
    if accum == 1:
        assert mem["one_pass_held_gradients"] == sum(e.state.numel for e in tr.layers) * 2
    else:
        assert mem["one_pass_held_gradients"] == 0 and mem["gradient_sums"] > 0
