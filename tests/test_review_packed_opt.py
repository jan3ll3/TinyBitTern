"""Regression tests for review findings in tbt/packed_opt.py (CPU only, small tensors)."""
import pytest
import torch

from tbt.packed_opt import PackedAdamW, PackedTernaryState


def _state(shape=(64, 96), seed=0, **kw):
    torch.manual_seed(seed)
    return PackedTernaryState.from_latent(torch.randn(shape) * 0.02, generator=torch.Generator().manual_seed(seed), **kw)


def test_packed_adamw_scalar_weight_decay_from_a_schedule():
    opt = PackedAdamW([_state(seed=1), _state((32, 128), seed=2)], lr=1e-3, weight_decay=0.1)
    opt.weight_decay = 0.05                                  # as with a param group
    assert opt.weight_decay == [0.05, 0.05]
    opt.step([torch.randn(64, 96) * 1e-3, torch.randn(32, 128) * 1e-3])
    opt.weight_decay = [0.0, 0.1]
    assert opt.weight_decay == [0.0, 0.1]
    with pytest.raises(ValueError):
        opt.weight_decay = [0.1]
    opt.load_state_dict({"lr": 2e-3, "weight_decay": 0.2, "states": [st.state_dict() for st in opt.states]})
    assert opt.lr == 2e-3 and opt.weight_decay == [0.2, 0.2]


def test_plain_step_takes_up_a_pending_rebuild():
    """A rebuild left pending by a fast/chunked step (or a checkpoint) is done by the next plain step and
    cleared, not left to fire later against another g_ref."""
    st = _state()
    st.pending_rebuild = True
    st.regrid_tol = 1e9                                      # the plain step's own check would never rebuild
    st.step(torch.randn(64, 96) * 1e-3, 1e-3)
    assert st.regrids == 1 and not st.pending_rebuild
    st.step(torch.randn(64, 96) * 1e-3, 1e-3)
    assert st.regrids == 1 and not st.pending_rebuild


def test_rebuild_step_is_bounded_with_chunk_none():
    """A deferred rebuild step with chunk=None works rebuild_chunk weights at a time (no whole-tensor fp32
    temporaries); the histogram gives the same grid step however it is chunked."""
    st = _state(fast=True)
    assert st.chunk is None
    assert torch.equal(st._step_from_codes(None), st._step_from_codes(256))
    st.rebuild_chunk = 1024
    sizes = []
    orig = st._update

    def spy(g, lr, b0, b1, consume_grad):
        sizes.append(g.numel())
        return orig(g, lr, b0, b1, consume_grad)

    st._update = spy
    st.pending_rebuild = True
    st.step(torch.randn(64, 96) * 1e-3, 1e-3)
    assert st.regrids == 1 and not st.pending_rebuild
    assert len(sizes) == 64 * 96 // 1024 and max(sizes) == 1024
    sizes.clear()
    st.step(torch.randn(64, 96) * 1e-3, 1e-3)                # no rebuild: whole tensor, as before
    assert sizes == [64 * 96]


def test_load_state_dict_rejects_another_layout():
    f32 = _state(scale_dtype=torch.float32)
    bf16 = _state(seed=3)
    before = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bf16.state_dict().items()}
    with pytest.raises(ValueError, match="v_scale|m_scale"):
        bf16.load_state_dict(f32.state_dict())
    for k, v in bf16.state_dict().items():                   # nothing was taken over
        assert (torch.equal(v, before[k]) if torch.is_tensor(v) else v == before[k]), k
    with pytest.raises(ValueError, match="m_q|m_scale"):
        _state(betas=(0.0, 0.95)).load_state_dict(_state().state_dict())
    with pytest.raises(ValueError, match="codes"):
        _state(lat_bits=4).load_state_dict(_state(lat_bits=8).state_dict())
    with pytest.raises(ValueError, match="lat_bits=4"):      # fewer bits, same int8 codes: caught by lat_bits
        _state(lat_bits=8).load_state_dict(_state(lat_bits=4).state_dict())
    old = {k: v for k, v in _state(lat_bits=8).state_dict().items() if k != "lat_bits"}
    with pytest.raises(ValueError, match="outside"):         # a dict without lat_bits: by the codes' range
        _state(lat_bits=4).load_state_dict(old)
    same = _state(seed=4)
    sd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bf16.state_dict().items()}
    same.load_state_dict(sd)
    assert torch.equal(same.codes, bf16.codes) and torch.equal(same.v_scale, bf16.v_scale)


def test_packed_adamw_load_checks_every_state_first():
    """A bad dict for a later state raises before any earlier state, lr or weight decay is changed."""
    opt = PackedAdamW([_state(seed=1), _state((32, 128), seed=2)], lr=1e-3, weight_decay=0.1)
    before = [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.state_dict().items()} for st in opt.states]
    src = PackedAdamW([_state(seed=5), _state((32, 128), seed=6, scale_dtype=torch.float32)], lr=5e-3,
                      weight_decay=0.3)
    with pytest.raises(ValueError, match="scale"):
        opt.load_state_dict(src.state_dict())
    assert opt.lr == 1e-3 and opt.weight_decay == [0.1, 0.1]
    for st, b in zip(opt.states, before):
        for k, v in st.state_dict().items():
            assert (torch.equal(v, b[k]) if torch.is_tensor(v) else v == b[k]), k
    with pytest.raises(ValueError, match="weight_decay"):
        opt.load_state_dict({"lr": 5e-3, "weight_decay": [0.1], "states": [st.state_dict() for st in opt.states]})
    assert opt.lr == 1e-3
