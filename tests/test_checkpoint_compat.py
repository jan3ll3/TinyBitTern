"""Checkpoint compatibility: older checkpoints, devices, changed recipes on resume, looped export, repeated resume."""
from __future__ import annotations

import pytest
import torch

from tbt.real import RealTrainer, load_exported
from test_review_trainer import batch, cfg_of, same_state, twin

# keys 0.1.2 added to a checkpoint; a 0.1.1 checkpoint has none of them
NEW_TOP = ("accum_gen", "tokens_seen", "micro_batches_seen")
NEW_HYPER = ("accum", "accum_bits", "one_pass_clip")
NEW_CLIP = ("exact_steps", "one_pass_exact_steps", "inexact_steps")


def as_old(sd):
    sd = dict(sd)
    for k in NEW_TOP:
        sd.pop(k, None)
    sd["hyper"] = {k: v for k, v in sd["hyper"].items() if k not in NEW_HYPER}
    sd["cfg"] = {k: v for k, v in sd["cfg"].items() if not k.startswith("loop_")}
    sd["clip"] = {k: v for k, v in sd["clip"].items() if k not in NEW_CLIP}
    return sd


def test_a_0_1_1_checkpoint_loads_and_trains_as_the_current_one(tmp_path):
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(1)
    tr = twin(cfg, clip_passes="two", one_pass_clip=False)
    for _ in range(3):
        tr.step(*batch(cfg, gen), 1e-3, 0.1)
    tr.save(tmp_path / "new.pt")
    sd = torch.load(tmp_path / "new.pt", weights_only=True)
    torch.save(as_old(sd), tmp_path / "old.pt")
    new, old = RealTrainer.load(str(tmp_path / "new.pt")), RealTrainer.load(str(tmp_path / "old.pt"))
    same_state(new, old)
    assert old.tokens_seen is None and old.micro_batches_seen == 3
    assert (old.clip.exact_steps, old.clip.two_pass_steps, old.clip.inexact_steps) == (3, 3, 0)
    # without the key, one_pass_clip is the default (True): the same update as the two passes it replaces
    assert old.one_pass_clip and not new.one_pass_clip
    x, y = batch(cfg, gen)
    a, b = new.step(x, y, 1e-3, 0.1), old.step(x, y, 1e-3, 0.1)
    assert a["loss"] == b["loss"] and a["gnorm"] == b["gnorm"]


def test_recipe_changes_on_load():
    """Accumulation, its precision and the clip implementation can change on resume; the layout cannot."""
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(2)
    tr = twin(cfg)
    tr.step(*batch(cfg, gen), 1e-3, 0.1)
    sd = tr.state_dict()
    for over in (dict(accum=2, accum_bits=8), dict(accum=2, accum_bits=4), dict(one_pass_clip=False),
                 dict(clip_passes="one"), dict(grad_clip=0.5)):
        b = RealTrainer.load({k: (dict(v) if isinstance(v, dict) else v) for k, v in sd.items()}, **over)
        for k, v in over.items():
            assert b.hyper[k] == v, k
        x, y = batch(cfg, gen, b=4)
        xx, yy = (x, y) if b.accum == 1 else (list(x.chunk(2)), list(y.chunk(2)))
        out = b.step(xx, yy, 1e-3, 0.1)
        assert torch.isfinite(torch.tensor(out["loss"])) and b.micro_batches_seen == 1 + b.accum
    with pytest.raises((ValueError, TypeError, AssertionError)):
        RealTrainer.load(dict(sd), lat_bits=sd["hyper"]["lat_bits"] + 2)


def test_repeated_resume_is_the_uninterrupted_run(tmp_path):
    cfg = cfg_of(loop_start=0, loop_end=2, loop_iters=2)
    data = [batch(cfg, torch.Generator().manual_seed(i)) for i in range(6)]
    straight = twin(cfg, clip_passes="two")
    for x, y in data:
        straight.step(x, y, 1e-3, 0.1)
    tr = twin(cfg, clip_passes="two")
    for i, (x, y) in enumerate(data):
        tr.step(x, y, 1e-3, 0.1)
        tr.save(tmp_path / "ck.pt")
        tr = RealTrainer.load(str(tmp_path / "ck.pt"))
    same_state(straight, tr)
    assert tr.tokens_seen == straight.tokens_seen and tr.micro_batches_seen == straight.micro_batches_seen == 6
    assert tr.clip.state_dict() == straight.clip.state_dict()


def test_looped_export_keeps_the_loop(tmp_path):
    cfg = cfg_of(n_layers=3, loop_start=1, loop_end=2, loop_iters=3)
    gen = torch.Generator().manual_seed(4)
    tr = twin(cfg, amp=False)                       # fp32 eval, as the export runs on the CPU
    tr.step(*batch(cfg, gen), 1e-3, 0.1)
    tr.export(tmp_path / "p.pt")
    m = load_exported(str(tmp_path / "p.pt"))
    assert (m.cfg.loop_start, m.cfg.loop_end, m.cfg.loop_iters) == (1, 2, 3)
    x, _ = batch(cfg, gen)
    assert torch.allclose(m(x)[0].float(), tr.eval_forward(x).float(), atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cpu_and_cuda_checkpoints_cross_over(tmp_path):
    cfg = cfg_of()
    gen = torch.Generator().manual_seed(5)
    tr = twin(cfg)
    tr.step(*batch(cfg, gen), 1e-3, 0.1)
    tr.save(tmp_path / "cpu.pt")
    before = torch.cuda.memory_allocated()
    again = RealTrainer.load(str(tmp_path / "cpu.pt"), device="cpu")     # a CPU load allocates nothing on the GPU
    assert torch.cuda.memory_allocated() == before
    g = RealTrainer.load(str(tmp_path / "cpu.pt"), device="cuda")
    for ea, eb in zip(again.layers, g.layers):
        assert torch.equal(ea.state.codes, eb.state.codes.cpu())
    x, y = batch(cfg, gen)
    out = g.step(x.cuda(), y.cuda(), 1e-3, 0.1)
    assert torch.isfinite(torch.tensor(out["loss"]))
    g.save(tmp_path / "cuda.pt")
    back = RealTrainer.load(str(tmp_path / "cuda.pt"), device="cpu")
    for ea, eb in zip(back.layers, g.layers):
        assert torch.equal(ea.state.codes, eb.state.codes.cpu())
    assert back.tokens_seen == g.tokens_seen
    back.step(x, y, 1e-3, 0.1)
