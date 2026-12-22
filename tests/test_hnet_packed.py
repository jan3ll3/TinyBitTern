"""CPU checks of the packed byte H-Net (tbt/hnet_packed.py): the parameter formula, the moving-average scan, document
isolation and causality, exact loop / block recomputation, the boundary budget and its bound per row, padding,
and the save / load / export round trip. Every trainer here is built on the CPU, also on a machine with a GPU."""
import copy

import pytest
import torch

from tbt import lean
from tbt.hnet_packed import (PRETRAIN_FORMAT, HNetArch, HNetTrainer, Packed, _budget, build_model, chunk_bound,
                             load_export, scan, worst_case_docs)

TINY = dict(name="tiny", d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, ffn_dim=384, loop_start=1, loop_end=3,
            loop_iters=2, core_window=8, global_blocks="3", d_enc=64, enc_layers=1, dec_layers=1, enc_heads=2,
            enc_window=32)


def _trainer(arch_kw=None, **kw):
    lean.configure(fast=False, int_mm=True, rebuild="full", grad_mm="bf16")
    arch = HNetArch(**{**TINY, **(arch_kw or {})})
    tr = HNetTrainer(build_model(arch, seed=0), arch, device="cpu", amp=False, clip_patience=10 ** 8, **kw)
    assert tr.device.type == "cpu"
    return tr


def test_param_formula_and_paired_reference():
    arch = HNetArch(**TINY)
    assert sum(p.numel() for p in build_model(arch).parameters()) == arch.param_counts()["total"]
    assert HNetArch().param_counts()["total"] == 322_670_976          # the paired run's logged count


def test_scan_matches_recurrence_with_resets():
    torch.manual_seed(0)
    z = torch.randn(1, 150, 3, dtype=torch.float64)
    p = torch.rand(1, 150, dtype=torch.float64) * .8 + .1
    p[0, [0, 64, 99]] = 1
    y, v, ref = scan(z, p), torch.zeros(3, dtype=torch.float64), []
    for k in range(150):
        v = p[0, k] * z[0, k] + (1 - p[0, k]) * v
        ref.append(v)
    torch.testing.assert_close(y[0], torch.stack(ref))


def test_documents_isolated_and_causal():
    tr = _trainer()
    torch.manual_seed(1)
    xb = torch.randint(1, 255, (2, 96))
    docs = torch.zeros(2, 96, dtype=torch.int32)
    docs[0, 40:] = 1
    docs[1, 70:] = 1
    with torch.no_grad():
        a0 = tr.logits(Packed(xb, docs))
        x2 = xb.clone()
        x2[0, 60] = (x2[0, 60] + 7) % 256
        a1 = tr.logits(Packed(x2, docs))
    assert torch.equal(a0[0, :60], a1[0, :60])        # the other document and the earlier bytes of this one
    assert not torch.equal(a0[0, 60:], a1[0, 60:])
    assert torch.equal(a0[1], a1[1])                  # the other row


def test_recompute_is_exact():
    """Recomputing loop passes (or every block) in backward changes memory, not the training trajectory."""
    out = {}
    for mode in ("none", "loop", "all"):
        tr = _trainer(arch_kw=dict(loop_iters=3), accum=2, accum_bits=8)
        tr.recompute = mode
        g = torch.Generator().manual_seed(3)
        losses = []
        for _ in range(2):
            def micro():
                for _ in range(2):
                    xb = torch.randint(1, 255, (2, 64), generator=g)
                    docs = torch.zeros_like(xb, dtype=torch.int32)
                    docs[:, 30:] = 1
                    yield Packed(xb, docs), xb.roll(-1, 1)
            losses.append(tr.step(micro(), None, 1e-3, 0.1)["loss"])
        with torch.no_grad():
            xb = torch.randint(1, 255, (1, 64), generator=g)
            out[mode] = (losses, tr.logits(Packed(xb, torch.zeros_like(xb, dtype=torch.int32))))
    for mode in ("loop", "all"):
        assert out[mode][0] == out["none"][0]
        assert torch.equal(out[mode][1], out["none"][1])


def test_boundary_budget_bounds_chunks():
    tr = _trainer()
    tr.force_boundaries, tr.boundary_cap = True, 48
    xb = torch.randint(1, 255, (1, 256))
    with torch.no_grad():
        tr.logits(Packed(xb, torch.zeros_like(xb, dtype=torch.int32)))
    kept, rejected = tr.route_stats[:2].tolist()
    assert kept == 96 and rejected == 160             # 48 per 128 bytes


# -- the boundary budget: greedy, causal, per document, bounded per row --------------------------------------------

def _greedy(raw, starts, cap):
    """The rule written as a loop: a candidate at offset j is kept while its document kept fewer than
    1 + floor(cap * j / 128) so far."""
    keep = torch.zeros_like(raw)
    for b in range(raw.shape[0]):
        kept = first = 0
        for t in range(raw.shape[1]):
            if starts[b, t]:
                kept, first = 0, t
            if raw[b, t] and kept < 1 + cap * (t - first) // 128:
                keep[b, t], kept = True, kept + 1
    return keep


@pytest.mark.parametrize("cap", [48, 16, 128, 200])
def test_budget_is_the_greedy_rule(cap):
    g = torch.Generator().manual_seed(cap)
    for _ in range(5):
        raw = torch.rand(3, 300, generator=g) < torch.rand(3, 1, generator=g)
        starts = torch.rand(3, 300, generator=g) < 0.03
        starts[:, 0] = True
        raw |= starts
        assert torch.equal(_budget(raw, starts, cap), _greedy(raw, starts, cap))


def test_short_documents_do_not_multiply_the_chunks():
    """Every byte a candidate: 128 bytes as one document keep 48 chunks; as four documents of 32, not 4 x 32."""
    tr = _trainer()
    tr.force_boundaries, tr.boundary_cap = True, 48
    xb = torch.randint(1, 255, (1, 128))
    got = {}
    for ndoc in (1, 4, 16):
        docs = (torch.arange(128) // (128 // ndoc)).to(torch.int32)[None]
        with torch.no_grad():
            tr.logits(Packed(xb, docs))
        got[ndoc] = tr.core_chunks
        assert tr.core_chunks <= chunk_bound(128, ndoc, 48), (ndoc, tr.core_chunks)
    assert got[1] == 48 and got[4] <= 50 and got[16] <= chunk_bound(128, 16, 48) == 58


@pytest.mark.parametrize("t,n_docs", [(128, 1), (128, 4), (256, 30), (200, 200), (300, 7)])
def test_worst_case_layout_reaches_the_bound(t, n_docs):
    tr = _trainer()
    tr.force_boundaries = True
    xb = torch.randint(1, 255, (1, t))
    with torch.no_grad():
        tr.logits(Packed(xb, worst_case_docs(1, t, n_docs)))
    assert tr.core_chunks == chunk_bound(t, n_docs, tr.boundary_cap)


def test_no_layout_exceeds_the_bound():
    """Random document layouts, every byte a candidate (the most the router can propose)."""
    g = torch.Generator().manual_seed(4)
    tr = _trainer()
    tr.force_boundaries = True
    for _ in range(6):
        t = int(torch.randint(64, 400, (1,), generator=g))
        starts = torch.rand(t, generator=g) < float(torch.rand(1, generator=g)) * 0.3
        starts[0] = True
        docs = (starts.int().cumsum(0) - 1).to(torch.int32)[None]
        with torch.no_grad():
            tr.logits(Packed(torch.randint(1, 255, (1, t), generator=g), docs))
        assert tr.core_chunks <= chunk_bound(t, int(starts.sum()), tr.boundary_cap)


# -- padding --------------------------------------------------------------------------------------------------------

def test_padding_contents_do_not_change_the_loss():
    """The same real bytes, the ignored padding (targets -100, its own segment as pretraining packs it) filled
    differently: the same loss, router loss and routing counters."""
    tr = _trainer()
    g = torch.Generator().manual_seed(1)
    xb = torch.randint(1, 255, (2, 128), generator=g)
    y = xb.roll(-1, 1).clone()
    y[0, 96:], y[1, 50:] = -100, -100
    docs = torch.zeros_like(xb, dtype=torch.int32)
    docs[0, 96:], docs[1, 50:] = 1, 1
    out = []
    for fill in range(3):
        x2 = xb.clone()
        pad = y == -100
        x2[pad] = 0 if fill == 0 else torch.randint(1, 255, (int(pad.sum()),), generator=torch.Generator().manual_seed(fill))
        loss = tr._forward(Packed(x2, docs), y)
        out.append((loss.item(), tr.aux.item(), tr.route_stats.tolist()))
    assert out[0] == out[1] == out[2], out
    assert out[0][2][3] == int((y != -100).sum())                     # bytes counted: those with a target


# -- save, load, export ---------------------------------------------------------------------------------------------

def _micro(g):
    for _ in range(2):
        xb = torch.randint(1, 255, (2, 64), generator=g)
        docs = torch.zeros_like(xb, dtype=torch.int32)
        docs[:, 40:] = 1
        yield Packed(xb, docs), xb.roll(-1, 1)


def _probe():
    xb = torch.randint(1, 255, (1, 64), generator=torch.Generator().manual_seed(9))
    return Packed(xb, torch.zeros_like(xb, dtype=torch.int32))


def test_save_load_continues_the_same_run(tmp_path):
    tr = _trainer(accum=2, accum_bits=8)
    tr.boundary_cap = 40
    tr.step(_micro(torch.Generator().manual_seed(0)), None, 1e-3, 0.1)
    tr.save(tmp_path / "ck.pt")
    back = HNetTrainer.load(tmp_path / "ck.pt")
    assert back.arch == tr.arch and back.boundary_cap == 40 and back.steps_done == tr.steps_done
    assert torch.equal(back.logits(_probe()), tr.logits(_probe()))
    a = tr.step(_micro(torch.Generator().manual_seed(5)), None, 1e-3, 0.1)["loss"]
    b = back.step(_micro(torch.Generator().manual_seed(5)), None, 1e-3, 0.1)["loss"]
    assert a == b
    assert torch.equal(back.logits(_probe()), tr.logits(_probe()))


def test_load_reads_a_pretraining_checkpoint():
    """A pretraining run's checkpoint ({"format": tbt-hnet-pretrain-v1, "arch", "trainer": the trainer's dict without
    the "hnet" entry, as runs saved before it existed}) loads, alone or as a bare trainer dict with arch=."""
    tr = _trainer()
    tr.step(Packed(*_probe()), _probe().bytes.roll(-1, 1), 1e-3, 0.1)
    old = {k: v for k, v in tr.state_dict().items() if k != "hnet"}
    for ck, kw in (({"format": PRETRAIN_FORMAT, "arch": tr.arch.to_dict(), "trainer": old, "progress": {}}, {}),
                   (old, {"arch": tr.arch})):
        back = HNetTrainer.load(copy.deepcopy(ck), **kw)
        assert torch.equal(back.logits(_probe()), tr.logits(_probe()))
    with pytest.raises(ValueError, match="arch="):
        HNetTrainer.load(copy.deepcopy(old))


def test_export_round_trip(tmp_path):
    tr = _trainer()
    tr.step(Packed(*_probe()), _probe().bytes.roll(-1, 1), 1e-3, 0.1)
    tr.export(tmp_path / "ex.pt")
    model = torch.load(tmp_path / "ex.pt", weights_only=True)["model"]
    assert set(tr.extra_fp) <= set(model)                           # the router and projections are in it
    ex = load_export(tmp_path / "ex.pt", amp=False)
    assert torch.equal(ex.logits(_probe()), tr.logits(_probe()))
    with pytest.raises(RuntimeError):
        ex.step(Packed(*_probe()), _probe().bytes, 1e-3, 0.1)


def test_toy_example_runs(capsys):
    """examples/hnet_toy.py, a few steps: training, the save / load / export round trip, sampling (CPU)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import hnet_toy
    hnet_toy.main(["--steps", "3", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "reloaded logits equal True, next update equal True, exported logits equal True" in out
