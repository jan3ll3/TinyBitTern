"""autotune.py's rebuild ladder and memory model, and rebuild policies through train_real (CPU)."""
import pytest

import autotune as A
from tbt import lean as L


def test_rebuild_ladder_gives_up_the_cheapest_site_first():
    lad = A.rebuild_ladder(20)
    assert lad[0] == ("none", None, {})
    assert lad[-1][0] == "full"
    assert [x[:2] for x in lad[1:4]] == [("ffn", "0-4"), ("ffn", "0-9"), ("ffn", "0-14")]
    assert ("ffn", None) in [x[:2] for x in lad] and ("ffn+resid", None) in [x[:2] for x in lad]
    kept = [sum(1 - r.get(s, 0) for s in A.REBUILD_ORDER) for *_, r in lad]
    assert kept == sorted(kept, reverse=True)           # each step rebuilds more
    for sites, blocks, _ in lad:                         # every policy parses
        L.rebuild_sites(sites.replace("+", ","))
        L.rebuild_block_set(blocks)


def test_memory_model_adds_the_kept_sites():
    class T(A.Tuner):
        def __init__(self):
            pass
    t = T()
    t.model = dict(d_model=1280, ffn_dim=3840, n_layers=20, loop_start=0, loop_end=0, loop_iters=1)
    t.a = type("a", (), {"seq_len": 512})()
    t.act_per_seq = 100
    assert t.seq_cost() == 100 and t.seq_cost({s: 1.0 for s in A.REBUILD_ORDER}) == 100
    none = t.seq_cost({})
    # measured at 490M, batch 16: none allocates 4.22 GiB more than full (16 sequences); the model's 5% is the
    # allocator's rounding from allocated to reserved
    assert abs((none - 100) / 1.05 * 16 / 2 ** 30 - 4.22) < 0.15
    assert t.seq_cost({"ffn": 0.5}) == pytest.approx(100 + (none - 100 - (15360 * 0.5 * 20 * 512 * 1.05)))
    t.model.update(loop_start=1, loop_end=3, loop_iters=3)
    assert A.block_calls(t.model) == 24


@pytest.mark.parametrize("spec,want", [("full", {"attention", "resid", "ffn"}), ("on", {"attention", "resid", "ffn"}),
                                       ("none", set()), ("off", set()), ("ffn,resid", {"ffn", "resid"}),
                                       ("ffn+attn", {"ffn", "attention"}), (True, {"attention", "resid", "ffn"})])
def test_rebuild_sites(spec, want):
    assert L.rebuild_sites(spec) == frozenset(want)


def test_rebuild_site_names_are_checked():
    with pytest.raises(ValueError):
        L.rebuild_sites("ffn,mlp")
    assert L.rebuild_block_set("0-2,5") == frozenset({0, 1, 2, 5})
    assert L.rebuild_block_set("all") is None


def test_rebuild_stage_plans_the_frontier():
    """Each batch gets the least rebuilding policy that fits, and the fastest batch also its next whole-site
    steps (less memory); 'full' is stage B's own measurement."""
    calls = []

    class T(A.Tuner):
        def __init__(self):
            self.results, self.notes = [], []
            self.t0 = 0

        def affordable(self, n=1):
            return True

        def fixed(self):
            return False

        def measure(self, label, batches, stage, **over):
            calls.append((batches[0], over["rebuild"], over["rebuild_blocks"]))
            return []

    t = T()
    t.model = dict(d_model=1280, ffn_dim=3840, n_layers=20, loop_start=0, loop_end=0, loop_iters=1)
    t.a = type("a", (), dict(seq_len=512, batches=[8, 16, 32], objective="throughput", headroom_gb=0.5))()
    t.budget_bytes, t.persistent, t.act_per_seq = 14 * 2 ** 30, 2 ** 30, 291 * 2 ** 20
    best = {"ok": True, "fits": True, "stage": "B", "tok_per_s": 1.0, "peak_reserved": 1, "config": {"batch": 16, "accum": 1}}
    t.results = [best]
    t.stage_rebuild(1)
    assert (8, "none", None) in calls and (16, "none", None) in calls
    assert (16, "ffn", None) in calls and (16, "ffn+resid", None) in calls
    assert all(s != "full" for _, s, _ in calls)
    b32 = [c for c in calls if c[0] == 32]
    assert b32 and b32[0][1] not in ("none",)            # 32 sequences without any rebuild do not fit 14 GiB
