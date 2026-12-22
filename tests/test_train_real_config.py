"""train_real.py: the clip implementation on resume, the separated clip counters, and the effective configuration."""
from __future__ import annotations

import json

from conftest import ROOT
from test_training_smoke import TINY, make_dataset, read_log

from tbt.real import ClipSchedule


def _args(run_dir):
    return json.loads((run_dir / "args.json").read_text())


def _last_eval(run_dir):
    return [r for r in read_log(run_dir / "log.jsonl") if "val_loss" in r][-1]


def test_two_pass_clip_survives_resume_and_can_be_overridden_both_ways(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *TINY, "--steps", "40", "--run", "r"]
    run(common + ["--two_pass_clip", "--stop_after", "20"])
    a = _args(out / "r")
    assert a["two_pass_clip"] is True and "two backward passes" in a["effective"]["clip"]
    ck = out / "r" / "last.pt"

    # omitted: the checkpoint's (two passes), not the parser's default
    text = run(common + ["--resume", ck, "--stop_after", "30"])
    a = _args(out / "r")
    assert a["two_pass_clip"] is True and "two backward passes" in a["effective"]["clip"]
    assert "overrides the checkpoint" not in text

    # explicit, the other way: one pass from here on, and said so
    text = run(common + ["--resume", ck, "--no-two_pass_clip", "--stop_after", "30"])
    a = _args(out / "r")
    assert a["two_pass_clip"] is False and "one pass, held gradients" in a["effective"]["clip"]
    assert "--no-two_pass_clip overrides the checkpoint" in text


def test_one_pass_checkpoint_resumed_with_two_pass_clip(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *TINY, "--steps", "40", "--run", "r"]
    run(common + ["--stop_after", "20"])
    assert _args(out / "r")["two_pass_clip"] is False
    text = run(common + ["--resume", out / "r" / "last.pt", "--two_pass_clip"])
    assert _args(out / "r")["two_pass_clip"] is True and "--two_pass_clip overrides the checkpoint" in text


def test_clip_counters_say_how_exact_steps_ran(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *TINY, "--steps", "20"]
    run(common + ["--run", "one"])
    run(common + ["--run", "two", "--two_pass_clip"])
    one, two = _last_eval(out / "one"), _last_eval(out / "two")
    # the auto schedule starts exact (patience 100 > 20 steps), so every step is exact
    assert one["clip_exact_steps"] == 20 and one["clip_one_pass_exact_steps"] == 20 and one["clip_two_pass_steps"] == 0
    assert two["clip_exact_steps"] == 20 and two["clip_two_pass_steps"] == 20 and two["clip_one_pass_exact_steps"] == 0
    assert one["clip_inexact_steps"] == two["clip_inexact_steps"] == 0
    assert one["micro_batches"] == two["micro_batches"] == 20
    train = [r for r in read_log(out / "one" / "log.jsonl") if "two_pass_frac" in r]
    assert all(r["two_pass_frac"] == 0 and r["exact_frac"] == 1 for r in train)
    eff = _args(out / "one")["effective"]
    for k in ("integer_forward", "rebuild_from_codes", "compiled_layers", "fused_optimizer_kernel", "clip",
              "layers_physical", "layers_executed", "torch", "seed", "git_commit"):
        assert k in eff, k
    assert eff["integer_forward"] is False          # CPU: the integer kernel needs CUDA, so it did not run


def test_clip_schedule_reads_old_counters():
    """A checkpoint from before the split counted every exact step in two_pass_steps."""
    c = ClipSchedule()
    c.load_state_dict({"steps": 50, "two_pass_steps": 30, "clipped_steps": 4, "missed": [[40, 2.0]], "switches": []})
    assert (c.exact_steps, c.two_pass_steps, c.one_pass_exact_steps, c.inexact_steps) == (30, 30, 0, 20)
    c.update(0.1, True, passes=1)
    c.update(0.1, True)
    c.update(0.1, False)
    assert (c.exact_steps, c.two_pass_steps, c.one_pass_exact_steps, c.inexact_steps) == (32, 31, 1, 21)


def test_profile_applies_and_explicit_flags_win(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    prof = tmp_path / "p.json"
    prof.write_text(json.dumps({"kind": "tbt-autotune-profile-v1", "model": {"d_model": 64, "n_layers": 2},
                                "winner": {"batch": 4, "chunk": 512, "accum": 1, "two_pass_clip": True}}))
    tiny = [a for a in TINY]
    i = tiny.index("--batch")
    del tiny[i:i + 2]                                   # the batch comes from the profile ...
    text = run([ROOT / "train_real.py", "--data", data, "--out_dir", out, *tiny, "--steps", "4", "--run", "p",
                "--profile", prof, "--chunk", "256"])  # ... the chunk from the command line
    a = _args(out / "p")
    assert a["batch"] == 4 and a["chunk"] == 256 and a["two_pass_clip"] is True
    assert a["profile_applied"]["applied"] == {"batch": 4, "accum": 1, "two_pass_clip": True}
    assert "profile" in text and "applied" in text
