"""Regression tests for the benchmark scripts' bookkeeping (CPU, no training run, no GPU).

accum_loop_bench.py: steady-state training peak kept apart from the cold start and the evaluations, each run's
own log and checkpoint (train_real.py --overwrite), the looped models' evaluation skipped for a failed run. memprof.py: the batch sweep brackets the limit when the prediction misses,
and the real path's "bytes per token" counts activations only.
"""
from __future__ import annotations

import json
import os
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import accum_loop_bench as alb  # noqa: E402
import memprof  # noqa: E402

GIB = 2 ** 30


def test_summarize_peak_excludes_the_cold_start_and_the_evaluations():
    # train_real.py's records: step_peak_mem per stretch of training steps, eval_peak_mem per evaluation,
    # peak_mem the running maximum (set by the cold start)
    log = [{"step": 0, "val_loss": 10.0, "tokens": 0, "peak_mem": 1 * GIB, "eval_peak_mem": 1 * GIB},
           {"step": 0, "tok_per_s": 1.0, "peak_mem": 5 * GIB, "step_peak_mem": 5 * GIB},   # compile + verification
           {"step": 5, "tok_per_s": 2.0, "peak_mem": 5 * GIB, "step_peak_mem": 3 * GIB},   # first window: still cold
           {"step": 10, "tok_per_s": 3.0, "peak_mem": 5 * GIB, "step_peak_mem": 2 * GIB},
           {"step": 15, "tok_per_s": 3.0, "peak_mem": 5 * GIB, "step_peak_mem": 2.5 * GIB},
           {"step": 20, "val_loss": 9.0, "tokens": 100, "peak_mem": 5 * GIB, "eval_peak_mem": 4 * GIB}]
    s = alb.summarize(log)
    assert s["peak_alloc_gib"] == pytest.approx(2.5)        # neither the cold start nor the evaluation's 4
    assert s["peak_alloc_cold_gib"] == pytest.approx(5.0)
    assert s["peak_alloc_eval_gib"] == pytest.approx(4.0)
    assert s["best_val"] == 9.0 and s["final_val"] == 9.0 and s["tokens"] == 100
    assert alb.summarize([])["peak_alloc_gib"] is None
    # no per-phase peaks (no GPU): None, not the running maximum
    assert alb.summarize([{k: v for k, v in r.items() if k != "step_peak_mem"} for r in log])["peak_alloc_gib"] is None


def test_train_runs_train_real_itself_with_overwrite():
    assert alb.TRAIN_REAL == os.path.join(alb.ROOT, "train_real.py") and os.path.exists(alb.TRAIN_REAL)
    with open(alb.TRAIN_REAL, encoding="utf-8") as f:
        src = f.read()
    assert '"--overwrite"' in src and "step_peak_mem" in src and "eval_peak_mem" in src


def _fake_run(monkeypatch, run_dir, *, rc, new_lines, write_ckpt, started=True, cut=False):
    """train_real.py --overwrite: once set up it removes the earlier run's files and writes a new log."""
    def run(cmd, **kw):
        assert cmd[1] == alb.TRAIN_REAL and "--overwrite" in cmd
        if started:
            for f in ("log.jsonl", "last.pt"):
                if (run_dir / f).exists():
                    (run_dir / f).unlink()
            with open(run_dir / "log.jsonl", "w") as f:
                for r in new_lines:
                    f.write(json.dumps(r) + "\n")
                if cut:
                    f.write('{"step": 7, "tok_')            # killed in the middle of a line
            if write_ckpt:
                (run_dir / "last.pt").write_bytes(b"new")
        return types.SimpleNamespace(returncode=rc, stdout="", stderr="")
    monkeypatch.setattr(alb.subprocess, "run", run)


@pytest.mark.parametrize("unfused", [False, True])
def test_train_reads_only_its_own_log_and_checkpoint(tmp_path, monkeypatch, unfused):
    monkeypatch.setattr(alb, "RUNS", str(tmp_path))
    monkeypatch.setattr(alb, "UNFUSED", unfused)
    name = "loop8" + ("-unfused" if unfused else "")
    run_dir = tmp_path / name
    run_dir.mkdir()
    old = {"step": 0, "tok_per_s": 9e9, "peak_mem": 99 * GIB}
    (run_dir / "log.jsonl").write_text(json.dumps(old) + "\n")
    (run_dir / "last.pt").write_bytes(b"stale")

    # a re-run that failed before it set up its run directory: the earlier run's files are left, and not read
    _fake_run(monkeypatch, run_dir, rc=1, new_lines=[], write_ckpt=False, started=False)
    rec = alb.train("loop8", [], "data", 10, [])
    assert rec["name"] == name and rec["log"] == [] and rec["checkpoint"] is None
    assert rec["summary"]["tok_per_s_median"] is None and rec["summary"]["peak_alloc_gib"] is None
    assert alb.loop_eval(rec, "data") == {"skipped": "training exited with code 1"}

    # one that failed after it started: its own (shorter) log, a cut-off last line skipped, no checkpoint
    _fake_run(monkeypatch, run_dir, rc=1, new_lines=[{"step": 5, "tok_per_s": 4.0}], write_ckpt=False, cut=True)
    rec = alb.train("loop8", [], "data", 10, [])
    assert rec["log"] == [{"step": 5, "tok_per_s": 4.0}] and rec["checkpoint"] is None

    # a run that finished: its own lines only, and its own checkpoint is evaluated
    new = [{"step": 0, "val_loss": 3.0, "tokens": 0, "peak_mem": GIB},
           {"step": 5, "tok_per_s": 1.0, "peak_mem": GIB}, {"step": 10, "tok_per_s": 2.0, "peak_mem": GIB},
           {"step": 10, "val_loss": 2.0, "tokens": 50, "peak_mem": GIB}]
    _fake_run(monkeypatch, run_dir, rc=0, new_lines=new, write_ckpt=True)
    rec = alb.train("loop8", [], "data", 10, [])
    assert rec["log"] == new
    assert rec["checkpoint"] == os.path.join(str(tmp_path), name, "last.pt")
    seen = []
    monkeypatch.setattr(alb, "iters_eval", lambda ck, data: seen.append(ck) or {"val_by_iters": {}})
    assert alb.loop_eval(rec, "data") == {"val_by_iters": {}}
    assert seen == [rec["checkpoint"]]


def test_loop_eval_skips_a_run_without_a_fresh_checkpoint_and_keeps_errors(monkeypatch):
    rec = {"name": "loop8", "returncode": 0, "checkpoint": None}
    assert "skipped" in alb.loop_eval(rec, "data")

    def boom(ck, data):
        raise FileNotFoundError(ck)
    monkeypatch.setattr(alb, "iters_eval", boom)
    out = alb.loop_eval({**rec, "checkpoint": "x/last.pt"}, "data")
    assert "FileNotFoundError" in out["error"]


def test_accum_group_has_an_exact_clip_baseline():
    base = alb.ACCUM["plain8_exact_clip"]
    assert base[base.index("--clip_passes") + 1] == "two" and "--accum" not in base


def _sweep(monkeypatch, limit, max_probes):
    """Step peak linear in the batch, fitted prediction about 2x the batch that really fits."""
    runs = []

    def child(a, batch, extra=(), dims=None):
        runs.append(batch)
        if batch > limit:
            return {"ok": False, "batch": batch, "oom_stage": "steps"}
        return {"ok": True, "batch": batch, "step_peak": int(1e8 + 1e7 * batch), "cap_gib": 2.0}
    monkeypatch.setattr(memprof, "child", child)
    a = Namespace(shape="tiny", seq=0, batch=32, max_probes=max_probes, cap_gib=2.0, path="real", opt="fp32",
                  compile=False)
    return memprof.sweep(a), runs


def test_sweep_brackets_the_limit_when_the_prediction_overshoots(monkeypatch, capsys):
    res, runs = _sweep(monkeypatch, limit=100, max_probes=6)
    assert res["fit"]["predicted"] > 180                # six 3% steps down cannot reach 100
    assert res["bracketed"] and 100 - res["step"] < res["max_batch"] <= 100      # the old walk reported batch 32
    assert res["smallest_failing_batch"] - res["max_batch"] <= res["step"]


def test_sweep_says_when_it_did_not_bracket(monkeypatch):
    res, _ = _sweep(monkeypatch, limit=100, max_probes=2)
    assert not res["bracketed"] and res["max_batch"] < 100


def test_real_path_bytes_per_token_counts_activations_only(capsys):
    tok = 1000
    res = {"ok": True, "path": "real", "shape": "tiny", "opt": "packed", "batch": 2, "seq": 500, "tokens": tok,
           "compiled": False, "device": "cpu", "passes": 1, "chunk": 1024, "params": 1e6, "ternary_params": 5e5,
           "weights": GIB, "rest_alloc": GIB, "step_peak": 2 * GIB, "step_over_rest": GIB,
           "full": {"saved": 103_000_000 + 7_000 * tok, "fwd_peak": GIB, "lean_saved_bytes": 7_000 * tok}}
    memprof.show(res)
    out = capsys.readouterr().out
    assert "7,000 bytes per token" in out and "does not grow with the batch" in out
