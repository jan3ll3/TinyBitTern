"""Regression tests for the entry points (train_real.py, train.py, scripts/): checkpoint files, run directories,
resumed recipes and the remapped-vocabulary decoder. CPU only; the end-to-end runs are tiny."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from test_training_smoke import TINY, make_dataset, read_log  # noqa: E402


# ----------------------------------------------------------------------------------------------
# scripts/generate.py
# ----------------------------------------------------------------------------------------------

def test_remap_decoder_keeps_characters_split_over_tokens():
    """A character whose bytes span several tokens decodes whole; <unk> still separates the runs."""
    from generate import remap_decoder
    text = "Tom\u2019s \U0001F600"
    old_ids = list(text.encode())                            # byte-level stand-in for GPT-2's tokens
    vocab = sorted(set(old_ids))
    new2old = vocab + [-1]
    unk = len(vocab)
    old2new = {o: n for n, o in enumerate(vocab)}
    decode = lambda ids: bytes(ids).decode("utf-8", "replace")  # noqa: E731  (tiktoken's errors="replace")
    dec = remap_decoder(decode, new2old, unk)
    ids = [old2new[o] for o in old_ids]
    assert dec(ids) == text
    assert dec([unk] + ids[:3] + [unk] + ids[3:]) == "<unk>Tom<unk>\u2019s \U0001F600"


# ----------------------------------------------------------------------------------------------
# train.py helpers
# ----------------------------------------------------------------------------------------------

def test_save_atomic_keeps_the_previous_file_when_a_save_fails(tmp_path):
    from train import save_atomic
    path = tmp_path / "last.pt"
    save_atomic(lambda p: torch.save({"step": 1}, p), path)

    def broken(p):
        with open(p, "wb") as f:
            f.write(b"half a checkpoint")
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        save_atomic(broken, path)
    assert torch.load(path, weights_only=True) == {"step": 1}
    assert os.listdir(tmp_path) == ["last.pt"]


def test_copy_atomic_is_not_changed_by_the_next_save(tmp_path):
    from train import copy_atomic, save_atomic
    last, best = tmp_path / "last.pt", tmp_path / "best.pt"
    save_atomic(lambda p: torch.save({"step": 1}, p), last)
    copy_atomic(last, best)
    save_atomic(lambda p: torch.save({"step": 2}, p), last)
    assert torch.load(best, weights_only=True) == {"step": 1}
    assert torch.load(last, weights_only=True) == {"step": 2}


def test_save_atomic_waits_for_and_then_keeps_aside_a_held_file(tmp_path, monkeypatch, capsys):
    """A target held open by another process (os.replace fails with PermissionError on Windows) is retried; if it
    stays held, keep=True leaves the finished file under its temporary name and the run goes on, keep=False raises.
    The next save does not write into a kept file that best.pt links to."""
    import train
    from train import copy_atomic, save_atomic
    monkeypatch.setattr(train.time, "sleep", lambda s: None)
    real_replace, held, calls = os.replace, set(), []

    def replace(src, dst):
        calls.append(dst)
        if os.fspath(dst) in held:
            raise PermissionError(13, "held open", dst)
        real_replace(src, dst)
    monkeypatch.setattr(train.os, "replace", replace)
    last, best = tmp_path / "last.pt", tmp_path / "best.pt"
    assert save_atomic(lambda p: torch.save({"step": 1}, p), last, keep=True) == str(last)

    held.add(str(last))
    with pytest.raises(PermissionError):
        save_atomic(lambda p: torch.save({"step": 2}, p), last)
    assert len(calls) == 1 + 8, "the replace is retried before giving up"
    assert sorted(os.listdir(tmp_path)) == ["last.pt"]

    saved = save_atomic(lambda p: torch.save({"step": 2}, p), last, keep=True)
    assert saved == f"{last}.tmp" and "kept as" in capsys.readouterr().out
    assert torch.load(last, weights_only=True) == {"step": 1}
    assert copy_atomic(saved, best, keep=True) == str(best)
    assert torch.load(best, weights_only=True) == {"step": 2}

    held.clear()
    assert save_atomic(lambda p: torch.save({"step": 3}, p), last, keep=True) == str(last)
    assert torch.load(best, weights_only=True) == {"step": 2}, "the kept file best.pt links to was written into"
    assert torch.load(last, weights_only=True) == {"step": 3}
    assert sorted(os.listdir(tmp_path)) == ["best.pt", "last.pt"]


@pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks os.replace on Windows only")
def test_save_atomic_with_a_reader_holding_the_target_on_windows(tmp_path, monkeypatch):
    import train
    from train import save_atomic
    monkeypatch.setattr(train.time, "sleep", lambda s: None)
    last = tmp_path / "last.pt"
    save_atomic(lambda p: torch.save({"step": 1}, p), last)
    with open(last, "rb"):
        saved = save_atomic(lambda p: torch.save({"step": 2}, p), last, keep=True)
    assert saved == f"{last}.tmp" and torch.load(saved, weights_only=True) == {"step": 2}
    assert save_atomic(lambda p: torch.save({"step": 3}, p), last, keep=True) == str(last)
    assert sorted(os.listdir(tmp_path)) == ["last.pt"]


def test_run_dir_of_an_earlier_run_is_refused_unless_overwritten(tmp_path):
    from train import check_run_dir, start_run_dir
    run = tmp_path / "r"
    assert check_run_dir(str(run), False) == []
    run.mkdir()
    (run / "log.jsonl").write_text("")
    assert check_run_dir(str(run), False) == ["log.jsonl"]   # a run that never logged anything is no run
    (run / "best.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="--overwrite"):
        check_run_dir(str(run), False)
    old = check_run_dir(str(run), True)
    log = start_run_dir(str(run), old, type("A", (), {})())
    log.close()
    assert sorted(os.listdir(run)) == ["args.json", "log.jsonl"] and (run / "log.jsonl").read_text() == ""


# ----------------------------------------------------------------------------------------------
# train_real.py helpers
# ----------------------------------------------------------------------------------------------

def test_trim_log_drops_what_a_resumed_run_writes_again(tmp_path):
    from train_real import trim_log
    recs = [{"step": 0, "val_loss": 4.0}, {"step": 0, "loss": 4.1}, {"step": 10, "loss": 3.0},
            {"step": 20, "val_loss": 2.5}, {"step": 20, "loss": 2.6}, {"step": 25, "clip_event": "to_one"},
            {"step": 30, "loss": 2.0}]
    path = tmp_path / "log.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs) + '{"step": 3')     # cut off mid-line
    trim_log(str(path), 20)
    assert read_log(path) == recs[:4]
    trim_log(str(path), 20, keep_eval=False)            # a checkpoint at the last step: evaluated again
    assert read_log(path) == recs[:3]


def test_given_flags_are_only_those_on_the_command_line():
    from train_real import given_flags
    assert given_flags(["--grad_clip", "1.0", "--no_pack", "--run", "x"]) == {"grad_clip", "no_pack", "run"}
    assert given_flags([]) == set()


# ----------------------------------------------------------------------------------------------
# train_real.py end to end
# ----------------------------------------------------------------------------------------------

def test_train_real_checkpoints_resume_and_run_dirs(run, tmp_path):
    """--stop_after writes its own checkpoint; a resumed recipe flag takes effect and is recorded; the log has each
    step once; checkpoints load without pickled code; a run directory in use is refused; a checkpoint past --steps
    is a clear error. With --accum the end summary counts the steps the exact clip scaled down."""
    from tbt.real import RealTrainer
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    small = [a if a != "16" or TINY[i - 1] != "--batch" else "8" for i, a in enumerate(TINY)]
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *small, "--steps", "30", "--run", "r",
              "--accum", "2", "--grad_clip", "0.01"]
    first = run(common + ["--stop_after", "25"])
    assert "clip global/exact (gradient sums)" in first
    ck = torch.load(out / "r" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["step"] == 25, "--stop_after 25 with --eval_every 20 should still checkpoint step 25"
    assert ck["hyper"]["grad_clip"] == 0.01
    assert "clip: exact on every step from the gradient sums" in first and "25 of the 25 steps" in first

    with pytest.raises(AssertionError, match="already holds a run"):
        run(common)
    with pytest.raises(AssertionError, match="past --steps 20"):
        run([a if a != "30" else "20" for a in common] + ["--resume", out / "r" / "last.pt"])

    resumed = run([a if a != "0.01" else "0.02" for a in common] + ["--resume", out / "r" / "last.pt"])
    assert "note: --grad_clip 0.02 overrides the checkpoint's 0.01" in resumed
    assert json.loads((out / "r" / "args.json").read_text())["grad_clip"] == 0.02
    tr = RealTrainer.load(str(out / "r" / "last.pt"), device="cpu")
    assert tr.clip.clip == 0.02 and tr.hyper["grad_clip"] == 0.02
    log = read_log(out / "r" / "log.jsonl")
    keys = [(r["step"], "val_loss" in r) for r in log if "loss" in r or "val_loss" in r]
    assert len(keys) == len(set(keys)), f"duplicate records in the log: {keys}"
    assert [r["step"] for r in log if "val_loss" in r] == [0, 20, 25, 30]

    again = run([a if a != "0.01" else "0.02" for a in common] + ["--resume", out / "r" / "last.pt"])
    assert "export (final step)" in again                 # a finished run resumed: evaluated and exported again
    log = read_log(out / "r" / "log.jsonl")
    assert [r["step"] for r in log if "val_loss" in r] == [0, 20, 25, 30], "the last step's eval is in the log twice"
    assert sum("export_max_logit_diff" in r for r in log) == 1

    with pytest.raises(AssertionError, match="layout"):
        run(common + ["--lat_bits", "6", "--resume", out / "r" / "last.pt"])

    run(common + ["--overwrite"])
    assert [r["step"] for r in read_log(out / "r" / "log.jsonl") if "val_loss" in r] == [0, 20, 30]


@pytest.mark.slow
def test_train_py_run_dir_and_best_checkpoint(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    cmd = [ROOT / "train.py", "--data", data, "--out_dir", out, "--run", "ref", *TINY, "--steps", "20",
           "--no_compile", "--accum", "2"]
    run(cmd)
    best = torch.load(out / "ref" / "best.pt", map_location="cpu", weights_only=True)
    assert best["step"] in (0, 20) and "model" in best
    with pytest.raises(AssertionError, match="already holds a run"):
        run(cmd)
    run(cmd + ["--overwrite"])
    assert [r["step"] for r in read_log(out / "ref" / "log.jsonl") if "val_loss" in r] == [0, 20]


# ----------------------------------------------------------------------------------------------
# scripts/export.py
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [{}, {"tie_embeddings": False, "hadamard": True, "bias": True}])
def test_export_script_packs_a_train_py_checkpoint_on_the_cpu(run, tmp_path, extra):
    """The checkpoint is read onto the CPU and packed there; the packed model reproduces the QAT model."""
    from tbt import Config, TernaryLM, load_packed
    cfg = Config(vocab_size=64, seq_len=32, d_model=64, n_layers=2, n_heads=4, ffn_dim=192, act_bits=8, **extra)
    torch.manual_seed(0)
    model = TernaryLM(cfg)
    ck = tmp_path / "best.pt"
    torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": 0, "val_loss": 4.0, "meta": None}, ck)
    out = run([ROOT / "scripts" / "export.py", ck, "--device", "cpu"])
    assert "top-1 agreement = 100.00%" in out and "reload check" in out
    assert sorted(os.listdir(tmp_path)) == ["best.pt", "packed.pt"]
    packed, _, _ = load_packed(tmp_path / "packed.pt", device="cpu")
    ref = model.to_packed().state_dict()
    got = packed.state_dict()
    codes = [k for k in ref if k.endswith(".packed")]
    assert codes and all(torch.equal(got[k], ref[k]) for k in codes)
