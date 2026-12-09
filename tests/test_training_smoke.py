"""End-to-end smoke tests of both training entry points on a tiny synthetic dataset (CPU, no download).

train_real.py: the packed low-bit path (8-bit shadow codes, 4-bit Adam moments, 4-bit packed activation codes),
including stop / resume and the 2-bit export, then the exported file is loaded back for inference.
train.py: the reference autograd path with the simulated low-bit optimizer (8-bit latents, 4-bit m and v).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))


def make_dataset(path: Path, vocab: int = 64, n_train: int = 200_000, n_val: int = 20_000, seed: int = 0):
    """Learnable synthetic stream: repeated random 'words' of 3 to 8 tokens separated by token 0."""
    rng = np.random.default_rng(seed)
    words = [rng.integers(1, vocab, rng.integers(3, 9)) for _ in range(200)]

    def stream(n):
        out = []
        while len(out) < n:
            out.extend(words[int(rng.integers(len(words)))].tolist() + [0])
        return np.asarray(out[:n], dtype=np.uint16)

    path.mkdir(parents=True, exist_ok=True)
    stream(n_train).tofile(path / "train.bin")
    stream(n_val).tofile(path / "val.bin")
    (path / "meta.json").write_text(json.dumps({"vocab_size": vocab, "tokenizer": "synthetic"}))
    return path


TINY = ["--d_model", "64", "--n_layers", "2", "--n_heads", "4", "--ffn_dim", "192", "--seq_len", "64",
        "--batch", "16", "--warmup", "8", "--eval_every", "20", "--eval_iters", "4", "--log_every", "10",
        "--act_bits", "4", "--device", "cpu"]


def read_log(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_train_real_resume_and_export(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *TINY, "--steps", "40"]
    run(common + ["--run", "full"])
    run(common + ["--run", "part", "--stop_after", "20"])
    run(common + ["--run", "part", "--resume", out / "part" / "last.pt"])
    full = [r for r in read_log(out / "full" / "log.jsonl") if "val_loss" in r]
    part = [r for r in read_log(out / "part" / "log.jsonl") if "val_loss" in r]
    assert full and part
    assert full[-1]["val_loss"] < full[0]["val_loss"], "validation loss did not fall"
    assert abs(full[-1]["val_loss"] - part[-1]["val_loss"]) < 1e-6, "resume does not reproduce the run (CPU)"

    exported = tmp_path / "packed.pt"
    run([ROOT / "train_real.py", "--export", out / "full" / "last.pt", "--export_out", exported, "--device", "cpu"])
    from tbt.real import load_exported
    model = load_exported(str(exported))
    x = torch.randint(0, 64, (2, 32))
    with torch.no_grad():
        logits = model(x)
    logits = logits[0] if isinstance(logits, tuple) else logits
    assert torch.isfinite(logits).all()


def test_train_real_lagged_clip(run, tmp_path):
    """--clip_passes lagged: exact two-pass steps at the start, one backward pass on every step after them."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    run([ROOT / "train_real.py", "--data", data, "--out_dir", out, "--run", "lagged", *TINY, "--steps", "40",
         "--clip_passes", "lagged", "--clip_exact_steps", "5"])
    log = read_log(out / "lagged" / "log.jsonl")
    evals = [r for r in log if "val_loss" in r]
    train = [r for r in log if "two_pass_frac" in r and r["step"] > 10]
    first = [r for r in log if "two_pass_frac" in r and r["step"] == 0]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"], "validation loss did not fall"
    assert first and first[0]["two_pass_frac"] == 1, "the first steps should use the exact two-pass clip"
    assert train and all(r["two_pass_frac"] == 0 for r in train), "lagged steps should use one backward pass"
    assert evals[-1]["lagged_steps"] == 40 - 5 and "lag_spikes" in evals[-1], "lagged steps are not logged"


def test_train_real_recompute_matches_plain(run, tmp_path):
    """--recompute runs each block a second time in backward instead of keeping its activations. It is the same
    arithmetic, and CPU runs are repeatable, so the logged losses must equal those of a run without it."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    for name, extra in (("plain", []), ("recompute", ["--recompute"])):
        run([ROOT / "train_real.py", "--data", data, "--out_dir", out, "--run", name, *TINY, "--steps", "20", *extra])
    plain, recomp = (read_log(out / n / "log.jsonl") for n in ("plain", "recompute"))
    key = lambda log: [(r["step"], r.get("loss"), r.get("val_loss")) for r in log]
    assert key(plain) == key(recomp), "--recompute changed the training run"


def test_set_fast_switches_every_packed_state():
    """--fast reaches the optimizer through RealTrainer.set_fast: every ternary state and the embedding state."""
    from tbt.model import Config, TernaryLM
    from tbt.real import RealTrainer
    cfg = Config(vocab_size=64, seq_len=32, d_model=64, n_layers=2, n_heads=4, ffn_dim=192, quant="ternary", act_bits=4)
    trainer = RealTrainer(TernaryLM(cfg), device="cpu")
    states = [e.state for e in trainer.layers] + [trainer.emb]
    assert not any(s.fast for s in states)
    trainer.set_fast(True)
    assert all(s.fast for s in states)
    assert not any(e.state._use_kernel() for e in trainer.layers), "the kernel cannot run on the CPU"
    trainer.set_fast(False)
    assert not any(s.fast for s in states)


@pytest.mark.parametrize("passes", ["two", "one"])
def test_non_finite_gradient_norm_stops_training(passes):
    """A NaN gradient norm raises FloatingPointError; with two passes it is caught before anything is updated."""
    from tbt.model import Config, TernaryLM
    from tbt.real import RealTrainer
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, seq_len=32, d_model=64, n_layers=2, n_heads=4, ffn_dim=192, quant="ternary", act_bits=4)
    trainer = RealTrainer(TernaryLM(cfg), device="cpu", clip_passes=passes)
    trainer._total_norm = lambda: torch.tensor(float("nan"))
    before = [e.state.codes.clone() for e in trainer.layers]
    x = torch.randint(0, 64, (2, 32))
    with pytest.raises(FloatingPointError, match="nothing was updated" if passes == "two" else "already updated"):
        trainer.step(x, torch.roll(x, -1, 1), 1e-3, 0.0)
    if passes == "two":
        assert all(torch.equal(b, e.state.codes) for b, e in zip(before, trainer.layers))


@pytest.mark.slow
def test_train_real_fast(run, tmp_path):
    """--fast: compiled lean layers and the fused optimizer kernel (on CPU the kernel falls back to plain PyTorch
    and each compiled function verifies itself or falls back), together with the lagged clip."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    run([ROOT / "train_real.py", "--data", data, "--out_dir", out, "--run", "fast", *TINY, "--steps", "30",
         "--fast", "--clip_passes", "lagged", "--clip_exact_steps", "5"])
    evals = [r for r in read_log(out / "fast" / "log.jsonl") if "val_loss" in r]
    assert evals and np.isfinite(evals[-1]["val_loss"]) and evals[-1]["val_loss"] < evals[0]["val_loss"]


@pytest.mark.slow
def test_train_py_simulated_lowbit(run, tmp_path):
    data = make_dataset(tmp_path / "data")
    run([ROOT / "train.py", "--data", data, "--out_dir", tmp_path / "runs", "--run", "ref", *TINY,
         "--steps", "30", "--no_compile", "--lat_bits", "8", "--state_bits", "4"])
    log = [r for r in read_log(tmp_path / "runs" / "ref" / "log.jsonl") if "val_loss" in r]
    assert log and np.isfinite(log[-1]["val_loss"])


def test_quickstart_example(run, tmp_path):
    out = run([ROOT / "examples" / "quickstart.py", "--steps", "30", "--out", tmp_path / "qs"])
    assert "exported" in out
    assert "held-out accuracy (exact reversal of 200 words never seen in training)" in out
