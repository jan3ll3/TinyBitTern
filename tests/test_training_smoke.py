"""End-to-end smoke tests of both training entry points on a tiny synthetic dataset (CPU, no download).

train_real.py: the packed low-bit path (8-bit shadow codes, 4-bit Adam moments, 4-bit packed activation codes),
including stop / resume and the 2-bit export, then the exported file is loaded back for inference.
train.py: the reference autograd path with the simulated low-bit optimizer (8-bit latents, 4-bit m and v).
"""
from __future__ import annotations

import json
import re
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
    """--clip_passes lagged: exact steps at the start (one backward pass each: the one-pass exact clip), lagged steps
    after them."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    run([ROOT / "train_real.py", "--data", data, "--out_dir", out, "--run", "lagged", *TINY, "--steps", "40",
         "--clip_passes", "lagged", "--clip_exact_steps", "5"])
    log = read_log(out / "lagged" / "log.jsonl")
    evals = [r for r in log if "val_loss" in r]
    train = [r for r in log if "two_pass_frac" in r and r["step"] > 10]
    first = [r for r in log if "two_pass_frac" in r and r["step"] == 0]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"], "validation loss did not fall"
    assert first and first[0]["exact_frac"] == 1, "the first steps should use the exact clip"
    assert first[0]["two_pass_frac"] == 0, "the exact steps run in one backward pass"
    assert train and all(r["two_pass_frac"] == 0 for r in train), "lagged steps should use one backward pass"
    assert evals[-1]["lagged_steps"] == 40 - 5 and "lag_spikes" in evals[-1], "lagged steps are not logged"


def test_train_real_recompute_matches_plain(run, tmp_path):
    """--recompute runs each block a second time in backward instead of keeping its activations. It is the same
    arithmetic, and CPU runs are repeatable, so the logged losses must equal those of a run without it."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    for name, extra in (("plain", []), ("recompute", ["--recompute"])):
        stdout = run([ROOT / "train_real.py", "--data", data, "--out_dir", out, "--run", name, *TINY, "--steps", "20", *extra])
        assert f"block recompute {'on' if extra else 'off'}" in stdout, "--recompute did not reach tbt.lean"
    plain, recomp = (read_log(out / n / "log.jsonl") for n in ("plain", "recompute"))
    key = lambda log: [(r["step"], r.get("loss"), r.get("val_loss")) for r in log]
    assert key(plain) == key(recomp), "--recompute changed the training run"


def test_train_real_a8_switch_best_and_export(run, tmp_path):
    """What section 7 of tests/scripts/test_real.py checks on data_ts8k, here on the synthetic data: the A8 -> A4
    switch (--a8_frac), --hadamard, --bias and --gate_lr_mult through the command line, best.pt, --export of best.pt
    verified against the training path, and a stopped and resumed run equal to the uninterrupted one (CPU: exactly)."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *TINY, "--steps", "40", "--clip_patience", "6",
              "--hadamard", "--bias", "--a8_frac", "0.25", "--gate_lr_mult", "0.5"]
    stdout = run(common + ["--run", "full"])
    assert "step 10: switching activations A8 -> A4" in stdout
    log = read_log(out / "full" / "log.jsonl")
    evals = [r for r in log if "val_loss" in r]
    assert [r["step"] for r in evals] == [0, 20, 40] and [r["act_bits"] for r in evals] == [8, 4, 4]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"], "validation loss did not fall"
    for f in ("last.pt", "best.pt", "packed.pt", "args.json"):
        assert (out / "full" / f).exists(), f
    assert [r for r in log if "export_max_logit_diff" in r][0]["export_max_logit_diff"] == 0.0
    run(common + ["--run", "part", "--stop_after", "20"])
    run(common + ["--run", "part", "--resume", out / "part" / "last.pt"])
    part = [r for r in read_log(out / "part" / "log.jsonl") if "val_loss" in r]
    assert [r["step"] for r in part] == [0, 20, 40]
    assert part[-1]["val_loss"] == evals[-1]["val_loss"], "resume does not reproduce the uninterrupted run"
    exported = tmp_path / "best_packed.pt"
    stdout = run([ROOT / "train_real.py", "--export", out / "full" / "best.pt", "--export_out", exported, "--device", "cpu"])
    line = [ln for ln in stdout.splitlines() if ln.startswith("verify")][0]
    assert "0.00e+00" in line and "100.00%" in line, line
    from tbt.real import load_exported
    cfg = load_exported(str(exported)).cfg
    assert cfg.hadamard and cfg.bias and cfg.act_bits == 4


def test_train_real_accum_and_loop(run, tmp_path):
    """0.1.2: --accum with 8-bit gradient sums and a looped core, through stop / resume and the export."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    small = [a if a != "16" or TINY[i - 1] != "--batch" else "8" for i, a in enumerate(TINY)]   # 8 x 2 = 16 sequences
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *small, "--steps", "40", "--n_layers", "3",
              "--accum", "2", "--accum_bits", "8", "--loop_start", "1", "--loop_end", "2", "--loop_iters", "3"]
    stdout = run(common + ["--run", "full"])
    assert "looped core: blocks 1..1 run 3 times" in stdout and "2 micro-batch(es) of 8 sequences, 8-bit" in stdout
    run(common + ["--run", "part", "--stop_after", "20"])
    # resumed WITHOUT the accumulation flags: the checkpoint's 2 x 8-bit must be kept, not the defaults 1 x 32-bit
    no_acc = [a for i, a in enumerate(common) if a not in ("--accum", "--accum_bits")
              and common[i - 1] not in ("--accum", "--accum_bits")]
    resumed = run(no_acc + ["--run", "part", "--resume", out / "part" / "last.pt"])
    assert "2 micro-batch(es) of 8 sequences, 8-bit" in resumed and "overrides" not in resumed
    full = [r for r in read_log(out / "full" / "log.jsonl") if "val_loss" in r]
    part = [r for r in read_log(out / "part" / "log.jsonl") if "val_loss" in r]
    assert full[-1]["val_loss"] < full[0]["val_loss"], "validation loss did not fall"
    assert full[-1]["tokens"] == 40 * 16 * 64, "tokens per step should count every micro-batch"
    assert part[-1]["tokens"] == full[-1]["tokens"]
    assert abs(full[-1]["val_loss"] - part[-1]["val_loss"]) < 1e-6, "resume does not reproduce the run (CPU)"
    from tbt.real import load_exported
    model = load_exported(str(out / "full" / "packed.pt"))
    assert model.cfg.block_order() == [0, 1, 1, 1, 2]


def test_train_real_token_count_survives_changing_accum(run, tmp_path):
    """20 steps of 2 x 8 sequences, then resumed with --accum 1 for 20 steps of 8: the logged token count is what was
    trained on (20 x 16 + 20 x 8 sequences of 64), not 40 x the resumed run's step size."""
    data = make_dataset(tmp_path / "data")
    out = tmp_path / "runs"
    small = [a if a != "16" or TINY[i - 1] != "--batch" else "8" for i, a in enumerate(TINY)]
    common = [ROOT / "train_real.py", "--data", data, "--out_dir", out, *small, "--steps", "40", "--run", "r"]
    run(common + ["--accum", "2", "--stop_after", "20"])
    resumed = run(common + ["--accum", "1", "--resume", out / "r" / "last.pt"])
    assert "note: --accum 1 overrides the checkpoint's 2" in resumed
    evals = [r for r in read_log(out / "r" / "log.jsonl") if "val_loss" in r]
    assert evals[-1]["step"] == 40 and evals[-1]["tokens"] == (20 * 16 + 20 * 8) * 64, evals[-1]["tokens"]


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
    stdout = run([ROOT / "train_real.py", "--data", data, "--out_dir", out, "--run", "fast", *TINY, "--steps", "30",
                  "--fast", "--clip_passes", "lagged", "--clip_exact_steps", "5"])
    assert "compiled layers on" in stdout, "--fast did not reach tbt.lean"
    # how many functions took the fast path, and how many of those fell back (a fallback is allowed: no C++
    # compiler, say). tbt.lean registers a function before it tries to compile it, so the first count includes the
    # fallbacks: it proves the fast path was entered, not that anything compiled.
    m = re.search(r"compiled lean functions: (\d+), fell back: (\d+)", stdout)
    assert m, "no report of the compiled lean functions"
    n_fast, n_failed = int(m.group(1)), int(m.group(2))
    print(f"lean functions on the fast path: {n_fast}, fell back: {n_failed}")
    assert n_fast > 0, "--fast never entered the fast path: the lean layers ran the default path"
    assert n_failed <= n_fast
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


@pytest.mark.parametrize("script", ["train_real.py", "train.py"])
def test_accumulation_is_scored_on_the_sequences_of_one_batch(run, tmp_path, script):
    """--batch 8 --accum 2 is evaluated on the validation sequences of --batch 16 (in parts of 8), so the two log the
    same loss for the same weights. Before the fix the validation set was --eval_iters batches of --batch: a quarter of
    the sequences at --accum 4, 0.016 to 0.021 nats harder than the full set on TinyStories (docs/results.md)."""
    data = make_dataset(tmp_path / "data")
    extra = ["--no_compile"] if script == "train.py" else []
    losses = {}
    for name, shape in (("one", ["--batch", "16"]), ("acc", ["--batch", "8", "--accum", "2"])):
        args = [a for i, a in enumerate(TINY) if a != "--batch" and TINY[i - 1] != "--batch"]
        run([ROOT / script, "--data", data, "--out_dir", tmp_path / "runs", "--run", name, *args, *shape,
             "--steps", "1", *extra])
        losses[name] = [r["val_loss"] for r in read_log(tmp_path / "runs" / name / "log.jsonl") if "val_loss" in r]
    assert abs(losses["one"][0] - losses["acc"][0]) < 1e-5, losses     # step 0: the same initial weights
