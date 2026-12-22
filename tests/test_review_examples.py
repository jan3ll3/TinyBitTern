"""Regressions for the example scripts (CPU only, small models, nothing touches the GPU or the repository's lock).

Cached inference follows the looped block order, the batched enwik8 encoder uses the decoder's windows for an odd
seq_len, the unpacked layer's bias moves with the model, checkpoints load without pickle, the GPU lock neither hangs
without nvidia-smi nor waits on a lock left by a dead process, and algo_data counts its unique questions right.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

import algo_data  # noqa: E402
import algo_eval  # noqa: E402
import cached  # noqa: E402
import enwik8_roundtrip as erp  # noqa: E402
import gpulock  # noqa: E402
import rangecoder as rc  # noqa: E402
from tbt import Config, TernaryLM  # noqa: E402


def tiny(seq_len=16, loop=True, **kw):
    torch.manual_seed(0)
    extra = dict(loop_start=1, loop_end=2, loop_iters=3) if loop else {}
    cfg = Config(vocab_size=256, seq_len=seq_len, d_model=32, n_layers=3, n_heads=2, ffn_dim=64, act_bits=16,
                 **extra, **kw)
    return TernaryLM(cfg).eval(), cfg


@pytest.mark.parametrize("loop", [False, True])
def test_step_cached_matches_forward(loop):
    model, cfg = tiny(loop=loop)
    x = torch.randint(0, 256, (2, cfg.seq_len))
    with torch.no_grad():
        ref = model(x)[0]
    cache = cached.new_cache(model)
    assert len(cache) == len(cfg.block_order())
    steps = torch.stack([cached.step_cached(model, x[:, t], t, cache) for t in range(cfg.seq_len)], 1)
    assert (steps - ref).abs().max().item() < 1e-4
    cache = cached.prime(model, x[:, :10])                       # prime, then continue one token at a time
    last = cached.step_cached(model, x[:, 10], 10, cache)
    assert (last - ref[:, 10]).abs().max().item() < 1e-4


def test_step_cached_refuses_a_per_block_cache_on_a_looped_model():
    model, _ = tiny(loop=True)
    with pytest.raises(ValueError):
        cached.step_cached(model, torch.zeros(1, dtype=torch.long), 0, [None] * len(model.blocks))


@pytest.mark.parametrize("seq_len", [5, 8])
def test_batched_logits_use_the_decoders_windows(seq_len, monkeypatch):
    monkeypatch.setattr(erp, "wait_while_locked", lambda *a, **k: 0.0)
    model, cfg = tiny(seq_len=seq_len)
    data = bytes(np.random.default_rng(0).integers(0, 256, 41, dtype=np.uint8))
    blob, tables, logits, _, _ = erp.encode_stream(model, cfg, data, polite=False)
    assert erp.decode_stream(model, cfg, blob, len(data), polite=False)[0] == data
    batched = erp.batched_logits(model, cfg, data, "cpu", batch=3)
    assert np.abs(batched - logits).max() < 1e-4


def test_unpacked_bias_is_a_buffer():
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, seq_len=8, d_model=32, n_layers=1, n_heads=2, ffn_dim=64, act_bits=16, bias=True)
    packed = TernaryLM(cfg).to_packed().eval()
    layer = erp.Unpacked(packed.blocks[0].attn.qkv)
    assert "bias" in dict(layer.named_buffers())
    layer.to(torch.float64)                                      # what .to(device) does to buffers, on the CPU
    assert layer.bias.dtype == torch.float64


def test_packed_and_train_checkpoints_load_without_pickle(tmp_path):
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, seq_len=8, d_model=32, n_layers=2, n_heads=2, ffn_dim=64, act_bits=4,
                 loop_start=0, loop_end=1, loop_iters=2)
    model = TernaryLM(cfg).eval()
    ck = tmp_path / "last.pt"
    torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": 3, "val_loss": 1.5,
                "meta": {"chars": ["a"], "eot": 0}}, ck)
    m2, cfg2, ck2 = algo_eval.load(ck, device="cpu")
    assert cfg2.block_order() == cfg.block_order() and ck2["step"] == 3
    sd = {k: (v.half() if v.is_floating_point() and v.dim() >= 2 else v)
          for k, v in TernaryLM(cfg).to_packed().state_dict().items()}
    pk = tmp_path / "packed.pt"
    torch.save({"cfg": cfg.to_dict(), "model": sd, "meta": None, "format": "tbt-packed2-v1"}, pk)
    m3, _ = erp.load_packed(pk)
    assert isinstance(m3.blocks[0].attn.qkv, erp.Unpacked)


def test_counts_from_logits_sum_and_agree_with_softmax():
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        lg = torch.randn(256, generator=g) * 4
        c = rc.counts_from_logits(lg)
        assert c.sum() == rc.TOTAL and (c >= 1).all()
        assert (c == rc.counts_from_probs(torch.softmax(lg.double(), -1).numpy())).all()


@pytest.fixture
def lock_in(tmp_path, monkeypatch):
    monkeypatch.setattr(gpulock, "ROOT", tmp_path)
    monkeypatch.setattr(gpulock, "LOCK", tmp_path / ".gpu.lock")
    monkeypatch.setattr(gpulock.time, "sleep", lambda s: None)
    return tmp_path / ".gpu.lock"


def test_gpu_lock_without_nvidia_smi_goes_ahead(lock_in, monkeypatch):
    monkeypatch.setattr(gpulock, "utilization", lambda: None)
    assert gpulock.quiet()[0] is None
    with gpulock.gpu_lock("test"):
        assert lock_in.is_dir()
    assert not lock_in.exists()


def test_gpu_lock_gives_up_waiting_for_a_busy_gpu(lock_in, monkeypatch):
    monkeypatch.setattr(gpulock, "utilization", lambda: 90)
    with gpulock.gpu_lock("test", busy_wait=-1.0):
        assert lock_in.is_dir()


def test_gpu_lock_removes_a_lock_left_by_a_dead_process(lock_in, monkeypatch):
    monkeypatch.setattr(gpulock, "utilization", lambda: 0)
    p = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(p.stdout)
    lock_in.mkdir()
    host = gpulock.socket.gethostname()
    (lock_in / "owner.txt").write_text(f"{gpulock.SESSION}: old; taken now; pid {dead} on {host}\n")
    with gpulock.gpu_lock("test"):
        assert str(os.getpid()) in (lock_in / "owner.txt").read_text()


def test_gpu_lock_keeps_a_live_or_foreign_lock(lock_in):
    lock_in.mkdir()
    owner = lock_in / "owner.txt"
    owner.write_text(f"{gpulock.SESSION}: live; pid {os.getpid()} on {gpulock.socket.gethostname()}\n")
    assert not gpulock._remove_if_stale(owner) and lock_in.is_dir()
    owner.write_text("someone else's job\n")
    assert not gpulock._remove_if_stale(owner) and lock_in.is_dir()


def _dead_pid():
    return int(subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                              capture_output=True, text=True).stdout)


def test_stale_lock_removal_cannot_take_a_lock_retaken_meanwhile(lock_in, monkeypatch):
    # Two waiters find the same dead owner; the other one removes it and takes the lock before we act on what
    # we read. We must not remove (or keep) the new holder's lock.
    lock_in.mkdir()
    owner = lock_in / "owner.txt"
    stale = f"{gpulock.SESSION}: old; pid {_dead_pid()} on {gpulock.socket.gethostname()}\n"
    owner.write_text(stale)
    fresh = gpulock._owner_line("other waiter")
    real_alive = gpulock._alive

    def alive_then_retaken(pid):
        r = real_alive(pid)
        owner.write_text(fresh)              # the other waiter released the stale lock and took a new one
        return r
    monkeypatch.setattr(gpulock, "_alive", alive_then_retaken)
    assert not gpulock._remove_if_stale(owner)
    assert owner.read_text() == fresh
    assert [p.name for p in lock_in.parent.iterdir() if p.name.startswith(".gpu.lock")] == [".gpu.lock"]


def test_stale_lock_removed_by_one_waiter_only(lock_in):
    lock_in.mkdir()
    owner = lock_in / "owner.txt"
    owner.write_text(f"{gpulock.SESSION}: old; pid {_dead_pid()} on {gpulock.socket.gethostname()}\n")
    assert gpulock._remove_if_stale(owner)
    assert not lock_in.exists() and not list(lock_in.parent.iterdir())
    assert not gpulock._remove_if_stale(owner)   # a second waiter finds nothing to remove


def test_release_leaves_a_lock_that_is_not_ours(lock_in):
    lock_in.mkdir()
    owner = lock_in / "owner.txt"
    owner.write_text("someone else's job\n")
    gpulock._release(owner, gpulock._owner_line("mine"))
    assert owner.exists()
    owner.write_text(gpulock._owner_line("mine")[:20])            # our own, partly written
    gpulock._release(owner, gpulock._owner_line("mine"))
    assert not lock_in.exists()


def test_gpu_lock_released_on_interrupt_during_readings(lock_in, monkeypatch):
    def boom():
        raise KeyboardInterrupt
    monkeypatch.setattr(gpulock, "utilization", boom)
    with pytest.raises(KeyboardInterrupt):
        with gpulock.gpu_lock("test"):
            pass
    assert not lock_in.exists()


def test_algo_data_counts_unique_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(algo_data, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["algo_data.py", "--tasks", "reverse", "--train_tokens", "3000",
                                      "--val_tokens", "300", "--n_test", "5", "--n_long", "5"])
    algo_data.main()
    out = tmp_path / "data_algo_reverse"
    meta = json.load(open(out / "meta.json"))
    ids = np.fromfile(out / "train.bin", dtype=np.uint16)
    text = "".join(meta["chars"][i] for i in ids)
    questions = {line.split(">")[0].split("=")[0] for line in text.split("\n") if line}
    assert meta["train_unique_questions"] == len(questions)
