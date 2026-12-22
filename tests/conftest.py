"""Shared helpers for the test suite.

The correctness checks in tests/scripts/ are standalone scripts (they parse their own command line and print a
report). The pytest files here run each script in a fresh subprocess, so a check's own process-level state
(compile caches, generator state, peak-memory counters) cannot leak into another.

The subprocesses of CPU tests hide the GPU with CUDA_VISIBLE_DEVICES=-1 (an empty value is not enough on some
systems). GPU tests are opt-in: they carry the `gpu` marker, in-process ones included, and run with
TBT_GPU_TESTS=1 pytest -m gpu on a machine with a free CUDA GPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent / "scripts"


def gpu_requested() -> bool:
    return os.environ.get("TBT_GPU_TESTS", "").strip() not in ("", "0")


def pytest_collection_modifyitems(config, items):
    if gpu_requested():
        return
    skip = pytest.mark.skip(reason="GPU test: set TBT_GPU_TESTS=1 to run")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def run_python(args, tmp_path: Path, *, gpu: bool = False, timeout: int = 1800, cwd: Path | None = None):
    """Run `python <args>` with the repository root importable and private compile caches. With
    TBT_TEST_KEEP_CACHE=1 the caller's TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR are kept instead: a warm cache
    turns minutes of compilation per GPU script into seconds (the private default tests a cold start)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    keep = env.get("TBT_TEST_KEEP_CACHE", "").strip() == "1"
    if not (keep and env.get("TORCHINDUCTOR_CACHE_DIR")):
        env["TORCHINDUCTOR_CACHE_DIR"] = str(tmp_path / "inductor_cache")
    if not (keep and env.get("TRITON_CACHE_DIR")):
        env["TRITON_CACHE_DIR"] = str(tmp_path / "triton_cache")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"          # a timed-out script then shows how far it got
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    r = subprocess.run([sys.executable, *map(str, args)], cwd=str(cwd or tmp_path), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise AssertionError(f"exit code {r.returncode}\n--- stdout (tail) ---\n{r.stdout[-4000:]}\n"
                             f"--- stderr (tail) ---\n{r.stderr[-4000:]}")
    return r.stdout


@pytest.fixture
def run(tmp_path):
    def _run(args, **kw):
        return run_python(args, tmp_path, **kw)
    return _run
