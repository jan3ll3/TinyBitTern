"""Regressions from the review of the test suite itself (CPU, a few seconds)."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from conftest import ROOT, SCRIPTS


def test_in_process_gpu_tests_carry_the_gpu_marker():
    """The fused-kernel tests run in this process on the GPU: `pytest -m gpu` must select them and a plain `pytest`
    must not, so they carry the marker and not only a skip when CUDA is missing."""
    import test_accum_kernels
    marks = test_accum_kernels.pytestmark
    assert "gpu" in [m.name for m in (marks if isinstance(marks, list) else [marks])]


def test_gpu_test_lean_is_not_a_blanket_xfail():
    """test_lean on the GPU has no excused failure any more (the former one is explained, docs/limitations.md): no
    xfail of any kind, and its whole-model bf16 check bounds the fast path by bf16's own effect on the default path."""
    import test_correctness
    for p in test_correctness.GPU:
        marks = getattr(p, "marks", ())
        assert not any(m.name == "xfail" for m in marks), p
    assert ("test_lean", []) in test_correctness.GPU
    src = (SCRIPTS / "test_lean.py").read_text(encoding="utf-8")
    assert 'print(f"KNOWN FAILURE:' not in src and "beyond what bf16 alone does" in src
    assert "xfail" not in (SCRIPTS.parent / "test_correctness.py").read_text(encoding="utf-8")


def test_test_real_finds_the_repository_root(tmp_path):
    """tests/scripts/test_real.py imports tbt and train.py and runs train_real.py from the repository root, from any
    working directory and without PYTHONPATH (--help stops right after the imports)."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    r = subprocess.run([sys.executable, str(SCRIPTS / "test_real.py"), "--help"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "--skip_cli" in r.stdout
    src = (SCRIPTS / "test_real.py").read_text(encoding="utf-8")
    assert 'CUDA_VISIBLE_DEVICES="-1"' in src and 'CUDA_VISIBLE_DEVICES=""' not in src
    assert (ROOT / "train_real.py").exists()


def test_scripts_import_without_pythonpath(tmp_path):
    """tests/scripts/test_lowbit.py imports train.py only at its section 13, after argument parsing, so --help would
    not reach that import: the whole script runs (CPU, a few seconds) from a foreign directory without PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    r = subprocess.run([sys.executable, str(SCRIPTS / "test_lowbit.py")], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "13. clip modes" in r.stdout and "ALL OK" in r.stdout, r.stdout[-2000:]
