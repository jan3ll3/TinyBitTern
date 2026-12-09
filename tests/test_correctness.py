"""Core correctness checks (tests/scripts/test_*.py), run as subprocesses.

CPU (default):
  test_quant       2-bit packing round trip; PackedBitLinear == BitLinear; STE; rotation sites; build_packed
  test_lowbit      simulated low-bit AdamW (LowBitAdamW): fp32 equivalence, grid properties, 4-bit m/v, clipping
  test_packed_opt  packed optimizer state == the simulation bit for bit; stored bytes; state_dict round trip
  test_lean        memory-lean forward/backward == autograd; block recompute; compiled path (aot_eager on CPU);
                   saved bytes per token at full scale (needs a few GB of RAM). Run with --skip_time: its CPU timing
                   of full-scale steps measures and asserts nothing, and on CPUs without fast bf16 it takes over 30
                   minutes (run the script directly to see it)
  test_real        RealTrainer: no float weight copies, gradients, two-pass clip, save/resume, export
                   (sections 1-6; section 7 is replaced by tests/test_training_smoke.py, section 8 needs a dataset)
GPU (TBT_GPU_TESTS=1): the same scripts with --device cuda, including the fused Triton optimizer kernel. test_lean is a
known failure on the GPU (marked xfail; a whole-model bf16 check of the compiled layers): see docs/limitations.md.
"""
from __future__ import annotations

import pytest

from conftest import SCRIPTS

CPU = [
    ("test_quant", []),
    ("test_lowbit", []),
    ("test_packed_opt", []),
    pytest.param("test_lean", ["--skip_time"], marks=pytest.mark.slow),
    pytest.param("test_real", ["--skip_cli", "--skip_compare"], marks=pytest.mark.slow),
]


@pytest.mark.parametrize("name,args", CPU)
def test_cpu(run, name, args):
    out = run([SCRIPTS / f"{name}.py", "--device", "cpu", *args])
    assert "Traceback" not in out


GPU = [
    ("test_quant", []),
    ("test_lowbit", []),
    ("test_packed_opt", []),
    pytest.param("test_lean", [], marks=pytest.mark.xfail(
        reason="known failure: whole-model bf16 gradients of the compiled layers differ from the default layers "
               "on the 256-wide model; cause not found (docs/limitations.md, Compiler fragility)", strict=False)),
    ("test_real", ["--skip_cli", "--skip_compare"]),
]


@pytest.mark.gpu
@pytest.mark.parametrize("name,args", GPU)
def test_gpu(run, name, args):
    run([SCRIPTS / f"{name}.py", "--device", "cuda", *args], gpu=True)
