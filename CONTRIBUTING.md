# Contributing

Thank you for your interest in TinyBitTern. For now the project accepts **issues only**: bug reports, measurement
problems, questions and documentation corrections are welcome, but code changes are made by the maintainer. Pull
requests will be closed with a request to open an issue instead. To propose a larger change, describe it in an
issue so it can be discussed first.

## Reporting a bug

A good bug report lets someone else reproduce the problem. Please include:

* **What you ran:** the exact command or a short script, and the version (`pip show tinybittern`) or commit.
* **What happened and what you expected:** the full error message and traceback, or the numbers that look wrong.
* **Your environment:** operating system, Python, PyTorch and Triton versions, GPU model and driver (or "CPU only").
  `python -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda)"` covers most of it.
* **Whether the tests pass** on your machine: `pytest`, and where relevant `pytest -m slow` or
  `TBT_GPU_TESTS=1 pytest -m gpu` (GPU tests, the fused kernels included; for gradient accumulation and looped
  blocks on the GPU also `TBT_GPU_TESTS=1 TBT_TEST_DEVICE=cuda pytest -m gpu tests/test_accum_loop.py`).

Please do not attach datasets, checkpoints or other large files; describe how to create them instead.

## Reporting a measurement problem

If a speed, memory or quality number does not match what you see, include the conditions listed in
[benchmarks/README.md](benchmarks/README.md): GPU, software versions, model size, tokens per step, which state is
stored in low precision and which arithmetic runs in which precision, allocated and reserved peak memory, the
number of repeats and their spread. Absolute speed on one machine can vary by about 12% between batches of runs,
so comparisons are most useful when both configurations were run in the same batch.

## Questions and documentation

Questions about how something works are welcome as issues. If a page of the documentation is unclear or wrong,
name the page and say what you expected to find.
