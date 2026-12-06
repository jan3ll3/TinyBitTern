# Changelog

All notable changes to this project are recorded here. Versions follow [Semantic Versioning](https://semver.org);
before 1.0, minor versions may change interfaces and checkpoint formats.

## 0.1.0 (2026-12-05)

First release.

* Ternary-weight, 4-bit-activation transformer (`tbt.TernaryLM`) with BitLinear quantisers, optional Hadamard
  rotation and a 2-bit packed inference format.
* Packed low-bit trainer (`tbt.real.RealTrainer`, `train_real.py`): 8-bit latent codes on an adaptive mid-rise grid,
  4-bit Adam moments, fp16 embedding, memory-lean backward with 4-bit saved activations, updates inside backward,
  exact two-pass gradient clipping, checkpoint resume and export.
* Fused Triton optimizer kernel and compiled lean layers (opt-in), including a compiled head split and rotary step
  with a hand-written backward.
* The packed trainer rebuilds each ternary weight from its latent codes in forward and backward instead of keeping an
  int8 copy between them (`trainer.rebuild_ternary`, on by default; `TBT_CHECK_RECON=1` verifies it). Layer input
  preparation and the inverse RMS run inside the compiled layer function.
* Reference trainer (`train.py`) with fp32 or simulated low-bit optimizer state.
* Correctness tests, smoke tests, throughput, memory and matmul benchmarks, and curated results from 2026-12-05
  (packed path 194.5 ms against 186.0 ms per step at 53M with 2.50 against 8.12 GiB steady peak; level at 490M;
  1.09B in 8.57 GiB; single runs, lagged clip).
* Examples: quick start, algorithmic tasks, enwik8 compression, MNIST.
* Documentation of architecture, training mechanics, storage formats, results, datasets and limitations.
* Licensed under CC BY-NC 4.0.

Known open items in this release: the GPU bit-exactness assertions of `tests/scripts/test_lean.py` are out of date
and were not used for validation; a small, consistent tail-loss shift after the compiled layers' last-bit rounding
changes is unresolved (see `docs/results.md`); the lagged clip behind the published speed rows is not included.
