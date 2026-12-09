# Changelog

All notable changes to this project are recorded here. Versions follow [Semantic Versioning](https://semver.org);
before 1.0, minor versions may change interfaces and checkpoint formats.

## 0.1.1 (2026-12-09)

Corrects performance claims made in 0.1.0 that did not hold when each published figure was checked against its raw
file and the comparisons were run again, and adds the switches needed to reproduce them. Measurements and details are in `docs/results.md`.

### Corrected

* The 0.1.0 quick-start command ran without the fused optimizer kernel: 1.9× slower than the reference at 53M
  (1.4× with one backward pass; 2.0× at 490M). Speed level with the reference needs the kernel and one backward pass
  per step (`--fast --clip_passes lagged`).
* Most of the 53M memory saving comes from computing the output head in chunks, which any trainer can do. Against a
  reference that also does it, the saving is 1.53× at 53M and 2.39× at 490M.
* What backward keeps: 0.1.0 described the saved activations as 4-bit. The 4-bit codes are about 9% of the bytes
  kept; the rest is each layer's float input, kept by reference (with `--recompute` only each block's input is kept). The quality claims are
  narrowed to what was measured: the 53M figure comes from a simulation of the low-bit state.
* The 1.52B feasibility check shows fit only: its training loss rose, and all of its steps used the exact clip.
* Smaller figures corrected: the full-precision baseline behind +0.071 nats, the exact clip's cost per step, the
  1.09B step and peak earlier on 2026-12-05, the 270M slowdown, the rule for switching to one backward pass.
* Updates inside backward and the two-pass clip are now credited to LOMO and PyTorch's optimizer-in-backward
  tutorial. A prior-work search added WAGE (8-bit integer latent weights for ternary networks), GXNOR-Net, Q-GaLore,
  COAT, ActNN, binary-network training on the edge, Unsloth's clip inside backward and torchao's low-bit
  optimizers to `docs/references.md`.

### Added

* `train_real.py --fast`: compiled lean layers and the fused optimizer kernel (`RealTrainer.set_fast`). The status
  line at the start says whether the kernel is actually in use (it needs CUDA, Triton and bf16 or fp32 block scales).
* `train_real.py --clip_passes lagged` (`--clip_lag`, `--clip_exact_steps`): the lagged one-pass gradient clip used
  for the published speed rows, as `tbt.real.LaggedClipTrainer`. On a 6.8M model it ended 0.005 nats better and 0.058
  worse than the exact clip in two same-seed runs, one of them with block recomputation (a confounded comparison); over full-length runs it is not measured. Lagged runs
  log `lagged_steps` and `lag_spikes`.
* `benchmarks/stepprof.py`: modes `default_chunked` (reference with a chunked head), `real1_lean` and `real2_lean`
  (compiled layers without the fused kernel); `real_lagged` now runs from this repository. Stronger reference modes
  `default_chunked_<8bit|oib|ckpt>` (8-bit Adam moments, optimizer step inside backward, activation
  checkpointing).
* Results of the review in `benchmarks/results/2026-12-09-audit/`, including a 150-step GPU run of
  `train_real.py --fast --clip_passes lagged` at 53M (83.5k tokens per second, fused kernel in use).
* Comparison with stronger conventional references (`benchmarks/results/2026-12-09-audit/`): with a chunked head,
  activation checkpointing and the optimizer step inside backward, an fp32 reference used less memory than the
  packed path at 53M (1.44 against 2.50 GiB, 13% slower) and more at 490M (6.56 against 4.71 GiB, 1.24× slower),
  and did not run at 1.09B. With 8-bit Adam moments as well (and no gradient clipping), the reference used less memory than the
  packed path at every size (1.14, 3.83 and 7.73 GiB against 2.50, 4.71 and 8.57 GiB at 53M, 490M and 1.09B); the
  packed path with `--recompute` allocated less than it in the benchmark loop (0.92, 2.05 and 3.74 GiB) at about the
  same speed, but reserved 8% more at 53M (cold start included).
* `train_real.py --recompute`: block recomputation from the command line (previously only `TBT_LEAN_RECOMPUTE=1`),
  shown in the status line.
* `examples/quickstart.py` reports exact-match accuracy on 200 words never seen in training, and takes `--seed`.
* Proof-of-learning runs on CUDA with the packed state: the quick-start example (94–100% held-out accuracy, three
  seeds) and a 6.8M language model on TinyStories (validation loss 9.06 → 1.93 in 2,000 steps), in
  `benchmarks/results/2026-12-09-audit/`.
* A paired comparison with fp32 state on the same 6.8M model (`train.py`, fp32 latent weights and AdamW, three
  seeds): the packed trainer ended 0.012 nats behind on average (paired standard error 0.008; behind in all three pairs). This does not establish equivalence.
* `RealTrainer` stops with `FloatingPointError` when a step's gradient norm is not finite or above 1e18. On a two-pass
  step nothing has been updated yet; on a one-pass or lagged step the run has to resume from its last checkpoint.
* `tests/scripts/test_lean.py`: on the GPU the single-layer checks of the compiled layers apply the library's
  run-time bounds instead of bit-exact agreement (the CPU still requires identical bits). `pytest -m slow` runs it
  with `--skip_time`: the CPU timing section asserts nothing and took over 30 minutes on some CI runners.
* `TBT_GPU_TESTS=1 pytest -m gpu` marks `test_lean` on the GPU as an expected failure: it fails a whole-model
  check in which the compiled layers' gradients under bf16 differ from the default layers' on a 256-wide, 8-layer
  model; the cause is not found (see `docs/limitations.md`).
* Smoke tests for `--clip_passes lagged` and `--fast`, a unit test for `set_fast`, and a test that `--recompute`
  leaves the logged losses unchanged.
* An example model: the 6.8M TinyStories model behind the README sample, trained by the packed trainer, published as
  a 5.7 MiB `.safetensors` file attached to the release, with a model card (`docs/example_model.md`).
  `tbt.load_packed` and `tbt.save_packed_safetensors` read and write this format without pickle;
  `scripts/to_safetensors.py` converts a packed export; `scripts/generate.py` takes `--device` and `--seed` and also runs
  on the CPU.

## 0.1.0 (2026-12-05)

First release.

* Ternary-weight, 4-bit-activation transformer (`tbt.TernaryLM`) with BitLinear quantisers, optional Hadamard
  rotation and a 2-bit packed inference format.
* Packed low-bit trainer (`tbt.real.RealTrainer`, `train_real.py`): 8-bit latent codes on an adaptive mid-rise grid,
  4-bit Adam moments, fp16 embedding, memory-lean backward that keeps 4-bit activation codes, updates inside backward,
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
changes is unresolved (see `docs/results.md`); the lagged clip behind the published speed rows is not included (added in 0.1.1).
