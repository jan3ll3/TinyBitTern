# Known limitations

TinyBitTern is research software. Known limitations, roughly in order of how much they matter to a user:

## Scope and evidence

* **Low-precision training, not low-precision arithmetic.** State is stored in 8-, 4- and 2-bit formats, but every
  matmul runs in bf16 and the quantisers and updates in fp32. No native integer or FP4 compute path exists.
* **Speed comparisons are single runs with a clip rule that is not shipped.** At the end of development the packed
  path measured about 5% slower than compiled `train.py` with fp32 state at 53M and level at 490M, one run per size,
  using a lagged gradient clip from the development workspace ([results.md](results.md)). The release's trainer
  offers exact two-pass clipping with an automatic one-pass mode, or no clipping; two-pass steps are slower.
* **Quality evidence is limited to small models.** The low-bit training state was measured at +0.009 nats at 53M
  with a simulated optimizer whose layout differs slightly from the packed trainer's; the packed layout itself was
  compared only on 6.8M and tiny models. Runs at 1.09B and 1.26B were memory and throughput tests, not trained
  models.
* **Single GPU only.** No data, tensor or pipeline parallelism; no gradient accumulation in the packed path (updates
  happen inside backward).
* **Model family:** decoder-only transformer with a tied embedding. The packed trainer does not support untied heads,
  `--quant none` or gradient accumulation.

## Numerical behaviour

* The 4-bit second moment is rounded to nearest; for weights whose gradient becomes quieter it can stay too large
  for many steps ("sticky v"). Its effect on long runs is not measured.
* 4-bit per-token absmax activations waste codes on heavy-tailed inputs (for example after the multiplicative gate).
* Shared weight scales across q, k, v and across gate, up (one scale per fused matrix).
* The one-pass clip mode can apply an unclipped step before switching back to two passes.
* GPU runs are not bit-repeatable; CPU runs are.

## Engineering

* **The fused optimizer kernel is opt-in in code.** `train_real.py` has no command-line switch for it; compiled lean
  layers are enabled with `TBT_LEAN_FAST=1`.
* **Compiler fragility.** The compiled lean path carries workarounds for torch.compile behaviour and verifies itself
  on first use, falling back per function. Which functions run compiled can differ between machines. The GPU
  assertions of `tests/scripts/test_lean.py --device cuda` that demand bit-exact agreement between compiled and plain
  arithmetic fail on the development GPU and are not used to validate this release: in bf16 a last-bit change in a
  4-bit network moves the whole-model gradient about as much as the compiled path does. They need rewriting as
  statistical checks; the CPU test passes.
* **Unexplained small shift after rounding changes.** The compiled layers in this release round differently in the
  last bit. One short regression run of a model trained through them shows a consistently slightly higher tail loss
  (about 0.02 nats, inside its tolerance); see [results.md](results.md#validation-of-the-released-code).
* **Bit-exactness of the fused kernel** with the plain step was established on one GPU, driver and PyTorch/Triton
  version; re-run the GPU tests after upgrades.
* **Inference is not optimised.** The 2-bit export unpacks weights to fp32 on every call. `scripts/export.py` and
  `scripts/generate.py` require CUDA (`train_real.py --export` and `tbt.real.load_exported` work on CPU).
* **Checkpoint formats are not self-describing.** `tbt-real-v1` does not record the model class or a schema version;
  `train.py` checkpoints cannot be resumed exactly.
* **Private PyTorch internals.** The packed trainer reads one gradient from an autograd node's saved tensors; the
  benchmarks and tests use profiler internals. These may break with PyTorch upgrades.
* **Tested environment:** Windows 11, Python 3.14, PyTorch 2.11.0+cu128, triton-windows 3.9.0 on an RTX 5060 Ti
  (Blackwell, sm_120). Continuous integration runs the CPU tests on Ubuntu with Python 3.12. GPU paths on Linux
  and on other GPUs are not tested.
* **Flat layout and unstable interfaces.** Modules sit directly in `tbt/` and the trainers at the repository root.
  Module paths, command-line options and checkpoint formats may change between 0.x releases.
