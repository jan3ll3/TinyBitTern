# Known limitations

TinyBitTern is research software. Known limitations, roughly in order of how much they matter to a user:

## Scope and evidence

* **Low-precision training, not low-precision arithmetic.** State is stored in 8-, 4- and 2-bit formats, but every
  matmul runs in bf16 and the quantisers and updates in fp32. No native integer or FP4 compute path exists.
* **Speed comparisons are single runs with a clip rule whose quality cost is measured only on a 6.8M model.** The packed path
  measured about 5% slower than compiled `train.py` with fp32 state at 53M and level at 490M, one run per size,
  with the fused kernel and a lagged gradient clip (`train_real.py --fast --clip_passes lagged`;
  [results.md](results.md)). On a 6.8M model, two same-seed runs with the lagged clip ended 0.005 nats better and
  0.058 nats worse than the exact clip, but the better run also used block recomputation, so the comparison is confounded by it ([results](results.md#proof-of-learning-on-cuda-2026-12-09)); over a full-length run
  at 53M and above it is not measured. The default exact clip runs two backward passes while the clip can bind,
  1.42× slower than the reference at 53M; on the 6.8M model that lasted 575 of 2,000 steps, at 53M and above it is
  not measured.
* **The memory advantage over the 8-bit Adam reference needs `--recompute`.** A reference trainer with
  8-bit Adam moments, a chunked head, activation checkpointing and the optimizer step inside backward (and no gradient
  clipping, while the packed path clips) used less
  memory than the packed path without recomputation at every size measured (1.14 against 2.50 GiB at 53M, 3.83
  against 4.71 at 490M, 7.73 against 8.57 at 1.09B). With block recomputation, about 20% slower, the packed path used
  the least steady-state allocated memory in the benchmark loop: 0.92, 2.05 and 3.74 GiB, at about the same speed as that reference; by reserved memory, cold start
  included, the packed path used 8% more at 53M (2.20 against 2.03 GiB; 1.21× less with the cache emptied after
  warm-up, one run each) and less at 490M and 1.09B ([results](results.md#8-bit-references-and-block-recomputation-2026-12-09)). `train_real.py --recompute`
  was run for 150 steps at 53M, where the evaluation at step 0 set a peak of about 2.25 GiB before any training
  step, and for 2,000 steps at 6.8M. The references'
  training quality was not compared, and `--recompute` has not been used in a full-length run.
* **Quality evidence is limited to small models.** The low-bit training state was measured at +0.009 nats at 53M
  with a simulated optimizer in which the embedding (49% of the parameters at this size) kept fp32 weights and fp32
  Adam state. The packed trainer itself was compared with an fp32-state reference only on a 6.8M model, for 2,000
  steps: +0.012 nats on average over three paired seeds (paired standard error 0.008; behind in all three pairs at
  every evaluation, by 0.06 at step 500). Three pairs do not establish equivalence
  ([results](results.md#packed-trainer-against-fp32-state-2026-12-09)). Runs from 1.09B to 2.01B were memory and throughput tests, not trained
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
* Non-finite gradients stop training, but the guard is coarse. `RealTrainer` (and so `train_real.py`) raises
  `FloatingPointError` when a step's gradient norm is not finite or above 1e18 (above about 1.8e19 one element's
  square overflows the fp32 second moment). On a two-pass step (the exact clip while it can bind) the check runs
  before anything is updated. On a one-pass or lagged step the weights were already updated inside backward, so the
  state may be damaged and the run has to resume from its last checkpoint. The packed optimizer states have no guard
  of their own; used directly, outside the trainer, they behave as follows. Checked on the GPU on one optimizer state
  (a 256 × 512 matrix; `followup_gpu_outputs.txt`). Plain step: one NaN or inf gradient element makes the layer's
  scale NaN for good; the loss is then NaN, which `train_real.py` detects at its next logged step. Fused kernel
  (`--fast`): no NaN is stored and nothing is reported, but the state is damaged. By the kernel's arithmetic, and
  consistent with the check's output (which did not print the weight), the weight whose gradient is NaN or inf is
  set to the lowest latent level (ternary −1). After an inf the block's moment scales are infinite: the next step
  sends the other 127 weights of the block to the lowest level too, and the block then takes no further Adam
  updates. On either path one finite element above about 1e19 overflows the second moment and stops the Adam
  updates of its block of 128 weights for good.

## Engineering

* **The fused optimizer kernel is opt-in.** `train_real.py --fast` turns it on together with the compiled lean
  layers; `TBT_LEAN_FAST=1` alone turns on only the layers. The published speeds use the kernel. With the
  compiled layers but no kernel the packed path measured 1.4× (one backward pass) to 1.9× (two) slower than the
  reference at 53M and 2.0× slower at 490M; with neither it has not been timed on the released code (3.3× to
  4.6× slower on 2026-11-19) ([results](results.md#audit-2026-12-09-a-fairer-reference-and-the-documented-command)).
* **Compiler fragility.** The compiled lean path carries workarounds for torch.compile behaviour and verifies itself
  on first use, falling back per function. Which functions run compiled can differ between machines. `tests/scripts/test_lean.py --device cuda` fails on the development GPU and is marked as an expected failure. Its
  single-layer checks now apply the bounds of the library's run-time check (on the GPU the compiled layer differs
  from the plain one in the last bit, which under bf16 can move a few 4-bit codes by one step) and pass. It then fails
  a whole-model check: on a 256-wide, 8-layer 4-bit model under bf16 autocast, the gradients of the compiled (`--fast`)
  layers and of the default layers agree in loss (1e-4) but not in direction (1 − cosine 0.25 against a bound of
  0.05; 60–110% per tensor). Both paths repeat exactly, and per-layer forward and backward agree; the cause is not
  found. The same model in fp32, and a smaller model in fp32 and bf16, pass. The `--fast` training runs reported here
  include whatever effect this has. The CPU test passes
  ([log](../benchmarks/results/2026-12-09-audit/test_lean_cuda_gpu.txt)).
* **Unexplained small shift after rounding changes.** The compiled layers in this release round differently in the
  last bit. One short regression run of a model trained through them shows a consistently slightly higher tail loss
  (about 0.02 nats, inside its tolerance); see [results.md](results.md#validation-of-the-released-code).
* **Bit-exactness of the fused kernel** with the plain step was established on one GPU, driver and PyTorch/Triton
  version; re-run the GPU tests after upgrades.
* **Inference is not optimised.** The 2-bit export unpacks weights to fp32 on every call. `scripts/export.py` requires
  CUDA; `scripts/generate.py`, `train_real.py --export`, `tbt.load_packed` and `tbt.real.load_exported` also run on
  the CPU.
* **Checkpoint formats are not self-describing.** `tbt-real-v1` does not record the model class or a schema version;
  `train.py` checkpoints cannot be resumed exactly.
* **Private PyTorch internals.** The packed trainer reads one gradient from an autograd node's saved tensors; the
  benchmarks and tests use profiler internals. These may break with PyTorch upgrades.
* **Tested environment:** Windows 11, Python 3.14, PyTorch 2.11.0+cu128, triton-windows 3.9.0 on an RTX 5060 Ti
  (Blackwell, sm_120). Continuous integration runs the CPU tests on Ubuntu with Python 3.12. GPU paths on Linux
  and on other GPUs are not tested.
* **Flat layout and unstable interfaces.** Modules sit directly in `tbt/` and the trainers at the repository root.
  Module paths, command-line options and checkpoint formats may change between 0.x releases.
