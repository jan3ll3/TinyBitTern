# Known limitations

TinyBitTern is research software. Known limitations, roughly in order of how much they matter to a user:

## Scope and evidence

* **Low-precision training, not low-precision arithmetic.** State is stored in 8-, 4- and 2-bit formats, but every
  training matmul runs in bf16 and the quantisers and updates in fp32. Training has no native integer or FP4 compute
  path; only the packed trainer's evaluation multiplies int8 codes (`torch._int_mm`, exact int32 sums). Where memory
  traffic is not yet low-bit is listed [below](#low-bit-memory-traffic-what-is-not-low-bit-yet).
* **Speed comparisons are single runs with a clip rule whose quality cost is measured only on a 6.8M model.** The packed path
  measured about 5% slower than compiled `train.py` with fp32 state at 53M and level at 490M, one run per size,
  with the fused kernel and a lagged gradient clip (`train_real.py --fast --clip_passes lagged`;
  [results.md](results.md)). On a 6.8M model, two same-seed runs with the lagged clip ended 0.005 nats better and
  0.058 nats worse than the exact clip, but the better run also used block recomputation, so the comparison is confounded by it ([results](results.md#proof-of-learning-on-cuda-2026-12-09)); over a full-length run
  at 53M and above it is not measured. The default exact clip runs two backward passes while the clip can bind,
  1.42× slower than the reference at 53M; on the 6.8M model that lasted 575 of 2,000 steps, at 53M and above it is
  not measured.
* **At 53M the memory advantage over the 8-bit Adam reference is small.** A reference trainer with 8-bit Adam
  moments, a chunked head, activation checkpointing and the optimizer step inside backward (and no gradient clipping,
  while the packed path clips) allocated 1.14, 3.83 and 7.73 GiB at 53M, 490M and 1.09B, measured with 0.1.1's code
  (it needs `bitsandbytes`, which the environment of the 0.1.2 runs does not have). With 0.1.2 the packed path
  allocated 1.10, 2.37 and 4.36 GiB without recomputation, and 0.86, 1.88 and 3.51 GiB with it, 8–13% slower; by
  reserved memory, cold start included, it used 5% more than that reference at 53M without recomputation (2.13
  against 2.03 GiB) and less in every other case ([results](results.md#012-against-the-references-2026-12-21)).
  With 0.1.1's code the reference allocated less than the packed path without recomputation at every size
  ([results](results.md#8-bit-references-and-block-recomputation-2026-12-09)). `train_real.py --recompute`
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
* **Single GPU only.** No data, tensor or pipeline parallelism. Gradient accumulation in the packed path (0.1.2,
  `--accum`) holds a sum per tensor during a step, in 32, 16, 8 or 4 bits (4, 2, 1.016 or 0.516 bytes per weight).
  Its 8- and 4-bit sums add noise (see the [changelog](../CHANGELOG.md)). Its quality has been measured on small CPU
  models and on one 6.8M GPU model, where with 32-, 16- or 8-bit sums it trained as one batch of the same sequences
  and with 4-bit sums ended 0.018 nats behind ([results](results.md#012s-options-on-the-68m-model-2026-12-21)).
  Above that size it has had only 30-step memory and speed runs at 490M and 1.09B
  ([raw results](../benchmarks/results/2026-12-16-0.1.2/memory.json)), recorded with code from before `6d3ad5c` was
  committed, which did not take the fallback fixed in this release. All of them were run again with this release's code
  ([performance](performance.md#gradient-accumulation-speed-2026-12-21)), one run each of up to 30 steps.
  Every add rounds the whole running sum again, so the sum's error grows with the number of adds K: for
  independent gradients (the worst case) as sqrt(K) relative to the sum. Measured on a 256 x 384 sum
  (`tests/test_numerics.py`, `benchmarks/review_bench.py --group sum-noise`), relative error at K = 4 / 16 / 64:
  8 bits 0.015 / 0.028 / 0.055; 4 bits 0.28 / 0.56 / 1.2. Neither is biased. Past about 16 adds a 4-bit sum is
  mostly rounding noise, and its norm reads 1.5 to 4.5% high at K = 1 to 8, which moves the clip. 4-bit sums are
  experimental: keep K small (few micro-batches, few loop iterations) or use 8 bits.
* **Model family:** decoder-only transformer with a tied embedding, optionally with a looped core (0.1.2). A looped
  core saves weights and optimizer state, not compute or activations: every executed block pass costs a block's
  forward and backward and keeps its own activations (the rebuild and block recomputation reduce the latter). Its
  gradients are sums over the core's uses (see the bullet above for low-bit sums). Every executed pass computes its
  keys and values from its own input, so looped passes cannot share one another's: the KV cache of `tbt/infer.py`
  (0.1.2) holds one entry per executed pass, not per physical block. So far looped blocks have not been run on the GPU above 6.8M.
  On the 6.8M model (2,000 steps, three seeds) a core of blocks 2–5 run twice was level with the plain 8-block model
  and 0.010 nats behind 12 plain blocks, at the 12-block model's compute
  ([results](results.md#012s-options-on-the-68m-model-2026-12-21)); `benchmarks/review_bench.py --group loops` runs
  the comparison at other sizes.
  The packed trainer does not support untied heads or `--quant none`.
* **Long-context attention and the byte H-Net (0.1.2)** have had short speed and memory measurements on one GPU and
  their CPU tests. Grouped-query attention (2 key/value heads) and a 64-token window have had one quality run, on
  the 6.8M model at 256 tokens, where they were within the seed-to-seed noise of the default; long context itself
  is untested, and the H-Net has had no quality run. Grouped-query attention and windows run through FlexAttention on
  CUDA (bf16 / fp16, at least 128 positions) and through masked SDPA otherwise, which grows with T^2 and repeats kv
  heads: fine for tests, not for long sequences. Chunked prefill in `tbt/infer.py` repeats the kv heads for each
  chunk after the first (a temporary [B, H, positions so far, D] per tensor, with a [chunk, positions] mask), so
  its memory grows with the prompt beyond the cache itself; decoding one position at a time does not repeat them.
  The H-Net's router, width projections and residual projection are small fp32 matrices on AdamW, outside the
  packed low-bit state. There is no incremental H-Net inference: `HNetTrainer.logits` and `load_export` run the
  whole sequence again for every new byte (no cache for the encoder, the core's chunks or the decoder). The
  release has the model, its trainer and a toy example (`examples/hnet_toy.py`), not the data pipeline or the
  launcher of a pretraining run. The boundary budget bounds the core's chunks per row by D + floor(cap * (T - D) /
  128) for D documents in T bytes: a fit check that forces every boundary must use the most documents a row can
  hold (`worst_case_docs`), not a single one.

## Numerical behaviour

* The 4-bit second moment is rounded to nearest; for weights whose gradient becomes quieter it can stay too large
  for many steps ("sticky v"). Its effect on long runs is not measured.
* 4-bit per-token absmax activations waste codes on heavy-tailed inputs (for example after the multiplicative gate).
* Shared weight scales across q, k, v and across gate, up (one scale per fused matrix).
* The one-pass clip mode can apply an unclipped step before switching back to two passes.
* GPU runs are not bit-repeatable; CPU runs are.
* The integer forward changes CUDA results in the last bits, and a 4-bit model amplifies that. Each layer's output is
  the exact integer sum of codes times one fp32 scale; the bf16 path it replaces multiplied `q * s` by `t * ws` with
  both operands rounded. Per layer the integer result is closer to the exact product (relative error 1.66e-3
  against 2.36e-3 at 490M shapes), but a different last bit can move a 4-bit code that sits on a rounding boundary in
  the next layer, and the network carries that on. That is what failed the GPU gradient check in
  `tests/scripts/test_real.py` after the integer forward landed (loss off by 1.3e-5, one gradient by 1.7e-2 of its
  largest entry, against a tolerance of 2e-5): its plain-autograd reference still computed the bf16/fp32 product.
  The reference layers in `test_real.py` and `test_lean.py` now compute, on CUDA, the integer path's arithmetic from
  an fp64 product (exact here), so the check again tests the implementation against its intended arithmetic, to the
  same tolerance; with `TBT_LEAN_INT_MM=0`, or on the CPU, they compute the float product as before. How far the
  integer path moves training away from the bf16 path is a separate question, measured only by paired runs so far
  (a d512 x 8 model, 600 steps: validation loss 2.6636 against 2.6656).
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
  on first use, falling back per function. Which functions run compiled can differ between machines.
  `tests/scripts/test_lean.py --device cuda` had one known failure on the development GPU, explained in 0.1.2: on a
  256-wide, 8-layer 4-bit model under bf16 autocast, the gradients of the compiled (`--fast`) layers and of the
  default layers agree in loss (1e-4) but not in direction (1 − cosine 0.18–0.25 over four seeds, against a fixed
  bound of 0.05). The compiled path is not wrong: against the default path in fp32, both bf16 paths are equally far
  off (1 − cosine 0.40–0.44, gradient norms within 2%). At initialisation, on 99 tokens, this model's gradient
  direction is that sensitive to last-bit rounding through its 4-bit per-token activations, and bf16 alone moves it
  further than the compiled path's different rounding does. The check now bounds the compiled path by that: no
  further from the default path than bf16 moves the default path, and no further from the fp32 gradient than the
  default path. It passes; the loss bound is unchanged. Single-layer checks apply the bounds of the library's
  run-time check, as before.
  The full script on the GPU (more than 2 minutes, first run whole for this release on 2026-12-21, so the failures
  below had gone unseen) fails one check, also on 0.1.2's first commits (`a170406`): on the 60-wide test model with
  Hadamard rotations on every layer, the compiled input preparation (`_fast_layer_prep_in`, norm and 4-bit
  quantization) matches the default arithmetic on its first call and differs on a later one (0.25% of the codes),
  which the script requires never to happen; the run-time check catches it and that function falls back to the
  default arithmetic. Why the compiled function's codes differ on later inputs is not yet known. A second failure of
  that run was the test's own (it compared kept tensors by shape; with the fused FFN backward the down layer keeps
  the same bytes in one tensor) and is fixed.
* **Unexplained small shift after rounding changes.** The compiled layers in this release round differently in the
  last bit. One short regression run of a model trained through them shows a consistently slightly higher tail loss
  (about 0.02 nats, inside its tolerance); see [results.md](results.md#validation-of-the-released-code).
* **Bit-exactness of the fused kernel** with the plain step was established on one GPU, driver and PyTorch/Triton
  version; re-run the GPU tests after upgrades.
* **The fused kernels of the gradient sums** (`tbt/accum_kernels.py`, on by default on CUDA with Triton) round with
  their own Philox numbers, keyed on the trainer seed, the update and the tensor. They agree with the PyTorch path
  (`TBT_ACCUM_KERNELS=0`, and always on the CPU) in distribution, not in bits, and the path that adds a ternary
  layer's weight gradient inside its matmul keeps that gradient in fp32 where the formed one is rounded to bf16, so
  switching the kernels on or off changes results. Their tests are GPU tests (`TBT_GPU_TESTS=1 pytest -m gpu`).
* **Inference is not optimised.** The 2-bit export unpacks weights to fp32 on every call (see
  [below](#low-bit-memory-traffic-what-is-not-low-bit-yet)). `scripts/export.py` runs on CUDA by default and on the
  CPU with `--device cpu`; `scripts/generate.py`, `train_real.py --export`, `tbt.load_packed` and
  `tbt.real.load_exported` also run on the CPU. The loaders read with `weights_only=True`.
* **Checkpoint formats are not self-describing.** `tbt-real-v1` does not record the model class or a schema version;
  `train.py` checkpoints cannot be resumed exactly.
* **Private PyTorch internals.** Three calls in the packed trainer may break with PyTorch upgrades. With `--fast`, the
  fused optimizer step reads the current stream through `torch._C._cuda_getCurrentRawStream` on every step, with no
  fallback (plan: fall back to the public `torch.cuda.current_stream(device).cuda_stream` when it is missing). The
  evaluation multiplies codes with `torch._int_mm`, and falls back to an fp32 matmul with the same numbers when that
  raises `RuntimeError` or `NotImplementedError`. The trainer scales the gains' and biases' gradients with one
  `torch._foreach_mul_` call (the same bits as a `mul_` per tensor; plan if it goes: that loop). The head's gradient of the embedding reaches the trainer through
  `chunked_ce`'s public `on_embed_grad` callback. The memory accounting (`tbt.lean.saved_for_backward`, which reads
  built-in autograd nodes' `_saved_*` fields), the benchmarks and the tests also use internals.
* **Tested environment:** Windows 11, Python 3.14, PyTorch 2.11.0+cu128, triton-windows 3.9.0 on an RTX 5060 Ti
  (Blackwell, sm_120). Continuous integration runs the CPU tests on Ubuntu with Python 3.12. GPU paths on Linux
  and on other GPUs are not tested.
* **Flat layout and unstable interfaces.** Modules sit directly in `tbt/` and the trainers at the repository root.
  Module paths, command-line options and checkpoint formats may change between 0.x releases.

## Low-bit memory traffic: what is not low-bit yet

The project's goal is low-bit storage and low-bit memory traffic wherever the math allows. The training state
between steps is low-bit, and so are the fused optimizer step and, on CUDA, the traffic of 16-, 8- and 4-bit
gradient sums (the default sums are fp32, see below). The paths below still hold activations in 16 or 32 bits, or
move or hold tensors the size of a weight matrix (or the embedding) in fp32, fp16 or int8. Done in 0.1.2, on CUDA:
the forward matmul on integer codes, the rebuild of q, k, v, gate/up and the mid-block residual from codes, and the
optimizer reading low-bit sums in place (see the CHANGELOG). The rest is listed with its plan.

* **Float activations kept for backward.** With the integer forward on CUDA (the default), backward rebuilds
  attention's q, k, v, the FFN's gate and up, and the fp32 mid-block residual from codes the layers keep anyway, bit
  for bit (`lean.configure(rebuild=...)`; 48% less peak memory at 490M for 11-14% more step time). Before that, at
  the 53M shape, the float tensors were 118,284 of the 130,572 bytes kept per token (91%; [training.md](training.md)),
  the 4-bit codes the other 9%. Still kept in
  float: each block's input (the residual stream, fp32 under autocast, 4 bytes per value), which the qkv layer's
  RMSNorm backward needs; the attention output (bf16), which the o layer's norm backward needs; and attention's own
  log-sum-exp per row. Without the integer path (CPU, `act_bits` 16, a float latent) nothing is rebuilt; the only
  mitigation there is `--recompute`. Plan: (1) keep the block input as bf16 plus a stochastically rounded
  correction only where an option asks for it (lossy, needs a quality run); (2) keeping the block input and the
  attention output as int8 is now an option, `TBT_KEEP_INT8=row|64` (off by default; weight gradients within 1% of
  the exact backward's in the tests, 0.40% on a 2.96B model); (3) FP8 attention where the GPU's
  kernels accept it.
* **The tied embedding's weights.** `PackedFP16State` stores the embedding as fp16 with 4-bit moments: 3.03 bytes
  per weight, against 2.03 for a ternary weight. The embedding is 49% of the parameters at 53M, 13% at 490M and
  7.5% at 1.09B. Plan: 8-bit latent codes with a bf16 scale per block of 128 and stochastic rounding, as the
  ternary states use (about 2.03 bytes per weight with the moments). This changes the model's numbers, so it needs
  a quality run: the 53M simulation kept the embedding in fp32, so no result covers a low-bit embedding yet.
* **The head's copy of the embedding.** In training on CUDA there is none any more: the head's three matmuls run in
  fp16 on the stored weight (each token chunk, not the embedding, is converted), with the softmax gradient formed
  unscaled and the 1/n applied in fp32 after the matmuls; against an fp64 reference this is more precise than the
  bf16 head it replaces (at 4,096 x 1280 x 50,304: d/dh error 4.0e-3 -> 1.7e-3, d/dembedding 3.4e-3 -> 2.4e-5), and
  the head's forward went from 42.9 to 36 ms per step at 490M together with the fp32 accumulation of its embedding
  gradient. Left: evaluation, inference and the CPU still cast the whole fp16 embedding to bf16 (autocast) or fp32
  for the head, 2 or 4 bytes per embedding weight per call. Plan: the same fp16 head in `eval_forward`, and a
  Triton kernel that converts embedding tiles in registers where fp16 matmuls are slow.
* **Inference layer.** On CUDA, `PackedBitLinear.forward` multiplies the int8 activation codes by the stored 2-bit
  codes in the integer kernel, which decodes them in registers (2 bits of weight traffic per weight; exact, so
  `verify_export` still matches; 0.15 -> 0.04 ms per 1280 x 1280 layer at one token). On the CPU it still unpacks the
  codes to an int8 matrix per call (1 byte per weight). `BitLinear`'s evaluation path (no gradient) forms an fp32
  ternary copy of its latent per call; it is the simulation path. The example evaluators (`algo_eval`,
  `enwik8_eval`, `mnist_eval`) score with an fp32 `TernaryLM`, and `examples/enwik8_roundtrip.py` runs its whole
  encode/decode round trip on a permanent fp32 copy of the weights (`load_packed(unpack_once=True)`). Plan: move them to the packed
  model, which is now the faster one on CUDA.
* **Evaluation in the packed trainer.** On CUDA each layer multiplies straight from the optimizer's int8 latent codes
  in the integer kernel, so evaluation holds no copy of any weight (it held int8 codes of every matrix at once
  before, about 0.94 GiB at 1.09B), and `weight_stats` takes its statistics from a histogram of the codes instead of
  an fp32 copy and a sort per matrix. On the CPU the int8 copies remain.
* **The head's gradient of the embedding.** `chunked_ce` forms it as one fp32 [vocab, d] tensor during the forward
  pass, and it lives through the whole backward pass: about 103 MB at d = 512 and 335 MB at d = 1664 (vocabulary
  50,304), once per micro-batch with accumulation. Plan: first store it in bf16 after accumulating each chunk in
  fp32 (half the bytes); then keep only the per-token inputs and log-sum-exp and form the gradient in vocabulary row
  blocks inside the embedding's update, or, with accumulation, add it into the embedding's gradient sum block by block
  inside `chunked_ce`.
* **Gradient sums.** `accum_bits` defaults to 32, so every summed tensor holds 4 bytes per weight. Plan: default to 8
  (1.016 bytes per weight, fused kernels). The 6.8M GPU runs found 8-bit sums level with 32-bit ones (−0.001 nats,
  standard error 0.002, three seeds), as `tests/test_accum_loop.py` measures on the CPU; a larger model has not been
  checked ([results](results.md#012s-options-on-the-68m-model-2026-12-21)). The fused optimizer step reads the sums in place (16-bit values, or 8- and 4-bit codes and block scales, with the clip
  factor and 1/n as one coefficient); the plain PyTorch step (CPU, or `fast=False`) still reads them
  back as an fp32 tensor. At 32 bits, reading a sum back (`GradAccumulator.take()`) returns the fp32 buffer itself and
  writes nothing.
* **Gradients entering the packed optimizer.** The fused kernels read a bf16 weight gradient or a low-bit sum as it
  is; the embedding's gradient is still fp32 (4 bytes per weight). Plan: the embedding's gradient formed in row
  blocks inside its update (see the head's gradient above).
* **Grid rebuild.** A step that rebuilds the latent grid (rare) runs as plain PyTorch over fp32 temporaries, bounded
  to `rebuild_chunk` weights at a time but many launches per matrix, and its histogram widens the codes to int64 for
  `torch.bincount` (about 9 bytes per weight of traffic). Plan: fuse the rebuild into the fused optimizer kernel
  (separate old and new grid steps after the chunked histogram) and count the int8 codes in a small Triton
  histogram that reads 1 byte per weight.
* **Eager lean layers under bf16 autocast** (the trainer's default without `--fast`). The gated ReLU² hands the down
  projection an fp32 [tokens, ffn] input, and the backward pass forms fp32 temporaries for it: twice the bytes of
  bf16, kept for parity with the reference trainer's autocast arithmetic. The compiled layers (`--fast`) form the
  product and its codes in one kernel and write bf16. Plan: make the compiled layers the trainer's default once the
  known GPU failure under Compiler fragility is resolved. Also to check: whether every recomputed block's kept input
  is bf16 under autocast in real runs (one test configuration keeps it in fp32).
* **Training matmuls.** The forward matmul runs on integer codes (int8 tensor cores, exact; `tbt/tern_kernels.py`).
  The backward matmuls do not: one operand of each is the float output gradient dy, so they run in bf16 at the
  GPU's bf16 rate. Kernels that read the int8 weight codes (input gradient) or the 4-bit activation codes (weight
  gradient) directly were measured and were not faster than cuBLAS on the bf16 operands, because both matmuls are
  compute-bound and the compiled path builds the bf16 operand cheaply; they were not kept. Plan: an opt-in int8 or
  FP8 dy with stochastic rounding (unbiased; measured at 2.1-2.5x the bf16 rate for the input gradient), which
  changes the gradients and so needs a quality comparison before it can become a default.
* **Host memory at start-up.** A fresh run builds the float `TernaryLM` on the host (4 bytes per weight) before
  converting it, one matrix at a time, to packed state. Plan: initialise, quantise and free one layer at a time. A
  resume builds no float model, but reads the whole checkpoint into host memory (about 2 to 3 bytes per weight).
  Plan: `torch.load(mmap=True)` when the device is not the CPU (on the CPU the mapping would keep the file open, and
  Windows would then refuse to replace the checkpoint).
* **Simulation paths.** `train.py`, `LowBitAdamW` and `BitLinear`'s training forward keep fp32 latent weights by
  design: they are the quality reference and the test oracle. Large runs belong on the packed trainer.
