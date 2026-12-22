# Changelog

All notable changes to this project are recorded here. Versions follow [Semantic Versioning](https://semver.org);
before 1.0, minor versions may change interfaces and checkpoint formats.

## 0.1.2 (unreleased)

**CUDA training is not bitwise identical to 0.1.1.** Where supported (CUDA with Triton, activation codes of at most 8
bits, the packed trainer), these are on by default: the forward matmul on integer codes, the rebuild of activations
from codes in backward, the fp16 output head, and the exact clip in one backward pass (which holds each layer's bf16
weight gradient during such a step). Looped blocks add executed depth without adding weights, but they still add
compute and kept activations per executed block. 4-bit gradient sums remain experimental. Every measurement below is
from one GPU (RTX 5060 Ti 16 GB) and one configuration each, mostly short runs: none of them is a convergence or
model-quality claim.

Two options for the packed trainer, both off by default: gradient accumulation and looped blocks. On the CPU a run
without them is the 0.1.1 run, step for step; on CUDA the output head now runs in fp16 and accumulates its embedding
gradient in fp32 (more precise, so not the same bits; see Changed), and the one-pass clip's norm is summed in another
order; every update is otherwise the one 0.1.1 computes. 0.1.1 checkpoints and exports load unchanged.

Two model additions, neither used unless asked for: long-context attention options for `TernaryLM` (grouped-query
attention, sliding windows, RoPE scaling; their defaults are the 0.1.1 model) and a byte-level H-Net with a packed,
document-isolated trainer (`tbt/hnet.py`, `tbt/hnet_packed.py`). The attention options have had one 6.8M quality
run at 256 tokens (see Not covered); the H-Net has had none. How
the changes from the research branches were chosen is in [docs/0.1.2-revision.md](docs/0.1.2-revision.md).

### Added

* **Long-context attention** (`Config(n_kv_heads, window, global_blocks, rope_scale)`; `train_real.py --n_kv_heads
  --window --global_blocks --rope_theta --rope_scale`). Grouped-query attention shares each key/value head among
  `n_heads / n_kv_heads` query heads without repeating it; `window` limits every block not in `global_blocks` to a
  causal sliding window; `rope_scale` interpolates positions to extend a trained context. Grouped heads or a window
  run through `tbt.model.attend` (FlexAttention on CUDA for bf16 / fp16 and at least 128 positions, masked SDPA
  otherwise); multi-head attention without a window is SDPA as before. The defaults are the earlier model, and a
  checkpoint without the fields loads as before. `tbt/infer.py`: a preallocated per-pass KV cache with int8 entries
  and chunked prefill (`examples/cached.py` still covers multi-head attention only). 490M with grouped-query
  attention: +14% tokens/s at 512 positions, +53% at 4,096 with windows. `tests/test_long_context.py` (CPU),
  `tests/test_long_context_gpu.py` (GPU).
* **Byte-level H-Net** (`tbt/hnet.py`, `HNetConfig`, `ByteHNet`): bytes in, a windowed byte-rate encoder, a router
  that sets boundaries from the cosine of adjacent encoder states, a TinyBitTern ternary core over the chunks, a
  moving-average dechunk and a byte-rate decoder; causal by construction (`tests/test_hnet.py` checks it by
  perturbation). No tokenizer in the path.
* **Packed H-Net trainer** (`tbt/hnet_packed.py`, `HNetArch`, `HNetTrainer`, `Packed`): the H-Net on the packed
  trainer's engine (lean blocks, packed ternary states, gradient accumulation and sums). Documents are packed into
  fixed-length byte rows with attention isolated per document in the encoder, the core and the decoder; the core
  takes grouped-query attention, windows and a looped section; RoPE tables follow the batch's length, so the
  training context can change between checkpoints; a causal boundary budget, per document, keeps at most
  1 + floor(cap * j / 128) chunks up to offset j (`boundary_cap`, default 48), so a row of T bytes and D documents
  sends at most D + floor(cap * (T - D) / 128) chunks to the core (`chunk_bound`; `force_boundaries` with
  `worst_case_docs` is the fit check that reaches it); the router's ratio loss and routing counters cover the
  positions with a target, so padding changes neither; the loop passes or every block can be recomputed in
  backward, with the same results. `HNetTrainer.save` / `load` / `export` and `load_export` round-trip the trainer
  and its inference file (bit-identical logits on the CPU); `load` also reads a pretraining run's checkpoint
  (`tbt-hnet-pretrain-v1`). The router, the
  width projections and the residual projection (small fp32 matrices, `RealTrainer.extra_fp`) stay on AdamW; the
  transformer matrices are ternary with packed state. The core's grouped-head FlexAttention uses a backward tiling
  9% faster on an RTX 5060 Ti (`TBT_FLEX_BWD=0` restores the defaults; the same arithmetic).
  `examples/hnet_toy.py` trains one on generated toy documents on the CPU (47 s) and checks the round trip; the
  data pipeline and launcher it was developed with are not part of the release. `tests/test_hnet_packed.py` (CPU).
* **Keeping the float layer inputs as int8** (`TBT_KEEP_INT8=row|64`, off by default): on the compiled fast path the
  layer inputs kept for backward by reference (the fp32 block input and the bf16 attention output) are kept as int8
  with one fp32 scale per row (one Triton pass) or per 64 values, shared by the layers that keep the same tensor.
  It changes the backward's arithmetic: weight gradients within 1% of the exact backward's on the test model; on a
  2.96B H-Net, 0.40% (worst add 0.65%), peak 13.35 → 11.86 GiB for 0.03-0.05 s more per micro-batch.
* **Split into heads + RoPE and its backward as one Triton kernel each** (`fused_kernels.split_rope`,
  `unrope_merge`, on by default for multi-head layers), bit-identical to the compiled functions they replace: at
  batch 8, 2,048 positions and 16 heads of 64, 2.40 → 0.53 ms forward and 3.23 → 0.65 ms backward; at batch 16,
  1,024 positions and 20 heads of 64, level forward and 1.31 → 0.72 ms backward. Grouped kv heads keep the compiled
  functions (no faster there, and 1 GiB more peak at 2.96B). `TBT_ROPE_KERNELS=0` turns the kernels off.
* `tests/test_revision_kernels.py` (GPU tests) for the RoPE kernels, the one-pass decode, the contiguous sum add,
  the 8-bit add's random draws, `TBT_KEEP_INT8` and the optimizer's read of sums.

* **Experimental integer backward** (`train_real.py --grad_mm bf16|int8_dx|int8_dw|int8`, `TBT_LEAN_GRAD_MM`; off by
  default, bf16 stays the reference). The backward's dX and dW matmuls run on int8 codes of the output gradient
  (`tbt/int_backward.py`): dX with one scale per token and block of 64 columns, dW with the activation scale folded
  into the gradient and one scale per output row and block of 64 tokens. Each block's product is an exact int32
  sum, scaled and added in fp32, so no single scale is applied across a reduction whose scales vary. 490M, batch 16:
  17,750 tokens/s against 14,423 (separate processes), no change in memory; weight gradients within 1.2e-2 of the
  bf16 backward's (its own run-to-run difference: 3.1e-3), no growth with depth or through a looped core.
  `benchmarks/grad_mm_proto.py` (isolated, on captured gradients) and `benchmarks/grad_mm_check.py` (whole model)
  measure it; `autotune.py --experimental` searches it. See docs/performance.md.
* **Fused prep and fused FFN backward** (`tbt/fused_kernels.py`, on by default, the compiled path's arithmetic):
  RMSNorm, gain, activation quantization and packing in one pass per row; the down layer's norm backward, the
  squared-ReLU gate backward and both input gradients in one kernel. 490M, batch 16: 615 → 566 ms per step
  (about 14,450 tokens/s). `TBT_LEAN_FUSED_PREP=0`, `TBT_LEAN_FUSED_FFN_BWD=0` turn them off.
* **cuDNN attention as an option** (`TBT_LEAN_ATTN=cudnn|flash|efficient|math`; default unchanged).
* `benchmarks/kernel_breakdown.py`: each compiled function's time against its memory and matmul floors, and the
  backward by autograd node.
* **Gradient accumulation** (`RealTrainer(accum=N)`, `train_real.py --accum N`). Each micro-batch's gradients are
  added into one sum per tensor as the gradient of its summed loss (`chunked_ce(reduction="sum")`); after the last
  micro-batch the sums are divided by the update's number of valid targets and every state steps once, so
  micro-batches of different sizes, or masked differently, give the gradient of the whole batch. A micro-batch whose
  targets are all `-100` adds nothing to the value of the sums (with a mean loss it would have been 0 / 0), though at 8
  and 4 bits its add still re-rounds the stored sums, which adds unbiased noise; an update with no valid target at
  all raises `ValueError` before anything is updated. An update takes exactly `accum` micro-batches: from a list of
  another length, or an iterator that ends early, it raises `ValueError`, again before anything is updated. Because the sums
  are held, the global-norm clip is exact with one backward pass per micro-batch (the two-pass clip is not used).
  The update reads one pair of numbers back from the device (loss and norm), at the end. `step` also takes an
  iterator of (x, y) pairs, so each micro-batch can be built when it is needed (`train_real.py` does).
  With 32-bit sums the stepped gradient equals the whole batch's to fp32 rounding (largest difference 4.6e-7 of a
  tensor's largest entry in the tests, clip included).
* **Precision of the sums** (`accum_bits`, `--accum_bits 32|16|8|4`): 4, 2, 1.016 or 0.516 bytes per summed
  weight, held only during a step (`tbt/accum.py`). At 32 bits an add is one in-place add into the sum, in any
  layout. On the PyTorch path, adds and norms of the 16-, 8- and 4-bit sums work through a tensor in chunks of 2^20
  weights, so their workspace does not grow with the tensor (`workspace_bytes`: 64 MiB below 32 bits; a gradient
  that is not contiguous in memory, such as a transposed view, is read a chunk at a time too, at most two rows more).
  On the CPU the process peak grew 40 to 58 MiB beyond the gradient and the sum at 16M and at 48M weights alike, for
  every precision and layout (the measurement includes freed chunks the heap keeps); a whole-tensor add had taken
  595 MiB at 16M. There, the stochastic rounding draws from a random stream of its own, kept in checkpoints, so the
  optimizer's draws do not depend on `accum_bits`. Below 32 bits every add rounds stochastically, so the sums are
  unbiased, but they add noise. Measured on the test model, 8 micro-batches of 2 sequences, relative error of the stepped
  gradient against 32-bit sums (worst tensor / mean): 16-bit 0.9% / 0.6%, 8-bit 3.8% / 2.8%, 4-bit 62% / 48%. For
  scale, the exact gradient of another batch of the same size differed by 144% on average. A looped 4-layer model
  learned the test task with 4-bit sums as well as with 32-bit sums in a 60-step run (one seed); nothing longer
  was run.
* **Fused GPU kernels for the sums** (`tbt/accum_kernels.py`, CUDA with Triton): the add, norm and read of a 16-, 8-
  or 4-bit sum each take one pass over the tensor and no workspace, so the memory traffic is what the format needs
  (at 8 bits: the gradient read once, the code read and written once). A ternary layer whose input width is a
  multiple of 128, with kept activation codes (`act_bits` 4 or 8), under bf16 autocast, never forms its weight
  gradient, whatever `accum_bits` is: the weight-gradient matmul adds each tile into the sum while it is still in
  registers (`GradAccumulator.add_matmul`). A 32-bit sum is otherwise added and read by plain PyTorch in place.
  The kernels' stochastic rounding uses Philox keyed on the trainer seed, the update and the tensor's name, with the
  add number as counter, so nothing has to be saved or replayed. The arithmetic is the PyTorch path's but the random numbers are not, so the two paths
  agree in distribution, not in bits; the matmul path also keeps the weight gradient in fp32 where the formed one is
  rounded to bf16. `TBT_ACCUM_KERNELS=0` keeps the PyTorch path everywhere.
* **Looped blocks** (`Config(loop_start, loop_end, loop_iters)`, `--loop_start/--loop_end/--loop_iters`): blocks
  `loop_start .. loop_end - 1` run `loop_iters` times in a row with the same weights, between a prelude and a coda.
  The packed path sums each looped layer's per-use gradients (in `accum_bits`) during backward and steps the layer
  once, after its last use, so no weight changes between a use and its backward. With the exact two-pass clip, a
  low-bit sum rounds the same way in the apply pass as in the measure pass (the PyTorch path replays its random
  stream; the kernels' Philox key depends only on the update and the tensor), so the clip factor is computed from
  the norm of exactly what is applied. A loop setting that would not run as written (an empty or reversed range,
  blocks outside the model, `loop_iters` below 1, or `loop_iters` above 1 with no looped blocks) is refused when the
  `Config` is built. Its gradients equal plain autograd on a float mirror to 7.7e-7, with and without `--recompute`. The forward pass, the eval path, the export and
  `scripts/generate.py` follow `Config.block_order()`; `generate.py --loop_iters K` runs the core K times at
  inference. `train.py` (the reference path) takes the same three flags.
* `RealTrainer.accum_bytes()`: the largest storage the sums take during a step.
* `RealTrainer.tokens_seen`: target positions trained on so far, kept in checkpoints. `train_real.py` logs it as
  `tokens`, so the count stays right when a resumed run changes `--accum` or `--batch` (a checkpoint from 0.1.1
  gets an estimate from the current settings, with a note).
* `chunked_ce` and `lean_forward` take `reduction="mean"` (default, unchanged) or `"sum"`.
* `tests/test_accum_loop.py` and a `train_real.py` smoke test with both options, stop / resume and export;
  `tests/test_accum_kernels.py` for the fused kernels (GPU tests).

### Changed

* `train_real.py --resume` compares the model arguments through `Config.from_dict`, so 0.1.1 checkpoints (without
  the loop fields) resume. A resumed run keeps the checkpoint's `--accum` and `--accum_bits` unless they are given,
  and prints a note when a given value differs from the checkpoint's.
* `lean_forward` runs the blocks in `Config.block_order()`; for a plain model that is `model.blocks` in order.
* **Gradients stay in the matmul dtype on the way into the packed optimizer.** A layer's `on_weight_grad` callback
  now receives the weight gradient in the dtype the matmul ran in (bf16 under autocast) instead of an fp32 copy.
  `PackedTernaryState.step` and `PackedFP16State.step` take `coef=` (the clip factor), `prescale=` and `norm=True`
  (return the gradient's norm), and their fused kernels read bf16 directly and take the norm (per-program sums of
  squares) and the factors in the same pass, so the trainer no longer widens, measures and scales each gradient in
  separate passes. The update is bit-identical to widening, measuring and scaling first (the plain paths and the
  kernels, `tests/scripts/test_packed_opt.py` section 9f); the one-pass norm sums in another order (within 1e-7
  in the tests); the exact two-pass clip still equals `clip_grad_norm_(foreach=False)` to the bit.
* **The output head on CUDA** (`chunked_ce`): the embedding's gradient is accumulated in fp32 by the matmul itself
  (`torch.mm`/`addmm` with `out_dtype`): no bf16 [vocab, d] product per chunk, no zero fill. For the packed
  trainer's fp16 embedding the head's three matmuls run in fp16 on the stored weight, with no bf16 copy of the
  embedding per step; the 1/n of the mean is applied in fp32 after the matmuls (an `on_embed_grad` callback with
  `takes_scale = True` receives it separately; `RealTrainer` folds it into the embedding's update). Against an fp64
  reference at 4,096 x 1280 x 50,304: loss error 3.2e-5 -> 4e-6, d/dh 4.0e-3 -> 1.7e-3, d/dembedding 3.4e-3 ->
  2.4e-5. The final norm emits the head's dtype (same bits), and the head's backward scales h's gradient without an
  fp32 copy. The input lookup gathers fp16 rows straight to fp32 in one kernel (107 -> 27 us per step at 490M).
* **Host work per step**: the fused ternary steps leave their drift sums in one device array that reaches the host
  in one copy and one event per step (`DriftBank`), the kernels' launch constants are cached, the gains' gradients
  are scaled in one multi-tensor call, and the loss and the norm come back in one read.
* Measured at 490M (`real_lagged`, 4,096 tokens, RTX 5060 Ti; [before](benchmarks/results/2026-12-16-0.1.2/step_490M_packed_lowbit_before.json),
  [after](benchmarks/results/2026-12-16-0.1.2/step_490M_packed_lowbit_after.json)): median step 406-419 ms -> 391-395 ms
  (min 395 -> 385 ms), 9.9k -> 10.4k tokens/s; head forward 43-46 -> 36 ms, the 80 ternary updates 25.8 -> 18.3 ms,
  the embedding update 4.1 -> 2.6 ms; peak allocated 4.69 -> 4.53 GiB, reserved 6.39 -> 5.43 GiB.
* **Integer forward matmul** (`tbt/tern_kernels.py`, CUDA with Triton). A ternary layer's training forward
  multiplies its int8 activation codes by the ternary weight in an int8 tensor-core kernel that decodes the weight
  from the optimizer's int8 latent codes in registers: no bf16 copy of the weight and none of `q * s` is written. The
  integer sum is exact and the scales are applied once to it (the exported layer's arithmetic), so the output is
  closer to the exact product than the bf16 matmul it replaces (relative error 1.66e-3 against 2.36e-3 at 490M
  shapes). Used where it applies (CUDA, `act_bits` <= 8, no float latent); `lean.configure(int_mm=False)` or
  `TBT_LEAN_INT_MM=0` restores the bf16 matmul. At 490M (`real_lagged`, batch 8 x 512): forward without the head
  110 -> 79 ms, step 382 -> 355 ms (10.7k -> 11.5k tokens/s). A d512 x 8 model trained 600 steps on TinyStories to
  the same validation loss (2.6636 against 2.6656) at 67.5k instead of 54.4k tokens/s.
* **Rebuild from codes instead of keeping float activations** (`lean.configure(rebuild=...)`, `TBT_LEAN_REBUILD`,
  on by default with the integer forward). The FFN's gate and up outputs, the fp32 mid-block residual and
  attention's q, k, v are no longer kept between forward and backward: backward rebuilds them bit for bit from the
  4-bit codes the gate_up, o and qkv layers keep anyway (the same exact integer matmul), and reruns the attention
  forward from the rebuilt q, k, v. Gradients are bit-identical with rebuild on and off (`tests/test_tern_kernels.py`;
  the compiled backward detaches its inputs, so a kept and a rebuilt input run the same compiled graph).
  At 490M, batch 8 x 512: peak allocated 4.53 -> 2.37 GiB, reserved 5.40 -> 3.54 GiB, for 355 -> 397 ms per step;
  at batch 16: 7.67 -> 3.44 GiB allocated, 12.3k -> 10.6k tokens/s. `TBT_LEAN_REBUILD=0` trades the memory back for
  the speed.
* **The exact clip in one backward pass** (`RealTrainer(one_pass_clip=True)`, the default). A step the clip schedule
  wants exact no longer runs a second backward pass: each layer's weight gradient is held as the matmul gives it (bf16
  under autocast) until the global norm is known, then every state steps with the clip factor. The update is the
  two-pass update to the bit (`tests/test_accum_loop.py`); the held gradients cost 2 bytes per ternary weight during
  such a step. It replaces the exact steps of the default `auto` schedule and of the lagged clip;
  `clip_passes="two"` still runs two backward passes, and `train_real.py --two_pass_clip` restores them everywhere.
* **Evaluation and inference read codes, not copies** (CUDA). `RealTrainer` evaluates each layer from the
  optimizer's latent codes in the integer kernel (no int8 copy of every matrix, about 0.94 GiB at 1.09B; the same
  loss to the bit), and `weight_stats` reads a histogram of the codes (no fp32 copy and sort per matrix; the same
  statistics). `PackedBitLinear` reads its 2-bit codes in the kernel: exact, 0.15 -> 0.04 ms per 1280 x 1280 layer
  at one token and 1.24 -> 0.55 ms at 4,096 tokens (3840 x 1280).
* **The packed optimizer reads gradient sums in place** (G7): with accumulation or a looped core, the fused step
  decodes the 16-bit values or the 8- and 4-bit codes and block scales of a sum in registers, with the clip factor
  and 1/n as one coefficient, so no fp32 copy of a summed gradient is written and read again. A sum made on
  `device="cuda"` (the default of `train_real.py`) counts as the state's device (`packed_opt._same_device`); until
  late in this release's work it did not, and every summed state fell back to the chunked PyTorch step. The
  configuration of memory.json's 490M `--accum 4 --accum_bits 8` run (30 steps, TinyStories), in one session on
  2026-12-19: 3.7k tokens/s with the earlier code (`a170406`), 9.0k with the fix (6.9k in memory.json, recorded
  with code from before `6d3ad5c` was committed, which did not fall back); without accumulation 7.2k with either; on a 2.96B H-Net an update took 3.8 s
  and 0.23 s.
* **8-bit sums draw one Philox number per 4 weights** in the fused add and in the matmul epilogue (all four words of one call;
  `TBT_ACCUM_PHILOX4=0` draws one call per weight): the same distribution and unbiased rounding, another random
  stream; 0.070 → 0.049 s per 2.96B micro-batch. The 16- and 8-bit add reads a contiguous gradient without a 64-bit
  divide and modulo per element (`TBT_ACCUM_CONTIG=0` restores the index path; the same bits), and the int8
  backward's dX decodes and transposes the weight in one pass (`tern_kernels.decode_ternary_t`; the same bytes).
* **What a run reports about itself.** `train_real.py` writes the configuration that actually ran to `args.json`
  under `effective` and prints it at the start: the integer forward, the rebuild, the compiled layers, the fused
  optimizer kernel, the gradient-sum backend, the clip implementation, physical and executed layers, the memory a
  step holds beyond the persistent state (`RealTrainer.step_memory()`: gradient sums with block padding, the one-pass
  clip's held gradients, the head's fp32 embedding gradient, the plain path's fp32 transient), the GPU, the torch,
  CUDA and Triton versions, the commit, the seed and the `TBT_*` variables that were set. Compile fallbacks go into
  the log's last record. The clip counters are split: `clip_exact_steps`, of which `clip_two_pass_steps` (two
  backward passes) and `clip_one_pass_exact_steps`; `clip_inexact_steps` (one pass without the exact clip);
  `clip_clipped_steps_total`; and `micro_batches`. The per-interval log has `exact_frac` next to `two_pass_frac`. A
  checkpoint from before the split counted every exact step as a two-pass step; it is read that way.
* **Selective rebuild.** The rebuild from codes has three independent sites: `attention` (q, k, v and the attention
  forward replayed), `resid` (the fp32 mid-block residual) and `ffn` (gate and up). `--rebuild full|none|<sites>`
  (also `TBT_LEAN_REBUILD`; `on` / `off` still mean full / none) and `--rebuild_blocks 0-9` choose them; every policy
  gives the same bits. At 490M, batch 16: `ffn` alone keeps 96.5% of the no-rebuild throughput for 2.25 GiB less;
  all three cost 10% for 4.2 GiB less. `autotune.py` searches the policies with a per-site memory model, and
  `benchmarks/rebuild_policies.py` compares policies interleaved in one process. The default stays `full`.
* **The integer matmul decodes the weight first.** `tern_matmul` decodes each layer's latent codes into a temporary
  int8 ternary matrix with a separate kernel (one byte per weight, for the call only) instead of inside its matmul
  loop: the integer matmuls run about 1.9–2.1x faster, the same bits. +11% tokens/s on the 490M default recipe,
  +6% with the rebuild off (it then serves the forward only). `TBT_TERN_DECODE=inline` restores the old kernel path.
* **Performance tooling.** `benchmarks/profile_step.py` splits a training step's GPU time by component with CUDA
  events (compilation, cold start, steady steps, evaluation and checkpointing apart; host reads, allocator calls,
  and the step's matmuls timed alone at its shapes). `autotune.py` searches batch, accumulation, the integer
  forward, the rebuild, block recomputation, compiled layers, the head's chunk and the exact clip's implementation
  within a memory and time budget, in child processes, and writes a profile with hardware and software
  fingerprints; `train_real.py --profile` applies one (explicit flags win, mismatches are reported) and
  `--autotune` tunes first. `train_real.py --int_mm on|off` and `--rebuild on|off` set the two switches that were
  environment variables only. See [docs/performance.md](docs/performance.md).
* **The GPU known failure is explained.** The compiled and default layers' whole-model bf16 gradients on the
  256-wide test model differ (1 − cosine 0.18–0.25), but each is as far from the fp32 gradient as the other
  (0.40–0.44): bf16 alone moves this model's gradient that much. The check now bounds the compiled path by that,
  and the suite has no expected failure. The full GPU script still fails one other check (see Not covered).
* `--two_pass_clip` / `--no-two_pass_clip` is part of the recipe a checkpoint keeps: on `--resume` the checkpoint's
  setting holds unless one of the two flags is given, and then a note says so.
* New and off by default: `lean.configure(ffn_unsplit=True)` hands the down layer the unsplit gate_up output, which
  removes autograd's concatenation of its two gradient halves. It measured slower on the compiled path (see
  `tbt/lean.py`), so it waits for a hand-written norm-backward kernel.
* With `--accum`, `train_real.py` and `train.py` score a run on the validation sequences of one batch of the
  update's size (`--batch` × `--accum`), evaluated `--batch` at a time. They drew `--eval_iters` batches of `--batch`
  sequences, a smaller and different set: on TinyStories, 4 micro-batches of 16 were scored 0.016–0.021 nats worse
  than the same model on the set of a batch of 64, which read as accumulation training worse. Runs without
  accumulation are scored as before.
* `train_real.py` refuses a run directory that already holds a run: `--resume runs/<run>/last.pt` continues it,
  `--overwrite` removes its log and checkpoints when the new run starts.

### Not covered

* Quality has been measured on the GPU only on the 6.8M model of 0.1.1's quality runs: 2,000 steps, three seeds
  ([results](docs/results.md#012s-options-on-the-68m-model-2026-12-21)). Accumulation with 32-, 16- or 8-bit
  gradient sums trained as one batch of the same 64 sequences (within 0.005 nats) and 4-bit sums ended 0.018 behind.
  A looped core (blocks 2–5 twice) was level with the plain 8-block model and 0.010 behind 12 plain blocks; grouped-query attention and a
  64-token window were within noise at 256 tokens. Beyond that, gradient accumulation has had only 30-step memory and
  speed runs at 490M and 1.09B ([raw results](benchmarks/results/2026-12-16-0.1.2/memory.json)); looped blocks have
  not been run on the GPU above 6.8M, and there is no full-length run.
* Those runs were recorded with code from before `6d3ad5c` was committed, which did not take the fallback fixed in
  this release (see Changed): it did not slow them. All of their configurations were run again on 2026-12-21, against
  `a170406` in the same session: with 4 micro-batches of 2 sequences accumulation is 2.0–2.4x faster, with 8 of 8
  1.2x, and without it the two are level; peak memory is unchanged
  ([performance](docs/performance.md#gradient-accumulation-speed-2026-12-21)). One run each, up to 30 steps.
* The long-context options and the H-Net have had short speed and memory measurements only, on one GPU; the H-Net
  comparisons against a tokenized model and its pretraining runs are research outside the release.
* The 8- and 4-bit sums re-round the running sum at every add. Their noise grows with the number of adds (with
  accumulation, a looped layer gets one per use per micro-batch: 8 micro-batches and 4 iterations are 32 adds) and is
  largest where micro-batch gradients cancel. 4-bit sums are experimental. Unbiased sums do not make the Adam update
  unbiased or the convergence the same: only a 60-step run was compared.
* Peak GPU memory with accumulation has been recorded only in those 30-step runs and is not yet analysed (their
  peaks are maxima over the whole run, cold start included: they predate `step_peak_mem`); with looped blocks it
  has not been recorded. `accum_bytes()` is the stored sums only.
* No data parallelism yet; the sums are the piece it would build on.
* `tests/scripts/test_lean.py --device cuda` fails one check, also on this release's first commits: on its 60-wide
  test model with Hadamard rotations, the compiled input preparation matches the default arithmetic on its first call
  and differs on a later one (0.25% of the 4-bit codes); the fast path falls back to the default arithmetic for it
  ([limitations](docs/limitations.md#engineering)). Every other GPU test passes.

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

### Removed

* The licence file of 0.1.0 (CC BY-NC 4.0). This release and later ones carry no licence file or licence metadata.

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
