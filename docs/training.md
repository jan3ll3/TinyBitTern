# Training mechanics

TinyBitTern has two training paths that share the model, data loader and learning-rate schedule.

| | `train.py` (reference path) | `train_real.py` / `tbt.real.RealTrainer` (packed path) |
|---|---|---|
| Forward / backward | PyTorch autograd through `TernaryLM`, `torch.compile` by default | memory-lean custom autograd (`tbt/lean.py`) |
| Latent weights | fp32 tensors | 8-bit integer codes ([storage_formats.md](storage_formats.md)) |
| Optimizer | fp32 AdamW, or `LowBitAdamW`, an fp32 **simulation** of low-bit state | packed 4-bit-moment AdamW (`tbt/packed_opt.py`) |
| Weight gradients | held for the whole model until `optimizer.step()` | consumed inside each layer's backward |
| Saved activations | whatever autograd keeps (bf16/fp32) | each layer's input (bf16/fp32, by reference), plus 4-bit codes packed two per byte and two fp32 scalars per token |
| Gradient clipping | `clip_grad_norm_`, or a lagged rule | exact two-pass clip with an automatic one-pass mode, or a lagged one-pass clip |
| Use | quality reference and precision experiments | the memory-efficient trainer |

`train.py` uses the simulated low-bit optimizer only when a low-bit option is set (for example
`--lat_bits 8 --state_bits 4`); with its defaults every parameter is on fp32 AdamW. The simulation stores fp32
tensors but forces them onto the same grids the packed path stores, and it is the bit-exact test oracle for the
packed optimizer.

## Memory-lean backward (`tbt/lean.py`)

Each BitLinear is a custom autograd function. For backward it keeps:

* a reference (not a copy) to its input,
* the RMSNorm gain and the weight scale, and a handle on the matrix's 8-bit latent codes (packed trainer) or its
  int8 ternary codes (other callers),
* the activation codes it actually used in the forward pass: int8, or at 4 bits two codes per byte,
* two fp32 numbers per token: the quantiser scale `s` and the inverse RMS `r`.

Backward rebuilds the matmul input exactly from the codes (`q·s`) and recomputes the RMSNorm derivative from the
kept input and `r`. In the packed trainer the ternary weight is not kept between a layer's forward and backward
either: both passes build it from the latent codes and a per-matrix threshold inside the same (compiled) weight
construction (`TernaryCodes` in `tbt/lean.py`). This holds because a matrix is stepped only after its own backward
has used the weight. `trainer.rebuild_ternary = False` restores the older behaviour of keeping an int8 ternary
tensor per layer, and `TBT_CHECK_RECON=1` checks in every backward that the rebuilt weight equals the forward's. A
layer applied twice in one graph cannot use the rebuild (the trainer raises and names the switch); no trainer in
this repository does that. Nothing is approximated: the codes are what the forward pass used. Further savings:

* the gated ReLU² product and the attention head merge are recomputed in backward instead of kept (`fuse=True`);
* the output head and cross-entropy are computed in chunks of 1,024 tokens (`chunked_ce`), with the gradients
  produced during the forward call, so no tokens × vocabulary tensor outlives one chunk;
* on CUDA, the forward matmul multiplies the integer activation codes by the ternary weight, decoded from its codes
  just before (`tbt/tern_kernels.py`; `TBT_LEAN_INT_MM=0` / `--int_mm off` turns it off), and backward can then
  rebuild activations bit for bit from codes the layers keep anyway instead of keeping them. Three independent sites
  (`--rebuild`, or `TBT_LEAN_REBUILD`): `attention` (q, k, v, and the attention forward replayed for its backward),
  `resid` (the fp32 mid-block residual) and `ffn` (gate and up). `full` (the default) rebuilds all three, `none`
  keeps them all, and sites can be joined (`--rebuild ffn,resid`); `--rebuild_blocks 0-9` (`TBT_LEAN_REBUILD_BLOCKS`)
  limits the policy to some blocks. Every policy gives the same bits (tested); they trade speed for memory. At 490M,
  batch 16 x 512: all three cost 68 ms of a 627 ms step and save 4.2 GiB; `ffn` alone costs 23 ms and saves
  2.25 GiB (see [performance.md](performance.md#selective-rebuild));
* optional block recomputation (`train_real.py --recompute`, or `TBT_LEAN_RECOMPUTE=1`) keeps only each block's input
  and re-runs the block when backward reaches it. It is the same arithmetic (a CPU test requires equal losses with and
  without it) and cost 19–22% of the speed at 53M to 1.09B, for 2.3–2.7× less peak allocated memory
  ([results](results.md#8-bit-references-and-block-recomputation-2026-12-09));
* optional int8 copies of the float inputs still kept for backward (`TBT_KEEP_INT8=row` or `=64`, off by default,
  compiled fast path on CUDA): the fp32 block input and the bf16 attention output are kept as int8 codes with one
  fp32 scale per row or per 64 values and dequantised in backward. It changes the backward's arithmetic: weight
  gradients within 1% of the exact backward's in the tests, 0.40% on a 2.96B H-Net, where it lowered the peak from
  13.35 to 11.86 GiB for 0.03-0.05 s more per micro-batch.

Measured bytes kept for backward per token at the 53M shape, before the ternary weight was rebuilt in backward (d512 × 8 layers, vocabulary 50,304, bf16):
autograd 599,956; lean with int8 codes 175,628; lean packed 163,340; lean packed with recomputed products 130,572.
Of the 130,572 bytes, 12,288 (9.4%) are the 4-bit codes; the rest are float tensors kept by reference.
The autograd figure is for uncompiled autograd. The compiled `train.py` reference used in the benchmarks kept about
185,300 bytes per token for the blocks (290,100 with the output head; GPU, 2026-11-19), so against that reference
the default lean path (130,572) keeps about 1.4× less, not 3.7×.
In fp32 every gradient of the lean path matches autograd to within 1.6e-6 of the tensor's largest entry
(test tolerance 2e-5); under bf16 the agreement is at the level of autograd against itself.

## Layer-local updates

Without accumulation, the packed path never stores a full set of weight gradients. When backward reaches a
BitLinear, its fp32 weight gradient is handed to a callback that immediately steps that matrix's packed optimizer
state; the gradient is then freed. Matrices are updated in reverse forward order, then the embedding (from the head gradient plus the
lookup's row gradients, applied in the lookup's backward, the last node of the pass), then the RMSNorm gains and
biases on ordinary fused AdamW. Updating inside backward is the approach of LOMO and of PyTorch's
optimizer-in-backward pattern ([references](references.md) [18, 19]). Consequences: a gradient that has to wait
(accumulation over micro-batches, a layer used several times) needs the sums below, and global-norm clipping needs
the scheme in the next section.

## Gradient sums: accumulation and looped blocks (0.1.2)

Two cases need a layer's gradient to wait instead of stepping at once. `tbt/accum.py`'s `GradAccumulator` holds the
sum, one per tensor, in the precision `accum_bits` (`--accum_bits`) picks:

| `accum_bits` | storage | bytes per summed weight |
|---|---|---|
| 32 (default) | fp32, exact | 4 |
| 16 | bf16, stochastic rounding | 2 |
| 8 | sign + 7-bit squared level, bf16 scale per 128 weights, stochastic rounding | 1.02 |
| 4 | sign + 3-bit squared level, two per byte, bf16 scale per 128 weights, stochastic rounding | 0.52 |

The sums exist only during a step. Below 32 bits they are unbiased but noisy, and 4 bits is experimental; the
[changelog](../CHANGELOG.md) gives the measured error.

On CUDA (with Triton) fused kernels (`tbt/accum_kernels.py`) take over where they cut the memory traffic:

* a ternary layer whose input width is a multiple of 128 (every d_model and FFN width in the recipes), with kept
  activation codes (`act_bits` 4 or 8; at 16 no codes are kept), under bf16 autocast never forms its weight
  gradient, at any `accum_bits`: the weight-gradient matmul reads the layer's kept activation codes and dy, and adds
  each 128-wide tile into the sum while it is still in registers. No [out, in] gradient is allocated, and the memory
  traffic per summed weight is the stored sum read and written (1 + 1 bytes at 8 bits, 4 + 4 at 32);
* other tensors of a 16-, 8- or 4-bit sum (the embedding, narrow layers, `act_bits` 16) are added by one kernel per
  tensor that reads the gradient and the code once and writes the code once, and the sum's norm and read-back take
  one pass each;
* a 32-bit sum needs no kernel for the rest: an add is one in-place `add_` (or `addcmul_`) on the fp32 buffer, its
  norm is `torch.linalg.vector_norm`, and reading it back returns the buffer itself.

Stochastic rounding in the kernels uses Philox keyed on the trainer seed, the update and the tensor, with the add
number as counter, so the two passes of the exact clip round identically by construction. Elsewhere (CPU, or
`TBT_ACCUM_KERNELS=0`) a 16-, 8- or 4-bit sum uses the PyTorch path: chunks of 2^20 weights, at most about 64 MiB of
workspace (`tbt.accum.workspace_bytes`), and random draws from a stream of their own that the two-pass clip
replays.

**Accumulation** (`--accum N`, with `--batch` sequences per micro-batch): every tensor's gradient, the embedding's
included, goes into its sum as the gradient of the micro-batch's summed loss; at the end the sums are divided by
the update's number of valid targets (targets not equal to -100), so a fully masked micro-batch adds nothing to the
value of the sums (at 8 and 4 bits its add still re-rounds them, which adds unbiased noise) and an update without any
valid target is refused. An update takes exactly `--accum` micro-batches. A resumed run keeps the checkpoint's
`--accum` and `--accum_bits` unless given. After the last micro-batch the global norm is taken from the sums, so the
clip is exact with one backward pass per micro-batch, and every state steps once. Peak extra memory: one sum per
ternary weight and embedding weight (`RealTrainer.accum_bytes()`); activation memory stays that of one micro-batch.
Use it when the tokens per update a card fits are too few: at 490M and above, a 16 GB card fits about 4,096 tokens
per step without it.

**Looped blocks** (`--loop_start S --loop_end E --loop_iters K`): blocks S to E-1 run K times in a row with the same
weights. Each looped layer's backward then fires once per use; the trainer adds the gradients of the first K-1 uses
into the layer's sum and steps on the last, which is the first use in forward order, so no weight changes before
every use's backward has rebuilt it (the codes check in `tbt/real.py` enforces this). Only the core's sums exist,
and only while backward is inside the core. With `--recompute` each use's block is rebuilt in backward as usual.
Inference may run the core a different number of times (`scripts/generate.py --loop_iters`).

## Gradient clipping

Global-norm clipping needs the total norm before any update, but updates happen during backward. The packed path
therefore offers:

* **Two-pass (exact, LOMO's scheme [18]):** backward once over a retained graph, measuring and discarding every gradient's norm;
  compute `coef = min(1, clip / (‖g‖ + 1e-6))`; backward again over the same graph and apply each update with the
  scaled gradient. On CPU this is bit-identical to `torch.nn.utils.clip_grad_norm_`. It costs a second backward
  pass but no extra memory.
* **Auto (default):** start with two passes; after `--clip_patience` (100) consecutive steps with norm at most
  `--clip_margin` (0.8) × clip, switch to one pass. The norm is still measured; a step that exceeds the threshold
  has already been applied unclipped, is counted as `missed`, and the schedule returns to two passes with doubled
  patience (up to 1,600).
* **One / none:** never clip (norm still logged).

Cost of the exact clip, measured in the 2026-12-09 audit at 53M with the fused kernel: two passes 59.1k tokens/s,
one pass 80.5k, reference 84.0k. In a 300-step run from initialisation the automatic mode stayed in two passes
throughout (the clip bound on 144 of the first 276 logged steps); when it switches in a full run has not been
measured.

* **Lagged** (`--clip_passes lagged`, `tbt.real.LaggedClipTrainer`): the first `--clip_exact_steps` (20) steps use
  the exact two-pass clip; after that every step runs one backward pass, scaled by
  `min(1, clip / max(norm_{t-1}, ..., norm_{t-lag}))` over the previous `--clip_lag` (3) steps' norms. The true norm
  is still measured. A step whose norm jumps above the recent maximum is scaled by the older, smaller norm's factor.
  Only the larger jumps are counted as spikes (`lag_spikes`): a norm above 1.5 times the recent maximum and above the
  clip threshold. The recent norms are not checkpointed, so the first step after a resume is an exact two-pass
  step. Its effect on quality over a full language-model run has not been measured.

The published benchmark rows use the lagged clip (`benchmarks/stepprof.py --modes real_lagged`).

## Fused optimizer kernel and compiled layers

Two opt-in accelerations exist for CUDA:

* **Fused Triton optimizer step** (`state.fast = True` on each packed state): one kernel launch per tensor reads
  the packed codes, the gradient and the packed moments and writes them back, including stochastic rounding (Philox
  random numbers keyed per tensor), re-quantisation of the moments and the partial sums for the grid-drift check. No
  weight-sized temporary and no blocking host read; the grid rebuild becomes one step late. A step that does
  rebuild the grid (rare: the mean |latent| has drifted by more than `regrid_tol`, 5%) runs as plain PyTorch in
  pieces of `PackedTernaryState.rebuild_chunk` weights (default 2^20, about 15 MB of transients), even with
  `tern_chunk=None`, so it never allocates fp32 temporaries the size of the whole matrix either. It is
  arithmetically equal to the plain PyTorch step when fed the same random numbers; with its own Philox stream it
  behaves like a different seed. Measured on the update alone at the 53M shape: 72.1 ms → 3.8 ms per step.
* **Compiled lean layers** (`tbt.lean.configure(fast=True)` or `TBT_LEAN_FAST=1`): the layer arithmetic runs
  through `torch.compile`. Each compiled function is checked against the plain arithmetic the first time it sees a
  new input shape and falls back permanently, with a warning, if they disagree beyond rounding.

`train_real.py --fast` turns on both (as do `examples/quickstart.py --fast` and `benchmarks/stepprof.py`'s
`real1_fast`); in code, `trainer.set_fast(True)` and `tbt.lean.configure(fast=True)`. The kernel setting is not
stored in checkpoints, so `train_real.py` applies it again after `--resume`. `TBT_LEAN_FAST=1` alone turns on only
the compiled layers. The published speed numbers use both.

## Determinism

CPU runs are repeatable, and stop/resume of `train_real.py` reproduces an uninterrupted run exactly on CPU (tested)
with the default, `two` or `one` clip; not with `--clip_passes lagged` (its recent norms are not checkpointed), and
not tested with `--fast`.
GPU runs are not bit-repeatable: same-seed runs agree at step 0 and drift apart through non-deterministic kernels
amplified by ternary thresholds and stochastic rounding. Over short runs at small size this gives a spread of about
0.1 nats; over full-length runs the measured spread is about 0.002 to 0.02 nats. Compare configurations with paired
seeds and full-length runs.

## Runs, checkpoints and logs

Both trainers write to `--out_dir/--run` (default `runs/<run>`): `last.pt`, `best.pt`, `log.jsonl` and
`args.json`, and `train_real.py` also `packed.pt` at the last step.

* A new run into a directory that already holds a run is refused before anything is built. `--overwrite` (both
  trainers) removes the earlier run's checkpoints and log first; `train_real.py --resume <dir>/last.pt` continues it.
* `--resume` reads the checkpoint onto the CPU with `weights_only=True` (no pickled code runs), builds no float
  model, and moves the packed tensors to the device one at a time. The recipe is the checkpoint's; a recipe flag
  typed on the command line replaces it, with a note. `--lat_bits`, `--scale_dtype` and `--lat_beta1` set the layout
  of the stored state and are refused if they differ. The log is trimmed to the checkpoint's step, so the resumed
  run does not write any record twice; resuming a finished run evaluates, saves and exports its last step again
  without duplicating that step in the log.
* `train_real.py --stop_after N` evaluates and writes a checkpoint at step N, then stops.
* Every save is written to a temporary file and moved into place once complete, so an interrupted save keeps the
  previous checkpoint. `best.pt` is a hard link to the `last.pt` it equals where the file system allows one (no
  second write). On Windows, a checkpoint held open by another process is retried for about 6 s; after that the new
  file is kept as `<name>.tmp` with a warning, and training continues.
* `train_real.py` log fields on the GPU: `step_peak_mem` is the peak of the training steps since the previous log
  line, `eval_peak_mem` the peak of that evaluation alone (it holds int8 codes of every ternary matrix), and
  `peak_mem` the running maximum, cold start included; `peak_reserved` is the allocator's reserved peak since the
  start. Each training record has `step_ms_p10` / `p50` / `p90`, the wall time per step over the window (each step
  ends with a host sync), and `exact_frac` / `two_pass_frac`, the share of the window's steps clipped exactly by
  their own norm and of those run as two backward passes. Evaluation records carry the run's clip counters:
  `clip_exact_steps`, of which `clip_two_pass_steps` (two backward passes) and `clip_one_pass_exact_steps` (one
  pass: held gradients, or accumulated sums); `clip_inexact_steps` (applied before the norm was known);
  `clip_clipped_steps_total`; `clip_missed` (inexact steps over the threshold); `micro_batches`. With `--accum` they
  also carry `clip_steps` and `clip_clipped_steps`, this process's updates and how many were clipped; lagged runs
  carry `lagged_steps` and `lag_spikes`. The last record of a `--fast` run lists `compile_fallbacks`.
* `args.json` holds the arguments as run (on `--resume`, the checkpoint's recipe except where a flag overrode it)
  and `effective`: what actually ran (integer forward, rebuild, compiled layers, fused optimizer kernel, gradient-sum
  backend, clip implementation, physical and executed layers, the memory a step holds beyond the persistent state,
  GPU, torch / CUDA / Triton versions, git commit, seed, and the `TBT_*` variables that were set).
* `scripts/export.py` (a `train.py` checkpoint to the 2-bit format) takes `--device` (default `cuda`; `cpu` works) and
  keeps at most one full-precision copy of the model on the device. `tbt.real.load_exported`, `RealTrainer.load`,
  `tbt.load_packed` and `scripts/generate.py` read with `weights_only=True`.

## Recipes

Both trainers read a directory with `train.bin`, `val.bin` (uint16 token ids) and `meta.json`
(`vocab_size`, `tokenizer`); see [datasets.md](datasets.md). Learning-rate schedule `two_stage` (default): linear
warm-up, then a cosine from 1.0 to 0.4 of the peak with weight decay for the first half, then a linear decay from
0.15 to 0.01 of the peak with weight decay 0 (the BitNet b1.58 two-stage recipe); `cosine` is the plain alternative.
Default peak learning rate 2e-3 for ternary models.

Packed path, 4-bit activations, defaults otherwise:

```bash
python train_real.py --data data_ts --run lm53m_a4 --act_bits 4 --lr 3e-3 --device cuda --fast
```

Without `--fast` this runs the plain path (no fused kernel, no compiled layers), which is several times slower
than the reference; see [limitations](limitations.md#engineering).

A larger model on a small card (0.1.2): 8 micro-batches of 8 sequences per update, 8-bit gradient sums, block
recomputation:

```bash
python train_real.py --data data_ts --run big --d_model 1280 --n_layers 20 --n_heads 20 --ffn_dim 3840 --act_bits 4 \
    --batch 8 --accum 8 --accum_bits 8 --recompute --fast --device cuda
```

A looped core (0.1.2): blocks 2 to 5 of 8 run three times per forward pass:

```bash
python train_real.py --data data_ts --run looped --n_layers 8 --loop_start 2 --loop_end 6 --loop_iters 3 --act_bits 4 --fast
```

Reference path with the simulated low-bit optimizer (8-bit latents, 4-bit moments):

```bash
python train.py --data data_ts --run ref_a4_s4 --act_bits 4 --lat_bits 8 --state_bits 4 --device cuda
```
