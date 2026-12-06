# Training mechanics

TinyBitTern has two training paths that share the model, data loader and learning-rate schedule.

| | `train.py` (reference path) | `train_real.py` / `tbt.real.RealTrainer` (packed path) |
|---|---|---|
| Forward / backward | PyTorch autograd through `TernaryLM`, `torch.compile` by default | memory-lean custom autograd (`tbt/lean.py`) |
| Latent weights | fp32 tensors | 8-bit integer codes ([storage_formats.md](storage_formats.md)) |
| Optimizer | fp32 AdamW, or `LowBitAdamW`, an fp32 **simulation** of low-bit state | packed 4-bit-moment AdamW (`tbt/packed_opt.py`) |
| Weight gradients | held for the whole model until `optimizer.step()` | consumed inside each layer's backward |
| Saved activations | whatever autograd keeps (bf16/fp32) | 4-bit codes packed two per byte, plus two fp32 scalars per token |
| Gradient clipping | `clip_grad_norm_`, or a lagged rule | exact two-pass clip with an automatic one-pass mode |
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
* optional block recomputation (`TBT_LEAN_RECOMPUTE=1`) keeps only each block's input and re-runs the block when
  backward reaches it.

Measured bytes kept for backward per token at the 53M shape, before the ternary weight was rebuilt in backward (d512 × 8 layers, vocabulary 50,304, bf16):
autograd 599,956; lean with int8 codes 175,628; lean packed 163,340; lean packed with recomputed products 130,572.
In fp32 every gradient of the lean path matches autograd to within 1.6e-6 of the tensor's largest entry
(test tolerance 2e-5); under bf16 the agreement is at the level of autograd against itself.

## Layer-local updates

The packed path never stores a full set of weight gradients. When backward reaches a BitLinear, its fp32 weight
gradient is handed to a callback that immediately steps that matrix's packed optimizer state; the gradient is
then freed. Matrices are updated in reverse forward order, then the embedding (from the head gradient plus the
lookup's row gradients, applied in the lookup's backward, the last node of the pass), then the RMSNorm gains and
biases on ordinary fused AdamW. Consequences: gradient accumulation over micro-batches is not supported
(`--accum 1`), and global-norm clipping needs the scheme below.

## Gradient clipping

Global-norm clipping needs the total norm before any update, but updates happen during backward. The packed path
therefore offers:

* **Two-pass (exact):** backward once over a retained graph, measuring and discarding every gradient's norm;
  compute `coef = min(1, clip / (‖g‖ + 1e-6))`; backward again over the same graph and apply each update with the
  scaled gradient. On CPU this is bit-identical to `torch.nn.utils.clip_grad_norm_`. It costs a second backward
  pass but no extra memory.
* **Auto (default):** start with two passes; after `--clip_patience` (100) consecutive steps with norm at most
  `--clip_margin` (0.8) × clip, switch to one pass. The norm is still measured; a step that exceeds the threshold
  has already been applied unclipped, is counted as `missed`, and the schedule returns to two passes with doubled
  patience (up to 1,600).
* **One / none:** never clip (norm still logged).

The published benchmark rows use a lagged one-pass clip (scale taken from the previous steps' norms). Its trainer
comes from the development workspace and is not included, so `benchmarks/stepprof.py --modes real_lagged` does not
run from this repository.

## Fused optimizer kernel and compiled layers

Two opt-in accelerations exist for CUDA:

* **Fused Triton optimizer step** (`state.fast = True` on each packed state): one kernel launch per tensor reads
  the packed codes, the gradient and the packed moments and writes them back, including stochastic rounding (Philox
  random numbers keyed per tensor), re-quantisation of the moments and the partial sums for the grid-drift check. No
  weight-sized temporary and no blocking host read; the grid rebuild becomes one step late. It is arithmetically
  equal to the plain PyTorch step when fed the same random numbers; with its own Philox stream it behaves like a
  different seed. Measured on the update alone at the 53M shape: 72.1 ms → 3.8 ms per step.
* **Compiled lean layers** (`tbt.lean.configure(fast=True)` or `TBT_LEAN_FAST=1`): the layer arithmetic runs
  through `torch.compile`. Each compiled function is checked against the plain arithmetic the first time it sees a
  new input shape and falls back permanently, with a warning, if they disagree beyond rounding.

The fused kernel is enabled in code rather than from the `train_real.py` command line, as in
`examples/quickstart.py --fast` and `benchmarks/stepprof.py` (`real1_fast`). The compiled layers can be enabled for
`train_real.py` with `TBT_LEAN_FAST=1`. The published speed numbers use both.

## Determinism

CPU runs are repeatable, and stop/resume of `train_real.py` reproduces an uninterrupted run exactly on CPU (tested).
GPU runs are not bit-repeatable: same-seed runs agree at step 0 and drift apart through non-deterministic kernels
amplified by ternary thresholds and stochastic rounding. Over short runs at small size this gives a spread of about
0.1 nats; over full-length runs the measured spread is about 0.002 to 0.02 nats. Compare configurations with paired
seeds and full-length runs.

## Recipes

Both trainers read a directory with `train.bin`, `val.bin` (uint16 token ids) and `meta.json`
(`vocab_size`, `tokenizer`); see [datasets.md](datasets.md). Learning-rate schedule `two_stage` (default): linear
warm-up, then a cosine from 1.0 to 0.4 of the peak with weight decay for the first half, then a linear decay from
0.15 to 0.01 of the peak with weight decay 0 (the BitNet b1.58 two-stage recipe); `cosine` is the plain alternative.
Default peak learning rate 2e-3 for ternary models.

Packed path, 4-bit activations, defaults otherwise:

```bash
python train_real.py --data data_ts --run lm53m_a4 --act_bits 4 --lr 3e-3 --device cuda
```

Reference path with the simulated low-bit optimizer (8-bit latents, 4-bit moments):

```bash
python train.py --data data_ts --run ref_a4_s4 --act_bits 4 --lat_bits 8 --state_bits 4 --device cuda
```
