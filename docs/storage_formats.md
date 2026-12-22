# Storage formats

What the packed training path (`tbt/packed_opt.py`, `tbt/real.py`) physically keeps between steps, and the file
formats it writes. All arithmetic on these values happens in fp32 transients inside the update.

## Bytes per parameter

| Parameter class | Layout | Bytes per parameter | fp32 AdamW for comparison |
|---|---|---|---|
| Ternary matrices | 8-bit latent code + 4-bit m + 4-bit v + 2 × bf16 scale per 128 | **2.031** | 12 |
| Embedding / tied head | fp16 weight + 4-bit m + 4-bit v + scales | **3.031** | 12 |
| RMSNorm gains, biases | fp32 weight + fp32 AdamW moments | 12 | 12 |

Gradients are not part of the persistent state: they are consumed inside backward ([training.md](training.md)).
Measured whole-model state at the 53M shape: 127.5 MiB packed against 606.8 MiB with fp32 AdamW (4.76× less).

## Latent ("shadow") weights: `PackedTernaryState`

| Tensor | Type | Content |
|---|---|---|
| `codes` | int8 `[out, in]` (int16 above 8 bits) | grid index `j ∈ [−n, n−1]`, `n = 2^(bits−1)`; latent value `(j + 0.5)·s` |
| `s` | fp32 scalar | grid step |
| `am` | fp32 scalar | current mean \|latent\|, the ternary scale |
| `g_ref` | fp32 scalar | mean \|latent\| right after the last grid rebuild |
| `m_q`, `v_q` | uint8 `[blocks, 64]` | 4-bit moments, two per byte (element 2i low nibble) |
| `m_scale`, `v_scale` | bf16 `[blocks]` | one scale per block of 128 weights |

**Mid-rise grid aligned with the ternary threshold.** The grid has no zero level: values sit at `(j + 0.5)·s`, all
2^bits codes are used, and the step is chosen as `s = (2/n)·g` with `g` the mean |latent|. This puts the ternary
threshold `0.5·g` exactly halfway between two grid levels at every bit width (32 steps from zero at 8 bits), and
the grid spans about ±1.99 g at 8 bits.

**Adaptive grid (regrid).** The grid follows the weights. After each update, if the mean |latent| has drifted
more than `regrid_tol` (5%) from `g_ref`, the grid is rebuilt by a short fixed-point iteration on the clipped
latent, `s ← (2/n)·mean(min(|p|, (n − 0.5)·s))` (four iterations), and the weights are re-rounded onto it;
otherwise they are only rounded onto the existing grid. The fixed point keeps the threshold centred after
clipping (without it the threshold lands about 14% off centre at 4 bits). In the fused kernel and the chunked
step the rebuild happens one step after the drift is seen, and the new step is solved from a histogram of the
codes.

**Update with stochastic rounding.** One step of a ternary matrix:

```
p = (codes + 0.5)·s ;  p *= (1 − lr·wd) ;  p += adam_update          # decoupled weight decay
if |mean|p| / g_ref − 1| > tol:  rebuild grid from p
else:  j = clamp(floor(p/s − 0.5 + U), −n, n−1)                         # U ~ uniform[0, 1)
```

Stochastic rounding makes the stored latent unbiased, so updates smaller than one grid step still move weights on
average. There is no error-feedback accumulator. Random numbers come from a `torch.Generator` owned by the trainer
(plain step) or from a per-tensor Philox stream (fused kernel); both are saved in checkpoints.

## 4-bit Adam moments

Blocks of 128 values, one bf16 scale each.

* **First moment m:** sign bit plus a 3-bit level `k ∈ 0..7`; value `sign · (k/7)² · scale` (square-root
  companded, finer near zero). Default stochastic rounding between neighbouring levels, unbiased in the linear
  domain. The block scale is the block maximum rounded *up* to the next representable bf16 value, so nothing clips.
* **Second moment v:** `k ∈ 0..15`, `sqrt(v) = (k + 1)/16 · scale`, zero excluded so that 1/sqrt(v) stays bounded
  (the zero-free linear map of [8] in the [references](references.md)). Round to nearest; the block scale is rounded to nearest.
* **Update:** standard AdamW with bias correction, betas (0.9, 0.95), eps 1e-8, in fp32 on dequantised values;
  `lat_beta1 = 0` stores no first moment (1.52 bytes per weight).

Dequantisation uses 256-entry lookup tables built on the target device.

## Embedding: `PackedFP16State`

fp16 weights with the same 4-bit m and v. After each fp32 update the weight is stochastically rounded to one of its
two neighbouring fp16 values. No weight decay.

## Saved activations

At 4-bit activations the backward pass keeps the activation codes packed two per byte (`code + 8`, low nibble
first) plus per-token fp32 scale and inverse RMS. It also keeps each layer's float input by reference; the codes
are about 9% of the bytes kept ([training.md](training.md)).

## Files

| Format | Written by | Content | Resumable |
|---|---|---|---|
| `train.py` checkpoint (`last.pt`, `best.pt`) | `train.py` | `cfg`, full fp32 `model` state dict, `step`, `val_loss`, `meta` | no (no optimizer, RNG or data-order state) |
| `tbt-real-v1` | `RealTrainer.save` / `train_real.py` | `format`, `cfg` (with `loop_start`, `loop_end`, `loop_iters` since 0.1.2), `hyper` (recipe, with `accum` and `accum_bits` since 0.1.2), `tern` (per matrix: codes, s, am, g_ref, regrids, pending_rebuild, lat_bits, m_q, m_scale, v_q, v_scale, step counter `t`, Philox seed), `emb`, `small` (gains), `opt` (AdamW for gains), `gen` (rounding generator state), `accum_gen` (the PyTorch path's generator for the gradient sums, 0.1.2), `gen_device`, `clip` (clip schedule), `cb_order`, `steps_done`, `tokens_seen` (target positions trained on, 0.1.2), `micro_batches_seen` (forward/backward passes over a batch, 0.1.2; an older checkpoint gets its updates times `accum`); `hyper` also keeps `one_pass_clip` (0.1.2); `train_real.py` adds `step`, `val_loss`, `best`, `meta`, `data_rng` | yes; generator state is not portable between CPU and CUDA (re-seeded deterministically on a device change). Loads with `weights_only=True`; a layout that differs from the trainer's (shapes, scale dtype, `lat_bits`) raises `ValueError` |
| `tbt-packed2-v1` | `RealTrainer.export`, `train_real.py --export`, `scripts/export.py` | `cfg`, `model`: per layer `packed` (uint8, 2-bit codes `value + 1`, four per byte, LSB first, padded with code 1) and `w_scale` (fp32); norm gains fp32; `embed.weight` fp16; `meta` | inference only |
| `.safetensors` | `tbt.save_packed_safetensors`, `scripts/to_safetensors.py` | the `tbt-packed2-v1` tensors; optional `tokenizer.new2old` (int32); header metadata `tbt`: one JSON object with `format`, `cfg` and `meta`, keys sorted, so converting the same export gives the same bytes. Read with `tbt.load_packed`, which runs no pickled code | inference only |

Measured on a 103M-parameter model: training checkpoint 2.142 bytes per parameter overall; inference export 0.437
(0.25 per ternary weight, 2 per embedding weight).

The format strings do not record the model class or a schema version; loaders fill missing configuration keys with
defaults.
