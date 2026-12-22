# Architecture and quantisation

TinyBitTern trains a BitNet b1.58-style decoder-only transformer. The architecture and its quantisers follow
published BitNet work (see [references](references.md)); what TinyBitTern adds is in how the model is
*trained*: the storage format of the training state, the backward pass and where the optimizer runs
([training.md](training.md), [storage_formats.md](storage_formats.md)).

Source: `tbt/model.py`, `tbt/quant.py`.

## Model

| Field (`tbt.Config`) | Default | Meaning |
|---|---|---|
| `vocab_size` | 50304 | trainers round the dataset's vocabulary up to a multiple of 64 |
| `seq_len` | 512 | context length; also the RoPE cache length |
| `rope_theta` | 10000.0 | RoPE base |
| `d_model`, `n_layers`, `n_heads`, `ffn_dim` | 512, 8, 8, 1536 | |
| `quant` | `"ternary"` | `"none"` gives a full-precision baseline with the same architecture |
| `act_bits` | 8 | 8, 4, or 16 (16 = activations not quantised) |
| `hadamard`, `hadamard_layers` | False, `"od"` | rotate activations before quantising; sites `od` = inputs of the attention output and FFN down projections, `d` = down only, `all` |
| `bias` | False | full-precision output bias on every BitLinear |
| `ffn_act` | `"relu2"` | gated ReLU² or `"silu"` |
| `tie_embeddings` | True | the output head reuses the embedding matrix |
| `loop_start`, `loop_end`, `loop_iters` | 0, 0, 1 | looped core (0.1.2): blocks `loop_start .. loop_end - 1` run `loop_iters` times in a row with the same weights; 0, 0, 1 is the plain model |
| `n_kv_heads` | 0 | key/value heads (0.1.2): 0 is multi-head attention; fewer is grouped-query attention, each kv head shared by `n_heads / n_kv_heads` query heads (FlexAttention on CUDA, never repeated per head) |
| `window`, `global_blocks` | 0, "" | causal sliding window in positions for every block not listed in `global_blocks` (e.g. `"0,6,12-13"`); 0 is full causal attention everywhere |
| `rope_scale` | 1.0 | RoPE position interpolation: positions are divided by it (context extension); `rope_theta` is the base |

Structure: `x = embed(idx)`; for each block in `cfg.block_order()` `x = x + attn(x)`, `x = x + ffn(x)`; final
RMSNorm; logits from the tied embedding. `block_order()` is `0 .. n_layers - 1` for a plain model; with a looped
core it is the prelude, the core `loop_iters` times, then the coda, so a looped block runs more than once per forward
pass. Every forward path (training, evaluation, export, `scripts/generate.py`) follows it; a setting that would not
run as written is refused when the `Config` is built. There is no block-level pre-norm: every BitLinear normalises
its own input (the BitNet "subln" arrangement), so a block contains four RMSNorms.

* **Attention:** one fused `qkv` BitLinear (d → 3d) with one weight scale, RoPE on q and k (interleaved pairs,
  θ = 10,000), PyTorch `scaled_dot_product_attention` with a causal mask, output BitLinear (d → d). The
  attention arithmetic itself (scores, softmax) is not quantised.
* **FFN:** one fused `gate_up` BitLinear (d → 2·ffn) with one weight scale, `relu(g)² · u` (or `silu(g) · u`),
  `down` BitLinear (ffn → d).
* **Full precision:** the embedding / head, RMSNorm gains and optional biases.

## BitLinear

```
x → RMSNorm(gain) → [block Hadamard] → activation quantiser → (q·s_x) @ (T·s_w)ᵀ → [+ bias]
```

### Ternary weights (per matrix, absmean)

```
s_w = max(mean(|W|), 1e-5)
T   = clamp(round(W / s_w), -1, 1)        # round half to even
```

One scalar scale per weight matrix. A weight becomes 0 when |W| < 0.5·s_w. `W` is the trainable latent ("shadow")
weight; how it is stored differs between the two training paths ([storage_formats.md](storage_formats.md)).

### Activations (per token, symmetric absmax)

```
qmax = 2^(bits-1) - 1                     # 7 for 4-bit, 127 for 8-bit
s_x  = max(amax(|x|, last dim), 1e-5) / qmax
q    = clamp(round(x / s_x), -qmax-1, qmax)
```

Computed in fp32. Because the scale is the per-token maximum, the code −qmax−1 is never produced: 4-bit activations
use 15 levels. `--a8_frac f` in both trainers starts training at 8 bits and switches to the final width after a
fraction `f` of the steps (the BitNet a4.8 / v2 recipe).

### Straight-through estimator

```
x̂ = x + (q·s_x − x).detach()
Ŵ = W + (T·s_w − W).detach()
y = linear(x̂, Ŵ)                         # in the autocast dtype (bf16)
```

Neither scale receives a gradient. In evaluation (no gradient) the layer multiplies the integer-valued codes first,
in fp32 with autocast turned off, and applies both scales afterwards in fp32. That is the arithmetic of the packed
inference layer, and the integer sums stay exact under bf16 autocast too (a bf16 matmul would round them to 8
significant bits before the scales). The packed trainer's evaluation does the same, multiplying int8 codes with
`torch._int_mm` (int32 sums) where it can and in fp32 otherwise, with the same numbers.

### Hadamard rotation (optional)

An orthonormal Sylvester–Hadamard matrix applied block-diagonally after the layer's RMSNorm and before the
activation quantiser. The block size is the largest power of two dividing the input width, capped at 1024
(512 for widths 512 and 1536, 256 for 768). Default sites follow BitNet v2 (`od`). Rotation is off by default;
the measured evidence on it is mixed ([results.md](results.md)).

## Precision: storage versus arithmetic

TinyBitTern stores training state in low-bit formats but **computes in floating point**. No integer or native
low-bit matmul is used in training; only the packed trainer's evaluation multiplies int8 codes. Where memory traffic
is not yet low-bit is listed in [limitations.md](limitations.md#low-bit-memory-traffic-what-is-not-low-bit-yet).

| Quantity | Stored as | Computed in |
|---|---|---|
| Forward weights | ternary {−1, 0, 1} codes, transient int8, scale fp32 | bf16 matmul on `T·s_w` |
| Activations entering a BitLinear | 4- or 8-bit codes (the codes are saved for backward packed two per byte at 4 bits; the layer's float input is also kept, by reference) | quantiser in fp32, matmul in bf16 |
| Latent weights (packed path) | 8-bit integer codes on a per-matrix grid | dequantised to fp32 inside the update |
| Adam moments (packed path) | 4-bit codes, one bf16 scale per 128 values | fp32 inside the update |
| Embedding (packed path) | fp16 weights, 4-bit moments | fp32 update, stochastically rounded back to fp16 |
| RMSNorm, softmax, loss | — | fp32 |
| Residual stream | kept by reference for backward; one input per block with `--recompute` | fp32 |
| Gradients | transient (never stored between steps in the packed path); with accumulation or a looped core, one sum per tensor during the step in 32, 16, 8 or 4 bits | bf16 matmuls, fp32 accumulation |
| Inference export | 2-bit packed ternary weights, fp16 embedding | fp32 (codes unpacked per call) |

So "4-bit activations" means the values entering each linear layer are restricted to 15 integer levels per token;
it does not mean 4-bit hardware arithmetic. TF32 is enabled for fp32 matmuls in the training scripts.

## Byte-level H-Net (0.1.2)

Source: `tbt/hnet.py` (`HNetConfig`, `ByteHNet`), `tbt/hnet_packed.py` (`HNetArch`, `HNetTrainer`, `Packed`). A
one-stage hierarchical model over raw bytes, no tokenizer: byte embedding → encoder (windowed attention blocks at
byte rate) → router (boundary probability p_t from the cosine of the encoder states at t and t - 1) → chunks (the
encoder states where p_t >= 0.5, projected to the core's width) → core (TinyBitTern ternary blocks over chunk
positions; in the packed trainer with grouped-query attention, windows and a looped section) → dechunk (a moving
average over chunks weighted by p, which gives the router its gradient) → decoder (windowed blocks at byte rate) →
next-byte logits tied to the byte embedding. No output at position t depends on bytes after t. The packed trainer
packs documents into fixed-length rows and isolates attention per document (`Packed(bytes, doc_ids)`); the moving
average restarts at every document. A candidate boundary at offset j of a document is kept while the document has
kept fewer than 1 + floor(cap * j / 128) chunks (`boundary_cap`, default 48: at most 48 chunks per 128 bytes, the
first byte of a document always one); the rule looks only at earlier positions of the same document, so it keeps
both causality and document isolation, and bounds a row of T bytes with D documents to D + floor(cap * (T - D) / 128)
chunks (`chunk_bound`). `HNetTrainer.save` / `HNetTrainer.load` round-trip a training checkpoint, `export` /
`load_export` the inference file (ternary matrices as 2-bit codes, the embedding in fp16, the router and
projections in fp32); `examples/hnet_toy.py` shows the whole path on the CPU. Encoder, core and decoder matrices are ternary with packed state; the router
(`wq`, `wk`), the width projections (`up`, `down`) and the residual projection (`res`) are fp32 on AdamW; the
router, chunk selection, moving average and ratio loss run in fp32.

## Inference

Incremental decoding with a preallocated key/value cache (bf16, fp16 or int8 entries, one per executed block,
a ring of `window` slots for a windowed block, chunked prefill) is `tbt/infer.py` (`KVCache`, `prefill`,
`decode_step`, 0.1.2).

`tbt.build_packed` / `tbt.real.load_exported` / `tbt.load_packed` build a `TernaryLM` whose linear layers are
`PackedBitLinear`: 2-bit packed codes plus one fp32 scale. The loaders read with `weights_only=True`, so no pickled
code in the file runs. The forward unpacks the codes to fp32 on every call and runs an fp32 matmul whose result
equals the training-time evaluation arithmetic. It is a correctness and storage format, not a fast kernel:
inference speed is not optimised yet, and the per-call unpack moves 16 times the packed bytes
([limitations.md](limitations.md#low-bit-memory-traffic-what-is-not-low-bit-yet) has the planned kernel).
