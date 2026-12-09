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
| `d_model`, `n_layers`, `n_heads`, `ffn_dim` | 512, 8, 8, 1536 | |
| `quant` | `"ternary"` | `"none"` gives a full-precision baseline with the same architecture |
| `act_bits` | 8 | 8, 4, or 16 (16 = activations not quantised) |
| `hadamard`, `hadamard_layers` | False, `"od"` | rotate activations before quantising; sites `od` = inputs of the attention output and FFN down projections, `d` = down only, `all` |
| `bias` | False | full-precision output bias on every BitLinear |
| `ffn_act` | `"relu2"` | gated ReLU² or `"silu"` |
| `tie_embeddings` | True | the output head reuses the embedding matrix |

Structure: `x = embed(idx)`; for each block `x = x + attn(x)`, `x = x + ffn(x)`; final RMSNorm; logits from the
tied embedding. There is no block-level pre-norm: every BitLinear normalises its own input (the BitNet "subln"
arrangement), so a block contains four RMSNorms.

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

Neither scale receives a gradient. In evaluation the layer multiplies the integer-valued codes first and applies
both scales afterwards in fp32, which is the arithmetic of the packed inference layer.

### Hadamard rotation (optional)

An orthonormal Sylvester–Hadamard matrix applied block-diagonally after the layer's RMSNorm and before the
activation quantiser. The block size is the largest power of two dividing the input width, capped at 1024
(512 for widths 512 and 1536, 256 for 768). Default sites follow BitNet v2 (`od`). Rotation is off by default;
the measured evidence on it is mixed ([results.md](results.md)).

## Precision: storage versus arithmetic

TinyBitTern stores training state in low-bit formats but **computes in floating point**. No integer or native
low-bit matmul is used in training.

| Quantity | Stored as | Computed in |
|---|---|---|
| Forward weights | ternary {−1, 0, 1} codes, transient int8, scale fp32 | bf16 matmul on `T·s_w` |
| Activations entering a BitLinear | 4- or 8-bit codes (the codes are saved for backward packed two per byte at 4 bits; the layer's float input is also kept, by reference) | quantiser in fp32, matmul in bf16 |
| Latent weights (packed path) | 8-bit integer codes on a per-matrix grid | dequantised to fp32 inside the update |
| Adam moments (packed path) | 4-bit codes, one bf16 scale per 128 values | fp32 inside the update |
| Embedding (packed path) | fp16 weights, 4-bit moments | fp32 update, stochastically rounded back to fp16 |
| RMSNorm, softmax, loss | — | fp32 |
| Residual stream | kept by reference for backward; one input per block with `--recompute` | fp32 |
| Gradients | transient (never stored between steps in the packed path) | bf16 matmuls, fp32 accumulation |
| Inference export | 2-bit packed ternary weights, fp16 embedding | fp32 (codes unpacked per call) |

So "4-bit activations" means the values entering each linear layer are restricted to 15 integer levels per token;
it does not mean 4-bit hardware arithmetic. TF32 is enabled for fp32 matmuls in the training scripts.

## Inference

`tbt.build_packed` / `tbt.real.load_exported` build a `TernaryLM` whose linear layers are `PackedBitLinear`:
2-bit packed codes plus one fp32 scale. The forward unpacks the codes to fp32 on every call and runs an fp32
matmul whose result equals the training-time evaluation arithmetic. It is a correctness and storage format, not a
fast kernel: inference speed is not optimised yet ([limitations.md](limitations.md)).
