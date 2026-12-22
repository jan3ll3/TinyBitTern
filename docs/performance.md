# Performance: where a step's time goes, and tuning

Measured on one RTX 5060 Ti 16 GB (sm_120), Windows 11, PyTorch 2.11.0+cu128, Triton 3.9.0, with the desktop
holding about 1.1–1.5 GiB of the GPU. Every number is one run unless stated.

## Tools

* `benchmarks/profile_step.py`: one training step of the packed trainer, as `train_real.py --fast` runs it,
  separated into compilation (warm-up), the cold first step, steady steps (median, p10, p90 by CUDA events),
  evaluation and checkpointing; the steady step split into forward, backward and the rest; GPU time by component
  from nested CUDA-event regions around the project's own functions (each region's own time); host reads and
  allocator calls per step; and every matmul of the step timed alone at its shape (a floor). `torch.profiler`
  records no GPU kernels on this machine (CUPTI fails to initialise: `CUPTI_ERROR_INVALID_DEVICE`), and Nsight is
  not installed, so the split is by CUDA events.
* `autotune.py`: finds an efficient configuration for a model, GPU and memory budget (see below);
  `train_real.py --profile <file>` applies one, `train_real.py --autotune` tunes first.

## The 490M step (d1280 x 20, FFN 3840, vocabulary 49152, batch 8 x 512, A4, `--fast`, defaults)

Steady step 382 ms (p10 381, p90 407), 10.7k tokens/s; forward 108 ms, backward 251 ms, the rest 23 ms. Peak
allocated 2.38 GiB, reserved 3.24 GiB. Compilation and first calls 13 s (the persistent caches were warm), cold
first step 11 s; evaluation 0.85 s per batch; a checkpoint (1009 MiB) 1–3 s. Per step 2 host reads, no
`cudaMalloc` (2,353 allocations, all from the allocator's cache). These steps were exact-clip steps (the auto
schedule's first 100): their optimizer updates run after the backward, in "the rest".

| GPU time by component (own time) | ms | share |
|---|---:|---:|
| layer backward: dX and dW matmuls, norm and quantizer backward (compiled) | 165.0 | 42.9% |
| integer matmul, forward | 43.6 | 11.3% |
| integer matmul in backward (the rebuild of kept activations from codes) | 33.7 | 8.8% |
| output head and cross-entropy (logits, softmax, dh, embedding gradient) | 33.5 | 8.7% |
| the rest after backward: clip, optimizer updates of the exact step, gains | 25.0 | 6.5% |
| attention backward (q, k, v rebuilt; SDPA again and its backward) | 24.9 | 6.5% |
| layer forward prep: norm and activation quantization (compiled) | 18.0 | 4.7% |
| glue and gaps in backward / forward | 17.2 | 4.5% |
| rope and head split, forward and backward | 11.9 | 3.1% |
| attention forward (SDPA) | 5.5 | 1.4% |
| rebuild glue (besides its matmuls) | 5.3 | 1.4% |

The same matmuls timed alone at the step's shapes: dX 71.5 ms and dW 73.2 ms in bf16 (about 48.8 TFLOPS, against
49.7 TFLOPS measured for a large bf16 matmul on this GPU: at the hardware's peak), the forward integer matmuls
47.8 ms, the head 31.4 ms (fp16, at peak). So the step is matmul-bound: the backward's bf16 matmuls alone are 38%
of it, and the layer backward's remaining 20 ms is its norm and quantizer arithmetic.

Measured ceilings on this GPU: bf16 49.7 TFLOPS, fp16 49.3, int8 (`torch._int_mm`) 178.6 TOPS. The project's
integer kernel (`tbt/tern_kernels.py`) reaches 65–74 TOPS at the step's shapes, where `torch._int_mm` on an int8
ternary copy of the weight reaches 138–155 TOPS on the same shapes.

## What this says about the 15,000–20,000 tokens/s target

At batch 8 the matmuls alone (bf16 backward at peak, integer forward and rebuild, head) take about 254 ms of the
382: with every other cost removed the step would still be below 16k tokens/s. Larger batches do not change that
(the matmuls are at their peak rate already; see the batch results below). The target needs fewer or cheaper
matmul operations:

1. **The integer matmul at cuBLAS int8 speed** (forward and rebuild, 77 ms; done: see "Decoding the weight before
   the integer matmul" below, +11% on the default recipe, the same arithmetic).
2. **No rebuild where memory allows** (`--rebuild off`, 34 ms of integer matmuls and 5 ms of glue): measured below,
   +15% at batch 20 for 10.4 GiB reserved. A per-block or per-site policy (Priority 4) can keep most of that gain
   in less memory.
3. **Integer backward** (Priority 8, experimental: quantizes the gradient): dX and dW are 145 ms at the bf16 peak;
   at the int8 rate measured above they would take well under half that, before quantization overhead.
4. Smaller items: the attention backward's recomputation (25 ms), the norm and quantizer arithmetic in the layer
   backward (~20 ms), glue and gaps (~17 ms), rope (12 ms).

## Decoding the weight before the integer matmul (0.1.2, on by default)

The integer kernel decoded the int8 latent codes into ternary values inside its matmul loop: every weight tile once
for every tile of tokens, then rearranged for the tensor cores. That decode cost as much as the matmul (65–80 TOPS,
where the same kernel reading an int8 ternary matrix reaches 144–163). `tern_matmul` now decodes each layer's codes
first, with a separate kernel (0.013–0.016 ms per 490M layer: one byte read and one written per weight), into a
temporary int8 ternary matrix that lives for the call (at most 9.4 MiB at 490M), and the matmul reads that: the
same bits (tested: `tests/test_tern_kernels.py`, whole training steps against an independent fp64 reference
included). `TBT_TERN_DECODE=inline` restores the decode in the loop.

| 490M, back to back in one session | decode in the loop | decode first | gain |
|---|---:|---:|---:|
| batch 8, rebuild on (the default recipe) | 9,953 tok/s (411.5 ms) | 11,059 tok/s (370.4 ms) | +11.1% |
| batch 16, rebuild on | 10,344 (792.0 ms) | 11,603 (706.0 ms) | +12.2% |
| batch 16, rebuild off (the autotune winner) | 12,070 (678.7 ms) | 12,814 (639.3 ms) | +6.2% |

Memory is unchanged (the rebuild-off run: 8.55 against 8.64 GiB reserved). The integer matmuls of a batch-8 step
went from 80.7 to 43.2 ms. The GPU ran about 7% slower in this session than in the earlier profile (the same code
took 411 against 382 ms), which is why each comparison here is made back to back. Against the default recipe of the
same session, the autotune winner with this change is 28.7% faster (9,953 to 12,814 tokens/s). The tuning profile
was made before this change; its code hash no longer matches, so `train_real.py --profile` reports that.

## Selective rebuild

The rebuild from codes (on by default) has three independent sites, each with its own record of the codes it
rebuilds from (`tbt/lean.py`, `_block_forward`; `--rebuild`, `--rebuild_blocks`; see [training.md](training.md)):

| site | kept without the rebuild (per token, per block application) | rebuilt in backward |
|---|---|---|
| `attention` | q, k, v in bf16: 3 x d x 2 bytes (7,680 at 490M) | the qkv integer matmul, the split into heads and rotary step, and the attention forward again for its backward |
| `resid` | the fp32 mid-block residual x + o(y): d x 4 bytes (5,120) | the o integer matmul, added to the block input |
| `ffn` | gate and up in bf16: 2 x ffn_dim x 2 bytes (15,360) | the gate_up integer matmul |

Every policy gives bit-identical losses and gradients (`tests/test_tern_kernels.py`: each site alone, pairs, all,
limited to some blocks, on a plain and a looped model; `tests/test_path_combinations.py`: a checkpoint taken under one
policy and resumed under another continues bit for bit, and the export matches). The memory each site saves is exactly
the table's bytes (measured to within 4%), so `autotune.py` predicts any policy's memory from one measurement.

Measured with `benchmarks/rebuild_policies.py`: the policies run round-robin in one process, 4 rounds x 3 ordinary
(one-pass clip) steps each, and a policy's time is its median, so drifts of the GPU's clock reach every policy alike.
Memory is peak allocated. 490M, sequence 512, decode-first kernel:

| batch 16 | tokens/s | step | allocated | time added | memory saved | ms per GiB saved | % of `none` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 13,060 | 627.3 ms | 8.32 GiB | | | | 100.0% |
| `ffn` | 12,603 | 650.0 | 6.07 | +22.8 ms | 2.25 GiB | 10.1 | 96.5% |
| `resid` | 12,829 | 638.6 | 7.54 | +11.3 | 0.78 | 14.5 | 98.2% |
| `attention` | 12,431 | 659.0 | 7.14 | +31.8 | 1.18 | 26.8 | 95.2% |
| `ffn,resid` | 12,360 | 662.8 | 5.29 | +35.6 | 3.03 | 11.7 | 94.6% |
| `attention,ffn` | 12,027 | 681.1 | 4.89 | +53.9 | 3.44 | 15.7 | 92.1% |
| `attention,resid` | 12,207 | 671.1 | 6.36 | +43.9 | 1.97 | 22.3 | 93.5% |
| `full` (default) | 11,783 | 695.3 | 4.11 | +68.0 | 4.22 | 16.1 | 90.2% |

The sites' costs add up (22.8 + 11.3 + 31.8 = 65.9 against 68.0 ms for all three). Per byte saved, `ffn` is the
cheapest and `attention` the dearest: its rebuild replays the attention forward (SDPA, 11 ms at batch 16) besides the
qkv matmul (11 ms) and the rotary step (6.5 ms). The `ffn` rebuild is the gate_up integer matmul (20 ms, the widest)
and 4 ms of unpacking and glue: as cheap as that matmul can be at the decode-first kernel's rate.

| tokens/s (allocated GiB) | `none` | `ffn` | `ffn,resid` | `full` |
|---|---:|---:|---:|---:|
| batch 8 | 12,585 (4.89) | 12,108 (3.72) | 11,900 (3.33) | 11,377 (2.76) |
| batch 16 | 13,060 (8.32) | 12,603 (6.07) | 12,360 (5.29) | 11,783 (4.11) |
| batch 24 | 12,933 (10.72) | 12,426 (8.60) | 12,178 (7.43) | 11,606 (5.65) |
| batch 32 | over 14 GiB | 12,593 (10.29) | 12,307 (8.72) | 11,672 (6.35) |

(Each batch is one process; the rows were run back to back.) Throughput stops rising at batch 16 under every policy:
the matmuls run at their peak rate already at batch 8, and larger batches only add memory. The throughput–memory
frontier is therefore: `full` / `ffn,resid` / `ffn` / `none` at batch 8 (2.8 to 4.9 GiB, 11.4k to 12.6k), then `ffn`
and `none` at batch 16 (6.1 and 8.3 GiB, 12.6k and 13.1k). Against the fastest (`none`, batch 16), `ffn` at batch 16
keeps 96.5% of the throughput for 27% less memory at the same batch, and `none` at batch 8 keeps 96.4% for 41% less
(a smaller effective batch). The default stays `full`: the least memory, and the same bits as every other policy.

Decoding the weight is not worth caching: the forward and every rebuild decode their layer's codes again, but at 490M
a decode takes 0.013–0.016 ms (one byte read and one written per weight), about 2 ms of a 650 ms step at batch 16
(measured below); keeping the decoded weights between forward and backward would hold one byte per weight (406 MiB at
490M) for that. Backward does not use them: its bf16 weight for dX is built from the codes inside the compiled layer
backward, fused into the conversion to bf16 it needs anyway. A looped block's repeats decode again for the same
reason (0.015 ms per application).

## Autotune, 490M, 14 GiB budget, 15 minutes (decode-first kernel, selective rebuild)

`python autotune.py --model 490M --memory_budget_gb 14 --budget_minutes 15` (profile:
`profiles/rtx5060ti_490m_s512.json`). Reserved memory is the worst of exact-clip and ordinary steps; "repeat" is the
same configuration again in a fresh process (stage D).

| configuration | batch | tokens/s | repeat | p50 step | allocated | reserved |
|---|---:|---:|---:|---:|---:|---:|
| **rebuild none** (winner) | 16 | **13,130** | 13,666 | 599 ms | 8.11 GiB | 8.55 GiB |
| rebuild none | 8 | 12,612 | 13,069 | 313 ms | 5.02 GiB | 5.35 GiB |
| rebuild ffn,resid | 32 | 12,305 | | 1,332 ms | 8.92 GiB | 9.49 GiB |
| head chunk 4096 | 16 | 11,887 | | 689 ms | 6.60 GiB | 7.61 GiB |
| default (full rebuild) | 16 | 11,820 | | 693 ms | 3.91 GiB | 4.31 GiB |
| default | 32 / 24 / 48 | 11,734 / 11,683 / 11,620 | | | 6.55 / 5.23 / 9.19 GiB | 7.02 / 5.58 / 9.94 GiB |
| default (today's recipe) | 8 | 11,228 | | 365 ms | 2.86 GiB | 3.26 GiB |
| integer forward off | 16 | 11,194 | | 732 ms | 8.10 GiB | 8.63 GiB |
| block recomputation | 16 / 32 | 10,124 / 9,939 | | | 3.11 / 4.91 GiB | 3.30 / 5.23 GiB |
| two-pass exact clip | 16 | 6,944 | | 1,180 ms | 3.96 GiB | 4.31 GiB |

The winner trained 12 steps through `train_real.py` with an evaluation and a checkpoint, peaking at 8.65 GiB reserved.
Against the default recipe measured in the same run it is 17% faster (13,130 against 11,228 tokens/s; 22% on its
repeat) for 5.3 GiB more. The run and its repeat differed by 4%: the noise of single measurements on this desktop GPU,
which is why the policy comparison above is interleaved in one process. The head's chunk size and block
recomputation do not help speed; the two-pass exact clip costs 40% (the auto schedule's exact steps are one-pass by
default). This run planned rebuild policies only where keeping everything does not fit (batch 32: `ffn,resid`);
the tuner now also measures the next whole-site steps (`ffn`, `ffn,resid`) at the fastest batch, the frontier the
`balanced` objective chooses from (measured above: `ffn` at batch 16 keeps 96.5% for 2.25 GiB less).

## The step now, and the next bottlenecks

`benchmarks/profile_step.py`, 490M, the autotune winner (`--rebuild none`, batch 16) and the default recipe (`full`,
batch 8), decode-first kernel; exact-clip steps (their optimizer updates run after backward, in "the rest").

| GPU time by component (own time) | none, b16: ms | share | full, b8: ms | share |
|---|---:|---:|---:|---:|
| layer backward (compiled): dX and dW matmuls, norm and quantizer backward | 336.3 | 53.4% | 174.3 | 47.7% |
| backward glue and gaps (with `none`: the native attention backward) | 71.3 | 11.3% | 13.8 | 3.8% |
| output head and cross-entropy | 70.2 | 11.2% | 35.1 | 9.6% |
| integer matmul, forward | 46.7 | 7.4% | 21.9 | 6.0% |
| layer forward prep: norm and activation quantization (compiled) | 39.4 | 6.3% | 19.4 | 5.3% |
| the rest after backward: clip, optimizer updates, gains | 21.8 | 3.5% | 25.0 | 6.8% |
| rope and head split, forward and backward | 18.3 | 2.9% | 12.3 | 3.4% |
| attention forward (SDPA) | 11.0 | 1.7% | 5.5 | 1.5% |
| forward glue (residual adds, embedding) | 11.1 | 1.8% | 4.9 | 1.3% |
| rebuild: its integer matmuls and glue, and the attention backward with its replay | | | 49.5 | 13.6% |
| weight decode (all calls) | 1.5 | 0.2% | 2.9 | 0.8% |
| **step** (steady p50) | **630.9** | 12,985 tok/s | **363.7** | 11,263 tok/s |

Matmuls alone at batch 16 (the floor: each timed alone at the step's shapes): dX 142.0 and dW 149.6 ms (bf16, at the
GPU's peak), the forward integer matmuls 49.6, the head 67.5 (fp16, at peak): 408.7 of the 630.9 ms. The head and
cross-entropy run at 96% of their matmuls' floor and the forward integer matmuls at it. The other ~220 ms is
element-wise and attention work: the layer backward's norm and quantizer arithmetic (~45 ms beyond its matmuls), the
backward glue and the native attention backward (71), the forward prep (39), the rest after backward (22), rope (18),
SDPA (11) and forward glue (11).

The host is not the limit: the same 490M step at batch 1 x 64 tokens (GPU work nearly nil) takes 74 ms, so the CPU
issues a step's kernels in at most that, against 631 ms of GPU work at batch 16. It runs ahead of the GPU except after
the two host reads per step (the clip's norm, the step's loss), where the queue drains.

15,000 tokens/s at batch 16 is a 546 ms step: 85 ms less. Ranked by measured size:

1. **Integer backward** (experimental: quantizes the output gradient): dX and dW are 292 ms at the bf16 peak. At the
   integer kernel's measured rate (144–163 TOPS against 48.8 TFLOPS) they would be about 100 ms, plus a quantization
   pass over each gradient: roughly 150–170 ms saved, about 17–18k tokens/s. The only single change that reaches the
   target; it changes the arithmetic, so it needs `--grad_mm` off by default and a quality comparison.
2. **Fusion of the element-wise work** (the same arithmetic): ~220 ms outside matmuls, of which the norm and
   quantizer passes (forward prep 39, backward ~45), rope (18) and glue are memory-bound passes over activations.
   Folding the activation quantization into the integer matmul's input and the norm backward into fewer passes might
   recover 40–80 ms: 13.9k–14.8k.
3. **CUDA graphs**: at most the bubbles after the two host reads per step; the host runs ahead otherwise. A few ms.
4. **Output head**: already at 96% of its fp16 matmuls; only an integer head (another arithmetic change) would help.

## Element-wise fusion (0.1.2, on by default, same arithmetic)

The ~220 ms outside matmuls at batch 16 (`rebuild none`), split by `benchmarks/kernel_breakdown.py` (each compiled
function timed with CUDA events and set against its memory floor, the bytes it must move at the measured copy
bandwidth, and against the bf16 matmul floor of its matmuls): the compiled functions took 427 ms, of which 297 were
matmuls at their floor, 83 the memory floor of the element-wise work, and 47 above both. The rest is autograd's own
nodes: the attention backward 40 ms, head split and rope backward 25, the engine's gradient sums 12, residual adds 6.
Two kernels (`tbt/fused_kernels.py`) take the largest pieces:

| Change | isolated | step, batch 16, `none` | step, `full` | memory |
|---|---|---:|---:|---|
| **fused prep**: RMSNorm, gain, activation quantization and nibble packing in one pass per row (the row stays in registers); writes the int8 codes for the matmul, the kept codes, the scale and the inverse rms | 1.9–2.9x faster | 599.4 → 577.3 ms | 664.6 → 642.8 ms | unchanged |
| **fused FFN backward**: the down layer's norm backward, the squared-ReLU gate backward and both input gradients in one kernel, from the unsplit gate-up input (no concatenation for autograd) | 5.66 → 4.51 ms per layer | 615.8 → 601.5 ms | 686.1 → 673.2 ms | unchanged |

Both reproduce the compiled path's arithmetic: correctly rounded division and square root (libdevice), no
fused multiply-add contraction (`enable_fp_fusion=False`), the same rounding to bf16 where the compiled path rounds.
The fused prep's codes equal the compiled path's; its scale differs from the default (uncompiled) path's by the 1 ulp
the compiled path already differed by (division by a tensor against multiplication by a rounded reciprocal). The
fused FFN backward's weight gradients are bit-identical and its input gradients within 1.4e-6 of an fp64 reference
(the compiled path: 9.5e-6). Both are on by default; `TBT_LEAN_FUSED_PREP=0` and `TBT_LEAN_FUSED_FFN_BWD=0` turn them off.

After both: 566 ms at batch 16 (`none`), about 14,450 tokens/s, from 631 at the start of the work. What is left
outside matmuls is spread thin: the engine's gradient sums 11 ms, residual-add backward 6, rope above its floor 4,
each under 2% of the step. The cuDNN attention kernel (`TBT_LEAN_ATTN=cudnn`) is 20–25% faster than the default
in isolation but saved only 3 ms in the step; it is an option, not the default. CUDA graphs, the output head and
caching the decoded weight were left: the host runs ahead of the GPU, the head is at 96% of its matmul floor, and
the decode is ~2 ms per step.

## Integer backward (experimental, `--grad_mm`, off by default)

The backward's two matmuls per layer, dX = dY W and dW = dY^T (q s), are 292 ms of the step in bf16. `--grad_mm`
runs them on int8 codes of the output gradient (`tbt/int_backward.py`):

* **dX**: dY is quantized with one scale per token and block of 64 output columns. Each block's product with the
  ternary weight is an exact int32 sum; the block's scale multiplies it and the blocks add in fp32. One scale per
  token for the whole row (no blocks) zeroed 30–58% of the gradient's entries in the wide layers (gate-up, qkv) and
  gave 1.4–2.2e-2 relative error; blocks of 128 gave 2.5–6.2e-3.
* **dW**: the reduction runs over tokens, along which both the gradient's and the activations' scales vary, so no
  single output scale is correct. The activation scale is folded into the gradient, Z = dY s (fp32); Z is quantized
  with one scale per output row and block of 64 tokens; each block's integer product with the forward's activation
  codes (exact: q is already an integer, no second rounding) is scaled by its block's scale and added in fp32.
* Rounding is to nearest. Stochastic rounding was measured: always a larger error, and the nearest rounding's norm
  bias on real gradients was already below 1e-4.
* One Triton kernel quantizes dY for both (one pass, writing the row-blocked codes and the transposed column-blocked
  codes); one block-scaled int8 matmul kernel does both products, reading both operands along the reduction (the
  layout the int8 tensor cores take; read across it, the rate falls to about a third). The activation codes are
  unpacked and transposed for dW, the decoded ternary weight transposed for dX.
* Layers it covers: kept codes, no Hadamard, no float latent, token count and widths multiples of 64. Others stay bf16.

Isolated, on the gradients of the trained 490M model (block 10, batch 16, `benchmarks/grad_mm_proto.py`), relative
error against fp64 and time for dX and dW together:

| layer | dX: bf16 | dX: int8 | dW: bf16 | dW: int8 | bf16 ms | int8 ms (quantization) | speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| qkv | 1.7e-3 | 3.8e-3 | 2.9e-3 | 1.4e-2 | 3.26 | 1.78 (0.37) | 1.83x |
| o | 1.7e-3 | 4.3e-3 | 2.8e-3 | 7.7e-3 | 1.15 | 0.65 (0.11) | 1.76x |
| gate-up | 1.7e-3 | 4.4e-3 | 2.3e-3 | 9.3e-3 | 6.36 | 3.67 (1.04) | 1.74x |
| down | 2.1e-3 | 5.2e-3 | 2.2e-3 | 8.1e-3 | 3.28 | 1.72 (0.11) | 1.91x |

The int8 matmul runs at 110–130 TOPS against bf16's ~50 TFLOPS; the quantization pass and the transposes take
the rest. In the step (`benchmarks/rebuild_policies.py`, all modes interleaved in one process, batch 16):

| `--grad_mm` | `none`: ms | tok/s | `full`: ms | tok/s | memory |
|---|---:|---:|---:|---:|---|
| bf16 | 566.8 | 14,452 | 678.5 | 12,075 | |
| int8_dx | 559.7 | 14,636 | | | unchanged |
| int8_dw | 536.3 | 15,274 | | | unchanged |
| int8 | 477.9 | 17,140 | 556.9 | 14,709 | unchanged |

Separate processes, `none`, batch 16: bf16 568.0 ms (14,423 tok/s, 7.60 GiB allocated), int8 461.5 ms (17,750 tok/s,
7.59 GiB). The two alone save less than together (7 and 31 ms against 89); the mixed modes run the remaining bf16
matmul and the norm backward as separate compiled pieces, which may cost part of it, but this has not been broken
down.

Whole-model gradients (`benchmarks/grad_mm_check.py`, the trained 490M, batch 8; `RealTrainer.gradients`, so a
looped layer's gradient is its sum over uses), relative error of each layer's weight gradient against the bf16
backward's. A second bf16 run is the noise floor: the bf16 backward itself is not deterministic (the attention
backward adds with atomics).

| mode | all weights | per layer, median | per layer, max | norm bias, median | global norm |
|---|---:|---:|---:|---:|---:|
| bf16 (again) | 3.1e-3 | 3.4e-3 | 5.0e-3 | -1e-6 | -2.5e-6 |
| int8_dx | 5.8e-3 | 6.0e-3 | 8.6e-3 | -2e-6 | -1.5e-6 |
| int8_dw | 1.1e-2 | 9.5e-3 | 1.6e-2 (qkv) | +1e-5 | -6.2e-6 |
| int8 | 1.2e-2 | 1.0e-2 | 1.7e-2 (qkv) | +3e-5 | +2.0e-5 |
| int8, looped core (blocks 8–11 x 3) | 8.2e-3 | 8.9e-3 | 1.5e-2 | +8e-5 | +7e-5 |

The error does not grow with depth (the first blocks, at the end of the dX chain, are no worse than the last), nor
through the looped core's three applications. qkv's weight gradient is the most sensitive layer, as in isolation.

Training from scratch, 800 steps, the same seed and data, the default recipe otherwise (`--rebuild none`, batch 16;
the looped model: d512 x 8, blocks 2-5 applied 3 times). Validation loss (A8):

| model | backward | step 200 | step 400 | step 600 | step 800 | tok/s | peak allocated |
|---|---|---:|---:|---:|---:|---:|---:|
| 490M | bf16 | 3.316 | 2.727 | 2.443 | 2.348 | 13.8k | 9.43 GB |
| 490M | int8 | 3.289 | 2.709 | 2.422 | 2.327 | 17.7k | 8.89 GB |
| 53M looped | bf16 | 3.880 | 3.000 | 2.707 | 2.616 | 50k | 3.31 GB |
| 53M looped | int8 | 3.762 | 2.987 | 2.694 | 2.599 | 51–56k | 3.31 GB |

The int8 backward is level with bf16 or slightly ahead at every evaluation, in both models; one seed each, so this
reads as no loss of quality, not as a gain. Gradient norms and the clip's rate track bf16's throughout, with no
instability. It stays off by default: these runs are short, and longer training at larger scale has not been
compared. `autotune.py --experimental` searches it and labels a profile that uses it as changing the arithmetic.

## The work of 0.1.2 side by side

490M, batch 16, `benchmarks/rebuild_policies.py`, all four in one process, interleaved (3 rounds): the decode-first
kernel with full rebuild and no fusion (the earlier default recipe's path), selective rebuild (`none`), the fused
element-wise kernels added, and the int8 backward on top.

| configuration | step ms | tok/s | allocated | arithmetic |
|---|---:|---:|---:|---|
| rebuild full, no fusion | 695.9 | 11,771 | 3.72 GiB | reference |
| rebuild none, no fusion | 626.0 | 13,086 | 7.94 GiB | same |
| rebuild none, fused prep and FFN backward (default now) | 590.2 | 13,881 | 7.94 GiB | same |
| rebuild none, fused, `--grad_mm int8` | 466.6 | 17,557 | 7.94 GiB | int8 backward (experimental) |

In this session the fused step ran at 590 ms against 566 in the earlier one; the differences between rows, measured
interleaved, are the comparison.

## Kernels and options from the H-Net work (measured 2026-12-19)

Taken from the H-Net pretraining branch ([0.1.2-revision.md](0.1.2-revision.md)). RTX 5060 Ti, one run each,
`train_real.py` on synthetic tokens (vocabulary 8,192, so the head is smaller than in the tables above), 14 steps:

| change | measurement | arithmetic |
|---|---|---|
| fused optimizer step reads sums of a `device="cuda"` trainer (fix) | 490M, batch 2, `--accum 4 --accum_bits 8`, TinyStories, 30 steps, one session: 3.7k (`a170406`) → 9.0k tok/s; without accumulation (batch 2 / batch 8) 7.2k / 12.3k with either | the fused step's Philox draws, as without accumulation |
| split + RoPE kernels (`TBT_ROPE_KERNELS`) | 490M, batch 8 x 512: 13.9k → 14.0k tok/s (noise level); isolated, backward 1.31 → 0.72 ms at batch 16 x 1,024 and 3.2 → 0.65 ms at batch 8 x 2,048 | same bits |
| `decode_ternary_t`, contiguous sum add | one pass instead of two; no index math per element (not timed here) | same bits |
| one Philox call per 4 weights in the 8-bit add (on; `TBT_ACCUM_PHILOX4=0` off) | source branch: 0.070 → 0.049 s per 2.96B micro-batch | another random stream |
| `TBT_KEEP_INT8=row` (option, off) | source branch, 2.96B: peak 13.35 → 11.86 GiB, +0.03-0.05 s per micro-batch | 0.40% gradient error |
| FlexAttention backward tiling of the H-Net core (`TBT_FLEX_BWD`, on) | source branch: forward + backward 3.07 → 2.78 ms (T 2,048, 20 heads of 128, 4 kv heads); 2 x 4 KiB micro-batch 1.164 → 1.147 s | same arithmetic, another tiling |
| grouped-query attention, windows (options) | source branch, 490M: +14% tok/s at 512 positions, +53% at 4,096 with windows | other model |

The speedups target long sequences and accumulation: at 490M with 512 positions and no accumulation the step is
unchanged within noise.

## Autotune, 490M, 14 GiB, 15 minutes, `--experimental`

`python autotune.py --model 490M --memory_budget_gb 14 --experimental --out profiles/rtx5060ti_490m_s512_experimental.json`
(the arithmetic-preserving profile, `profiles/rtx5060ti_490m_s512.json`, is unchanged):

| configuration | batch | tok/s | repeat | reserved |
|---|---:|---:|---:|---:|
| `--grad_mm int8`, rebuild none | 16 | 17,328 | 17,837 | 8.98 GiB |
| rebuild none (the arithmetic-preserving winner) | 16 | 13,542 | 13,996 | 9.66 GiB |
| rebuild none | 8 | 13,140 | | 5.54 GiB |
| default (rebuild full) | 16 | 13,054 | | 5.21 GiB |
| rebuild ffn | 16 | 12,985 | | 7.21 GiB |
| `--grad_mm int8_dx`, rebuild none | 16 | 12,852 | | 8.98 GiB |

The int8 backward won and passed the validation run (12 steps, an evaluation, the export; 8.99 GiB peak, within
budget); the profile is labelled as changing the arithmetic. The balanced objective (least memory within 5% of the
best) picks the same configuration: nothing else is within 5% of it. The dX-only mode is slower than bf16 here, as
the mixed modes were in the step benchmark: only both together pay.

## Gradient accumulation speed (2026-12-21)

The configurations of `benchmarks/results/2026-12-16-0.1.2/memory.json` (`accum_loop_bench.py --group memory`:
TinyStories, context 512, `--fast --clip_passes lagged`), run again in one session on the RTX 5060 Ti: this release
against `a170406`, the first commit with all of the gradient sums' work, whose fused optimizer step did not take sums
made on `device="cuda"` and stepped every summed state through the chunked PyTorch fallback (fixed:
`packed_opt._same_device`). One fresh process and one run per cell; the median tokens per second over the logged
training steps after the first, and the largest training-step peak allocated after the first window. The 490M runs
with 8 micro-batches and the 1.09B runs took fewer steps to fit in 2 minutes (the 1.09B accumulation runs: 4 steps,
a median of two or three logged steps).

| configuration | steps | `a170406` | 0.1.2 | memory.json | peak allocated (both commits) |
|---|---:|---:|---:|---:|---:|
| 490M, batch 8 | 30 | 12.3k | 12.3k | 9.7k | 2.36 GiB |
| 490M, batch 2 | 30 | 7.2k | 7.2k | 7.0k | 1.58 GiB |
| 490M, 4 x 2, 32-bit sums | 30 | 4.4k | 9.5k | 8.0k | 3.41 GiB |
| 490M, 4 x 2, 16-bit sums | 30 | 4.3k | 9.3k | 7.8k | 2.51 GiB |
| 490M, 4 x 2, 8-bit sums | 30 | 3.7k | 9.0k | 6.9k | 2.06 GiB |
| 490M, 4 x 2, 4-bit sums | 30 | 4.2k | 8.7k | 7.7k | 1.83 GiB |
| 490M, 8 x 8, 8-bit sums | 8 | 9.4k | 11.4k | 9.5k | 2.84 GiB |
| 490M, 8 x 8, 8-bit sums, `--recompute` | 8 | 8.3k | 9.9k | 7.6k | 2.35 GiB |
| 1.09B, batch 8, `--recompute` | 12 | 4.8k | 4.5k | 3.8k | 3.50 GiB |
| 1.09B, 8 x 8, 8-bit sums, `--recompute` | 4 | over 2 minutes | 4.7k | 3.5k | 4.52 GiB (0.1.2) |
| 1.09B, 8 x 8, 4-bit sums, `--recompute` | 4 | 3.9k | 4.7k | 3.6k | 4.01 GiB |

* Without accumulation the two commits run level at 490M; at 1.09B with `--recompute` 0.1.2 ran 7% slower in its
  one run, not repeated.
* With 4 micro-batches of 2 sequences, 0.1.2 trains 2.0–2.4x faster. With 8 micro-batches of 8 the gain is 1.2x: the
  fallback costs about the same per update, spread over four times the tokens.
* memory.json was recorded with code from before `6d3ad5c` was committed and does not compare with either column:
  this session also ran the batch-8 configuration without accumulation 27% faster than it, and its peaks predate
  the rebuild from codes and `step_peak_mem`.

## autotune.py

```bash
python autotune.py --model 490M --memory_budget_gb 14 --objective throughput           # 15 minutes
python autotune.py --model 490M --quick                                                 # 5 minutes
python autotune.py --d_model 1280 --n_layers 20 --n_heads 20 --ffn_dim 3840 --effective_batch 32 --objective fixed_batch
python train_real.py --profile profiles/rtx5060ti_490m_s512.json --data data_ts ...     # explicit flags win
```

Objectives: `throughput`, `memory`, `balanced` (least memory within 5% of the best throughput), `fixed_batch`
(keeps `--effective_batch` sequences per update: physical batch x accumulation), `max_model` (layers that fit, from
two measured depths, verified when there is time). By default only settings that keep the training arithmetic are
searched: batch and accumulation, the integer forward, the rebuild, block recomputation, compiled layers and the
fused optimizer, the head's chunk size, the exact clip in one or two passes. Without `--effective_batch` the batch is
free, and the profile says that it changes the effective batch. `--experimental` adds the sums' precision and the
lagged clip, and labels the profile as changing the arithmetic.

Search: A, the default configuration (speed, memory, the activation cost per sequence, the evaluation's peak); B,
the batch, doubling while the memory model allows, stopping at a plateau, then one step between the best and the
next; C, structural alternatives at the batch B found, dropped early when much slower; D, the best few again in
fresh processes for the run-to-run spread. Within the spread of the best, the configuration with less memory wins.
The winner then trains 12 steps through `train_real.py` with an evaluation and a checkpoint, and its peak is
checked against the budget. Each candidate runs in a child process (an out-of-memory error ends the child, not the
tuner); one child measures one configuration at several batches, and the compile caches persist between children.
Every measured step is timed with CUDA events after a warm-up; a configuration's memory is the worst of its exact
clip steps (which hold the one-pass clip's gradients) and its ordinary steps. The profile records the GPU, the
torch / CUDA / Triton versions, a hash of the kernel and trainer code, the model and every measurement;
`train_real.py --profile` warns when any of them differ from the machine it runs on.
