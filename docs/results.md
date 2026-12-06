# Results

Every number here comes from a completed run on the machine described below; the raw files behind the speed and
memory tables are in [`benchmarks/results/`](../benchmarks/results/). Results are labelled:

* **Measured:** a completed, repeated or explicitly single-seed measurement of the current code.
* **Feasibility:** shows that a configuration fits and runs; not a trained model.
* **Superseded:** measured on older code; kept for context only.

Common conditions unless stated: one NVIDIA GeForce RTX 5060 Ti (16 GB, about 14.4 GiB usable beside the desktop),
Windows 11, Python 3.14.2, PyTorch 2.11.0+cu128, triton-windows 3.9.0; bf16 autocast; gradient clip 1.0.
W1.58 = ternary weights, A4/A8 = 4-/8-bit per-token activations. Losses are validation cross-entropy in nats.

## 1. Training memory and throughput (measured, end of 2026-12-05)

Measured on the code in this release (`tbt/` as shipped), raw files in
[`benchmarks/results/2026-12-05-final/`](../benchmarks/results/2026-12-05-final/). One fresh process per row, 15
timed steps after warm-up on warm compile caches, no repeats; reference and packed rows were run in the same batch.

Packed path (`real_lagged` in `benchmarks/stepprof.py`): ternary weights, 4-bit activations, 8-bit latent codes,
4-bit Adam moments, fp16 embedding with 4-bit moments, 4-bit packed saved activations, updates inside backward, the
ternary weight rebuilt from the latent codes in backward, fused Triton optimizer kernel and compiled lean layers
(13 compiled functions, none fell back), and a **lagged gradient clip**: the clip scale is taken from earlier steps'
norms, so each step needs one backward pass. That clip comes from the development workspace and is not part of this
release (see the notes). Reference (`default`): compiled `train.py` with the same W1.58/A4 forward but **fp32 latent
weights, fp32 AdamW** and exact clipping (the conventional quantisation-aware-training setup for BitNet-style
models).

| Model (d_model × layers, heads, FFN) | Tokens per step | Path | Step | Tokens/s | Steady peak allocated / reserved | Cold-start peak allocated / reserved |
|---|---|---|---|---|---|---|
| 53M (512 × 8, 8, 1536) | 16,384 | reference | 186.0 ms | 88.1k | 8.12 / 10.87 GiB | 9.65 / 10.87 GiB |
| | | packed | 194.5 ms | 84.2k | 2.50 / 3.45 GiB | 3.21 / 3.45 GiB |
| 490M (1280 × 20, 20, 3840) | 4,096 | reference | 395.8 ms | 10.3k | 11.94 / 12.81 GiB | 12.32 / 12.81 GiB |
| | | packed | 390.9 ms | 10.5k | 4.71 / 6.39 GiB | 5.52 / 6.39 GiB |
| 1.09B (1664 × 28, 26, 4992) | 4,096 | reference | does not fit | | | |
| | | packed | 846.8 ms | 4.8k | 8.57 / 10.54 GiB | 9.37 / 10.54 GiB |

Notes on reading this table:

* **Single runs.** Each row is one process. At 53M the packed path is about 5% slower; at 490M the two paths are
  level (1% apart, which is inside the spread seen between single runs). Absolute speed on this machine has moved
  by up to about 12% between batches of runs, so only rows from the same batch are compared.
* **Clipping.** The release's own packed trainer without clipping (`real1_fast`, same file) measured 196.9 ms
  (83.2k tok/s) at 53M with the same peaks. Its default automatic clip mode runs two backward passes until the
  gradient norm has stayed below the threshold for 100 steps, then one; the exact two-pass clip cost about 96 ms
  per step at 53M on the morning's code.
* **Memory accounting.** Steady peaks are measured after warm-up and after garbage from the compiler's first-call
  verification has been collected; cold-start peaks include the first steps. Earlier readings included that
  garbage (0.4 to 1.9 GiB), which is one reason the morning's packed peaks below are higher.
* **1.09B:** the reference does not fit on the card at this size. The packed number is a throughput run on real
  tokens, not a trained model.
* These runs measure speed and memory only; they do not compare convergence.

### Feasibility above 1B (preliminary)

Short checks, 3 warm-up and 4 timed steps each; no sustained run and no checkpoint save or resume at these sizes.

| Model (d_model × layers, heads, FFN) | Tokens per step | Step | Tokens/s | Steady peak allocated / reserved |
|---|---|---|---|---|
| about 1.52B (2048 × 26, 32, 6144) | 4,096 | 1,730 ms | 2.4k | 10.35 / 12.22 GiB |
| about 2.01B (2048 × 35, 32, 6144) | 2,048 | 1,276 ms | 1.6k | 9.17 / 10.98 GiB |

Both initialise and step on the 16 GB card. The whole-GPU readings, including the desktop's 1.7 to 2.9 GiB, were
13.80 and 12.56 GiB.

### What changed during 2026-12-05

| Change | Numerical effect |
|---|---|
| Output-head gradient by a select instead of a scatter-add | bit-identical |
| Head split and rotary step compiled as one function with a hand-written backward | last-bit rounding on the GPU compiled path |
| Layer input preparation and inverse RMS computed inside the compiled layer function | last-bit rounding on the GPU compiled path |
| Ternary weight rebuilt from the latent codes in forward and backward; no int8 ternary tensor kept in between | bit-identical (CPU: every state tensor equal, with a grid rebuild at every step) |
| Garbage from compile-time verification collected at once | none |

Over the day the packed path went from 1.47× slower to about 5% slower at 53M and from 1.20× slower to level at
490M. At 1.09B the step went from 1,018 ms to 847 ms and steady peak allocated from 10.06 GiB to 8.57 GiB (different
batches and an older memory accounting, so this comparison is approximate).

Measured utilisation while stepping at 53M (`nvidia-smi`, 1 s samples): both paths keep a kernel running in more
than 92% of samples (reference 94.0%, packed 92.4%), so neither waits on the host. A model of the step as matmuls at
the card's bf16 throughput plus elementwise memory traffic at a measured 382 GB/s reproduces the measured phases at
53M within 2%: by that model about 58% of the packed step is matmuls, 8% attention, 32% memory traffic and about 1%
optimizer kernels. This split is an analysis, not a kernel-level trace.

### Validation of the released code

* CPU suites (`test_quant`, `test_lowbit`, `test_packed_opt`, `test_lean`, `test_real`) pass; on the GPU,
  `test_quant`, `test_lowbit`, `test_packed_opt` and `test_real` pass.
* `test_lean.py --device cuda` was not run. Its bit-exactness assertions for the compiled path were already failing
  before these changes: on the GPU in bf16, a last-bit change anywhere in a 4-bit network moves the whole-model
  gradient by about as much as the compiled path does, so those checks need to become statistical checks.
* Golden outputs: 9 of 9 identical to the bit. A small language-model fingerprint and a stop-and-resume run are
  within their tolerance bands.
* **Unresolved:** a 92M-parameter sequence model trained through the compiled layers (from an application not
  included in this release) has a short regression run whose first-step loss moved from 9.606574 to 9.607162,
  repeatably, because of the last-bit rounding changes above. All of its band checks pass, but the mean loss of
  its last 20 of 200 steps was about 0.02 higher than the old reference in 5 of 5 runs (allowed: 0.029). That
  cannot be told from noise at this length, but the sign was the same every time; a paired comparison over a
  longer run is needed to settle it.
* Not covered: a GPU run in which grid rebuilds occur with the weight rebuild on (covered exactly on the CPU), and
  peak memory while saving or loading checkpoints.

### Earlier the same day (superseded: older code)

Measured in the morning of 2026-12-05, before the four speed and memory changes listed above. Kept for context.

Packed path (`real1_fast` in `benchmarks/stepprof.py`): ternary weights, 4-bit activations, 8-bit latent codes,
4-bit Adam moments, fp16 embedding with 4-bit moments, 4-bit packed saved activations, updates inside backward,
fused Triton optimizer kernel and compiled lean layers (11 of 11 compiled functions in use, none fell back).
Reference: compiled `train.py` with the same W1.58/A4 forward but **fp32 latent weights and fp32 AdamW**
(the conventional quantisation-aware-training setup for BitNet-style models).

GPT-2 vocabulary (50,304 padded), context 512, TinyStories tokens, batch 8 × 512 = 4,096 tokens per step except
53M (32 × 512 = 16,384). Median of fresh processes (three; two at 1.09B), each 20 warm-up and 60 timed steps.

| Model (d_model × layers, FFN) | Reference tok/s | Packed tok/s | Packed slowdown | Peak allocated, reference → packed | Peak reserved, reference → packed |
|---|---|---|---|---|---|
| 53M (512 × 8, 1536), 16,384 tokens | 88.5k | 60.4k | 1.47× | 9.65 → 2.85 GiB (3.4× less) | 10.87 → 3.63 GiB |
| 270M (1024 × 16, 3072) | 15.7k | 13.0k | 1.21× | 7.84 → 3.65 GiB (2.1×) | 8.13 → 4.22 GiB |
| 336M (1664 × 7, 4992) | 15.7k | 13.7k | 1.15× | 7.59 → 3.46 GiB (2.2×) | 8.14 → 5.00 GiB |
| 490M (1280 × 20, 3840) | 10.4k | 8.6k | 1.20× | 12.32 → 5.56 GiB (2.2×) | 12.81 → 6.65 GiB |
| 1.09B (1664 × 28, 4992) | not run (does not fit) | 3.9k | — | — → 10.06 GiB | — → 11.35 GiB |

Notes on reading this table:

* **Run-to-run spread.** Absolute throughput moved by about 12% between two batches of runs on the same machine (53M:
  78.6k and 53.5k tok/s in the first, 88.5k and 60.4k in a later alternating run). The ratio was 1.47× both times.
  Within a run, step times vary by less than 1%. The table quotes the later run at 53M.
* **Reference memory depends on the harness.** The benchmark harness holds one extra bf16 logits tensor for the
  reference: its first process read 8.12 GiB and `train.py`'s own training loop peaks at 8.16 GiB at the 53M
  shape. Against that figure the packed path uses 2.9× less memory at 53M.
* **1.09B:** the reference was not run at this size; its predicted peak from a fitted memory model is above the
  usable 14.4 GiB. The packed number is an 80-step throughput run on real tokens, not a trained model. With the
  exact two-pass clip the packed path runs at 2.6k tok/s.
* The gap narrows with model size; the memory ratio narrows with fewer tokens per step because weights and
  optimizer state become a larger share of the peak.
* These runs measure speed and memory only (80 steps); they do not compare convergence.

Earlier, superseded: on 2026-11-19, before the fused optimizer kernel and the compiled lean layers, the packed path
was 3.3–4.6× slower than compiled `train.py` at 53M (2.72 vs 8.17 GiB peak).

### Persistent training state

| Model | Packed state | fp32 AdamW state | Ratio |
|---|---|---|---|
| 53M (d512 × 8, vocab 50,304) | 127.5 MiB | 606.8 MiB | 4.76× |

### Feasibility at 1.26B parameters

A 1,259,347,712-parameter model (d1792 × 28, FFN 5376, vocabulary 50,304) ran 5 training steps of the packed
path at 4,096 tokens per step in 10.53 GiB allocated / 11.39 GiB reserved (2026-11-19 code, two backward passes,
random tokens). **This is a memory-fit test, not a trained model.**

## 2. Quality cost of low precision (measured)

53M model (d512 × 8, FFN 1536), TinyStoriesV2-GPT4 with GPT-2 BPE, 5,000 steps × 16,384 tokens (82M tokens).

| Comparison | Result | Conditions |
|---|---|---|
| W1.58/A4 vs full-precision model, tuned recipes | 1.4980 vs 1.4286: **+0.071** | one seed (seed spread about 0.006); fp32 latents and AdamW for the ternary model |
| Low-bit training state (8-bit latents, 4-bit m and v) vs fp32 latents + fp32 AdamW, same W1.58/A4 model | **+0.0092 and +0.0082** (paired seeds), mean +0.009 | `train.py` with the *simulated* low-bit optimizer (m rounded to nearest, fp32 embedding state) |
| 6-bit instead of 8-bit latents | +0.026 | one seed |

The packed path's layout differs from the simulated arm in three details (stochastic rounding of m, fp16
embedding weight, 4-bit embedding moments). At 53M full length it has not been compared directly. On a 6.8M
proxy model (one seed each) the packed layout measured −0.001 and the fully low-bit variant including 4-bit
embedding moments +0.002 relative to fp32 state; on a tiny CPU model, six seeds per arm of the real packed path
and the simulation agreed within seed noise.

Smaller results on the 6.8M proxy (3 seeds, 8k vocabulary): A8 +0.075, A4 without rotation +0.103, A4 with
Hadamard rotation (o and down) +0.138 relative to full precision; on 53M, one seed per arm, no rotation (1.5230) was
not worse than rotating o and down (1.5366 / 1.5649, two seeds). Rotation is therefore off by default. On the proxy,
4-bit second moment alone cost +0.013, one fp32 second moment per row instead +0.035, 4-bit first moment with
round-to-nearest +0.196 (the reason m uses stochastic rounding), 4-bit latents +0.056.

Hyperparameters tuned on the proxy did not transfer to 53M (learning-rate and schedule gains of 0.11–0.13 nats on the
proxy were worth 0–0.025 at 53M), so recipes should be confirmed at the target size.

GPU runs are not bit-repeatable; same-seed runs diverge by up to 0.12 nats over 200 short steps but by about
0.002 over 2,000 proxy steps. Differences below about 0.03 nats at 53M need paired seeds.

## 3. Usefulness probes (measured, fp32 training state)

These probes test whether ternary weights with 4-bit activations can learn exact or compressive tasks. They were
run with `train.py` using **fp32 latent weights and fp32 AdamW**, so they show what the W1.58/A4 *model* can do,
not the low-bit training state. Model: 6.8M ternary weights (d256 × 8, FFN 768) with each task's own vocabulary.
Scripts are in [`examples/`](../examples/).

| Task | W1.58/A4 | Full precision | Conditions |
|---|---|---|---|
| Addition, all numbers least-significant digit first (exact match) | 99.55%, 99.15% (2 seeds) | 99.10% | 2,000 held-out questions, synthetic data, 2,000 steps × 16,384 tokens |
| Sorting 2–10 two-digit numbers | 98.05%, 98.80% | 99.85% | as above |
| Reversing 4–24 letters | 95.25%, 99.65% | 100.00% | as above |
| Closing brackets | 93.65%, 94.60% | 98.75% | as above |
| Addition written normally | 0.25% | 0.35% | not learned by either at this size |
| enwik8, last 5 MB (bits per byte) | 1.426 | — | xz 2.171, bz2 2.254, gzip 2.820 on the same bytes; 13,000 steps over the first 90 MB |
| MNIST as a 784-pixel sequence (test accuracy) | 97.92% | 98.36% | 16 grey levels, 6,000 steps, one seed |

Lengths beyond those trained were not learned (0–5% on addition, sorting and reversal in every setting,
including full precision). The enwik8 number is a model cross-entropy; a real arithmetic-coding round trip with
the 2-bit packed model reproduced 100,000 bytes exactly on one CPU thread at 1.469 bits per byte, decoding about
258 bytes per second.

## 4. Kernel measurements (measured, 2026-11-19)

`benchmarks/gemm_bench.py` on the RTX 5060 Ti with PyTorch 2.11.0+cu128: NVFP4 matmuls (`float4_e2m1fn_x2`, 1×16
block scales) run 4.0× (53M shapes) to 6.1× (1024-wide shapes) faster than bf16 for the kernel alone, and FP8 about
2×. Ternary × int4 products are exact in INT8 and FP8; NVFP4 is exact only if activation codes stay within ±4,
which the 4-bit activation grid does not guarantee. Including the conversions in stock PyTorch, every low-bit route
was slower end to end than bf16 at these sizes. TinyBitTern therefore does not use native low-bit arithmetic.

## 5. Not covered by these results

Listed so they are not mistaken for results: quality of the packed layout at 53M and above over full-length runs;
whether the last-bit rounding of the compiled layers shifts long-run loss (see section 1); whether the 4-bit second moment's round-to-nearest ("sticky v") slows training; the cost of a lagged clip at
language-model scale; separate scales for q, k, v and for gate, up; rotation with data held fixed; trained (not
feasibility) models above 100M parameters in the low-bit configuration.
