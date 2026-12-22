# Results

Every number here comes from a completed run on the machine described below; the raw files behind the speed and
memory tables are in [`benchmarks/results/`](../benchmarks/results/). Results are labelled:

* **Measured:** a completed, repeated or explicitly single-seed measurement of the current code.
* **Feasibility:** shows that a configuration fits and runs; not a trained model.
* **Superseded:** measured on older code; kept for context only.

Common conditions unless stated: one NVIDIA GeForce RTX 5060 Ti (16 GB, about 14.4 GiB usable beside the desktop),
Windows 11, Python 3.14.2, PyTorch 2.11.0+cu128, triton-windows 3.9.0; bf16 autocast; gradient clip 1.0.
W1.58 = ternary weights, A4/A8 = 4-/8-bit per-token activations. Losses are validation cross-entropy in nats.

## 1. Training memory and throughput (measured)

### 0.1.2 against the references, 2026-12-21

The commands of the 0.1.1 tables below, run again with 0.1.2's code (`061e931`): `benchmarks/stepprof.py`, one fresh
process per row, 20 warm-up and 15 timed steps, the GPU quiet before each, GPT-2 vocabulary and TinyStories tokens
(`data_ts`), context 512; batch 32 at 53M (`--shape full`), 8 at 490M (`--dims 1280,20,20,3840`) and 1.09B (`--dims
1664,28,26,4992`). `--recompute` rows set `TBT_LEAN_RECOMPUTE=1`. The 490M references first exceeded a 110-s limit
while compiling into an empty cache and were run again. The 8-bit Adam reference was not run: it needs
`bitsandbytes`, which this environment does not have; its figures are 0.1.1's, from the 2026-12-09 section below.
Raw files: [`benchmarks/results/2026-12-21-0.1.2-speed-memory/`](../benchmarks/results/2026-12-21-0.1.2-speed-memory/).

| Model | Path | Tokens/s | Steady peak allocated / reserved | Cold start allocated | 0.1.1: tokens/s, allocated / reserved |
|---|---|---|---|---|---|
| 53M, 16,384 tokens | Reference: fp32 Adam (`default`) | 89.0k | 8.12 / 9.32 GiB | 8.12 GiB | 88.1k, 8.12 / 10.87 GiB |
| | Reference: fp32 Adam, chunked head (`default_chunked`) | 92.4k | 3.84 / 4.33 GiB | 4.09 GiB | 3.84 GiB allocated |
| | TinyBitTern (`real_lagged`) | 89.8k | 1.10 / 2.13 GiB | 1.93 GiB | 84.2k, 2.50 / 3.45 GiB |
| | TinyBitTern with block recompute | 83.0k | **0.86** / 1.93 GiB | 1.69 GiB | 65.7k, 0.92 / 2.20 GiB |
| | Reference: 8-bit Adam, chunked head, checkpointing, step inside backward (0.1.1, 2026-12-09) | | | | 68.9k, 1.14 / 2.03 GiB |
| 490M, 4,096 tokens | Reference: fp32 Adam | 10.4k | 11.94 / 12.81 GiB | 12.32 GiB | 10.3k, 11.94 / 12.81 GiB |
| | Reference: fp32 Adam, chunked head | 10.3k | 11.23 / 11.95 GiB | 11.23 GiB | 11.26 GiB allocated |
| | TinyBitTern | 12.6k | 2.37 / 3.37 GiB | 2.89 GiB | 10.5k, 4.71 / 6.39 GiB |
| | TinyBitTern with block recompute | 10.9k | **1.88** / 3.00 GiB | 2.41 GiB | 7.9k, 2.05 / 3.69 GiB |
| | Reference: 8-bit Adam, as above (0.1.1) | | | | 7.6k, 3.83 / 4.76 GiB |
| 1.09B, 4,096 tokens | TinyBitTern | 5.8k | 4.36 / 5.56 GiB | 5.05 GiB | 4.8k, 8.57 / 10.54 GiB |
| | TinyBitTern with block recompute | 5.1k | **3.51** / 5.02 GiB | 4.64 GiB | 3.7k, 3.74 / 5.68 GiB |
| | Reference: 8-bit Adam, as above (0.1.1) | | | | 3.5k, 7.73 / 8.37 GiB |

* **The packed path halved its steady peak** at every size without recomputation (2.50 → 1.10, 4.71 → 2.37,
  8.57 → 4.36 GiB allocated), mostly from the rebuild of attention and FFN intermediates from their 4-bit codes, and
  got faster (7% at 53M, 20–21% at 490M and 1.09B) from the integer forward and the fused kernels ([performance](performance.md)).
* **Against fp32 Adam it is level at 53M and 1.21× faster at 490M**, and 3% slower than the chunked-head reference at
  53M. It allocates 7.3× and 5.0× less than fp32 Adam, and 3.5× and 4.7× less than the chunked-head reference.
* **Against the 8-bit Adam reference** (0.1.1's figures; not the same session) it allocates less at every size
  without recomputation: 3% less at 53M, 1.62× and 1.77× less at 490M and 1.09B, though at 53M it reserves 5% more
  (2.13 against 2.03 GiB). With recomputation it allocates 1.33×, 2.04× and 2.20× less and reserves 1.05×, 1.59× and
  1.67× less.
* **Recomputation now costs 8–13% of the packed path's speed** (19–22% in 0.1.1) and saves 0.25–0.84 GiB.
* The fp32 references allocated what they allocated with 0.1.1's code (within 0.03 GiB); their reserved memory at 53M
  differs (9.32 against 10.87 GiB). One run per row; speeds of single runs vary by a few percent.

### 0.1.1, end of 2026-12-05

Measured on 0.1.1's code (`tbt/` as shipped then), raw files in
[`benchmarks/results/2026-12-05-final/`](../benchmarks/results/2026-12-05-final/). One fresh process per row, 15
timed steps after warm-up on warm compile caches, no repeats; reference and packed rows were run in the same batch.

Packed path (`real_lagged` in `benchmarks/stepprof.py`): ternary weights, 4-bit activations, 8-bit latent codes,
4-bit Adam moments, fp16 embedding with 4-bit moments, 4-bit packed activation codes kept for backward, updates inside backward, the
ternary weight rebuilt from the latent codes in backward, fused Triton optimizer kernel and compiled lean layers
(13 compiled functions, none fell back), and a **lagged gradient clip**: the clip scale is taken from earlier steps'
norms, so each step needs one backward pass: `train_real.py --fast --clip_passes lagged` (the switches were added
after the audit below; one 150-step run of it through `train_real.py` is reported in the audit section). Reference (`default`): compiled `train.py` with the same W1.58/A4 forward but **fp32 latent
weights, fp32 AdamW** and exact clipping (the conventional quantisation-aware-training setup for BitNet-style
models).

| Model (d_model × layers, heads, FFN) | Tokens per step | Path | Step | Tokens/s | Steady peak allocated / reserved | Cold-start peak allocated / reserved |
|---|---|---|---|---|---|---|
| 53M (512 × 8, 8, 1536) | 16,384 | reference | 186.0 ms | 88.1k | 8.12 / 10.87 GiB | 9.65 / 10.87 GiB |
| | | packed | 194.5 ms | 84.2k | 2.50 / 3.45 GiB | 3.21 / 3.45 GiB |
| 490M (1280 × 20, 20, 3840) | 4,096 | reference | 395.8 ms | 10.3k | 11.94 / 12.81 GiB | 12.32 / 12.81 GiB |
| | | packed | 390.9 ms | 10.5k | 4.71 / 6.39 GiB | 5.52 / 6.39 GiB |
| 1.09B (1664 × 28, 26, 4992) | 4,096 | reference | does not fit (not run) | | | |
| | | packed | 846.8 ms | 4.8k | 8.57 / 10.54 GiB | 9.37 / 10.54 GiB |

Notes on reading this table:

* **Single runs.** Each row is one process. At 53M the packed path was about 5% slower; at 490M the two paths were
  level (1% apart, which is inside the spread seen between single runs). Absolute speed on this machine has moved
  by up to about 12% between batches of runs, so only rows from the same batch are compared.
* **Clipping.** The release's own packed trainer without clipping (`real1_fast`, same file) measured 196.9 ms
  (83.2k tok/s) at 53M with the same peaks. Its default automatic clip mode runs two backward passes until the
  gradient norm has stayed at or below 0.8 of the threshold for 100 steps, then one; the exact two-pass clip cost
  about 73 ms per step at 53M in the 2026-12-09 audit (`real2_fast` against `real1_fast`).
* **Memory accounting.** Steady peaks are measured after warm-up and after garbage from the compiler's first-call
  verification has been collected; cold-start peaks include the first steps. Earlier readings included that
  garbage (0.4 to 1.9 GiB), which is one reason the morning's packed peaks below are higher.
* **1.09B:** the reference was not run at this size: its fp32 weights, two moments and gradients alone need
  16.3 GiB. The packed number is a throughput run on real
  tokens.
* **Fused kernel.** Both packed rows use the fused optimizer kernel. `train_real.py` turns it on with `--fast`,
  added after the audit below, which measured the 0.1.0 quick-start command without it.
* These runs measure speed and memory only; they do not compare convergence.

### Audit, 2026-12-09: a fairer reference and the documented command

Same machine, released code, warm-up 20 and 15 timed steps per fresh process, all rows of one model size in one
batch (two processes per mode at 53M, one at 490M; the 53M figures are medians, ranges in brackets). The reference rows
in this batch are about 5% below the table above, so compare within this table only. Three modes were added to
`benchmarks/stepprof.py` for this audit; raw results are in `benchmarks/results/2026-12-09-audit/`:

* `default_chunked`: the reference (compiled `train.py` model, fp32 latents, fp32 AdamW, exact clip) with the head
  and cross-entropy computed by `tbt.lean.chunked_ce` in chunks of 1,024 tokens instead of the full logits. Its
  loss after two steps (10.150, 10.151) differs from the plain reference's (10.155, 10.156) by 0.005 nats, more
  than either's run-to-run spread of 0.001; not investigated.
* `real1_lean`, `real2_lean`: the packed path as `train_real.py` ran with `TBT_LEAN_FAST=1` before `--fast`
  existed: compiled layers, no fused optimizer kernel; one or two backward passes.

| Model | Path | Tokens/s | Steady peak allocated / reserved |
|---|---|---|---|
| 53M, 16,384 tokens | reference | 84.0k (81.5–86.5) | 8.12 / 10.87 GiB |
| | reference with chunked head | 84.4k (84.4–84.5) | 3.84 / 4.36 GiB |
| | packed, fused kernel, one pass (`real1_fast`, published configuration less the lagged clip) | 80.5k (80.2–80.7) | 2.50 / 3.45 GiB |
| | packed, fused kernel, two passes (`real2_fast`) | 59.1k (58.6–59.7) | 2.50 / 3.45 GiB |
| | packed without the fused kernel, one pass (`real1_lean`) | 60.5k (57.6–63.3) | 2.50 / 3.45 GiB |
| | packed without the fused kernel, two passes (`real2_lean`) | 48.0k (46.0–50.0) | 2.50 / 3.45 GiB |
| 490M, 4,096 tokens | reference | 9.7k | 11.94 / 12.43 GiB |
| | reference with chunked head | 9.5k | 11.26 / 12.08 GiB |
| | packed, fused kernel, one pass (`real1_fast`) | 10.7k | 4.71 / 6.39 GiB |
| | packed without the fused kernel, one pass (`real1_lean`) | 4.9k | 4.70 / 6.39 GiB |

What this shows:

* **Where the 53M saving comes from.** Computing the head in chunks alone takes the reference from 8.12 to 3.84
  GiB at the same speed. That is 76% of the published 5.61 GiB reduction, and it is a technique any trainer can
  use. Against the chunked reference the packed path uses 1.53× less memory at 53M (3.84 → 2.50 GiB), not 3.2×.
  At 490M the head matters little (11.94 → 11.26 GiB) and the packed path still uses 2.39× less (11.26 → 4.71
  GiB): there the saving is the training state and the updates inside backward.
* **What the 0.1.0 quick-start command ran at.** `train_real.py` itself, with that README's arguments
  (`TBT_LEAN_FAST=1 ... --act_bits 4 --lr 3e-3`, 300 steps), ran at about 45k tokens/s at 53M: the default clip
  mode used two backward passes on all 300 steps (the clip bound on 144 of the first 276 logged steps), and the fused
  kernel was off. That is
  1.9× slower than the reference in this batch. With `--clip_passes one` the same command ran at about 62k
  tokens/s (1.4× slower). At 490M the setup without the fused kernel is 2.0× slower than the reference, even with
  one pass. The published "about the same speed" needs the fused kernel. After the audit `train_real.py` gained
  `--fast` (fused kernel and compiled layers) and `--clip_passes lagged`.
* **Spot check of the new options** (after the audit, same day, `train_real_53M_fast_lagged_spot.jsonl`):
  `train_real.py --act_bits 4 --lr 3e-3 --fast --clip_passes lagged`, 150 steps at 53M. 83.5k tokens/s in every
  25-step interval from step 50 (83.5k to 83.8k), against 84.2k for `real_lagged` in the table above (another
  batch; the reference was not re-run, so no ratio is claimed). The status line confirmed the fused kernel in use;
  14 compiled functions, none fell back; peak 3.21 GiB over the whole run (the cold-start peak); export exact
  (largest logit difference 0, top-1 agreement 100%). 20 exact two-pass steps, then 130 lagged steps, 9 of them
  spikes (norm above 1.5× the recent maximum and above the threshold): early in training, about one lagged step in
  14 was scaled by an older, smaller norm's factor. `--fast` with the default exact clip was not run.
* `train_real.py`'s own loop is within about 6% of the benchmark: 62.2k tokens/s against `real1_lean`'s 60.5k with
  one pass, 45.2k against `real2_lean`'s 48.0k with two (same settings, medians of the 25-step intervals from step 50).
  The peak it reports, 3.21 GiB, is the benchmarks' cold-start peak; the steady-state peak is 2.50 GiB.
* The exported model reproduced the training path's evaluation logits exactly on the GPU in both 300-step runs
  (largest difference 0, top-1 agreement 100%).

### Stronger references, 2026-12-09

After the audit, two more standard memory savings were added to the chunked-head reference and measured on the same
machine and code: `oib`, the optimizer step inside backward (PyTorch's per-parameter hook pattern; each gradient is
applied and freed as soon as it is complete, without gradient clipping), and `ckpt`, activation checkpointing of
every block. One fresh process per mode, 20 warm-up and 15 timed steps, each size in one batch together with
`default_chunked` and the packed path; the GPU was quiet before each batch. These reference modes compile each block
separately, while `default_chunked` compiles the whole body. All reference variants of one size agree on the loss
after two steps (10.15 at 53M, 9.45 at 490M). Raw files: `step_53M_strongref.json`, `step_490M_strongref.json` in
`benchmarks/results/2026-12-09-audit/`. The third option, 8-bit Adam moments (`8bit`), is measured in the next
section.

| Model | Path | Tokens/s | Steady peak allocated / reserved |
|---|---|---|---|
| 53M, 16,384 tokens | Reference: fp32 Adam, chunked head (`default_chunked`) | 85.1k | 3.84 / 4.33 GiB |
| | Reference: fp32 Adam, chunked head, optimizer step inside backward (`default_chunked_oib`) | 86.1k | 3.76 / 4.24 GiB |
| | Reference: fp32 Adam, chunked head, activation checkpointing (`default_chunked_ckpt`) | 71.8k | 1.44 / 2.02 GiB |
| | Reference: fp32 Adam, chunked head, activation checkpointing, optimizer step inside backward (`default_chunked_oib_ckpt`) | 69.8k | 1.44 / 2.02 GiB |
| | TinyBitTern (`real_lagged`) | 80.2k | 2.50 / 3.45 GiB |
| 490M, 4,096 tokens | Reference: fp32 Adam, chunked head | 10.0k | 11.26 / 12.08 GiB |
| | Reference: fp32 Adam, chunked head, optimizer step inside backward | 10.3k | 11.09 / 11.80 GiB |
| | Reference: fp32 Adam, chunked head, activation checkpointing | 7.9k | 7.64 / 8.21 GiB |
| | Reference: fp32 Adam, chunked head, activation checkpointing, optimizer step inside backward | 8.1k | 6.56 / 7.32 GiB |
| | TinyBitTern | 10.1k | 4.71 / 6.39 GiB |
| 1.09B, 4,096 tokens | Reference: fp32 Adam, chunked head, activation checkpointing, optimizer step inside backward | did not run within the card | |

At 1.09B the reference with both savings filled the card (15,990 of 16,311 MiB in use) and had not finished its
warm-up after 11 minutes, so it was stopped; its fp32 weights and two fp32 moments alone take about 13 GB. The packed
path at this size is in the table at the top of this section (8.57 GiB).

What this shows:

* **At 53M a conventional trainer with activation checkpointing needs less memory than the packed path:** 1.44
  against 2.50 GiB, at 13% lower speed (69.8k to 71.8k against 80.2k tokens/s). At this size the training state is
  small and the saved activations dominate; the packed path keeps every layer's float input and 4-bit codes instead of
  recomputing blocks. Its own optional block recomputation is measured in the next section.
* **At 490M the packed path used 1.39× less memory than the fp32 Adam reference with checkpointing** (4.71 against 6.56 GiB,
  checkpointing plus step inside backward) **and was 1.24× faster** (10.1k against 8.1k tokens/s).
* **At 1.09B that reference did not run on the 16 GB card;** the packed path did.
* **The step inside backward saves little on its own** (0.08 GiB at 53M, 0.17 GiB at 490M).
* **8-bit Adam moments change this comparison;** see the next section.

### 8-bit references and block recomputation, 2026-12-09

The same harness with the remaining option, `8bit` (bitsandbytes 0.50.2 `AdamW8bit`: two 8-bit moments with one fp32
scale per 256 values, about 2 bytes per parameter; the weights stay fp32). The reference with the optimizer step inside
backward (`default_chunked_8bit_oib_ckpt`) runs without gradient clipping (`"clip": "none"` in the raw files); the
packed path clips (lagged clip), and the packed path with block
recomputation (`train_real.py --recompute`, or `TBT_LEAN_RECOMPUTE=1`: each block keeps only its input and is run again
in backward). One fresh process per row, 20 warm-up and 15 timed steps; each size in one batch, with the GPU quiet
before it. Raw files in `benchmarks/results/2026-12-09-audit/`: `step_<size>_8bit.json` and `step_<size>_recompute.json`
(this batch), `step_<size>_recompute_vs_plain.json` (the separate batch below), and
`train_real_53M_fast_lagged_recompute_spot.jsonl`.

| Model | Path | Tokens/s | Steady peak allocated / reserved | Cold start allocated |
|---|---|---|---|---|
| 53M, 16,384 tokens | Reference: 8-bit Adam, chunked head (`default_chunked_8bit`) | 82.6k | 3.45 / 4.28 GiB | 4.06 GiB |
| | Reference: 8-bit Adam, chunked head, activation checkpointing, optimizer step inside backward (`default_chunked_8bit_oib_ckpt`) | 68.9k | 1.14 / 2.03 GiB | 1.62 GiB |
| | TinyBitTern with block recompute (`--recompute`) | 65.7k | **0.92** / 2.20 GiB | 1.52 GiB |
| 490M, 4,096 tokens | Reference: 8-bit Adam, chunked head | 9.3k | 8.41 / 9.16 GiB | 8.41 GiB |
| | Reference: 8-bit Adam, chunked head, activation checkpointing, optimizer step inside backward | 7.6k | 3.83 / 4.76 GiB | 3.83 GiB |
| | TinyBitTern with block recompute (`--recompute`) | 7.9k | **2.05** / 3.69 GiB | 2.87 GiB |
| 1.09B, 4,096 tokens | Reference: 8-bit Adam, chunked head, activation checkpointing, optimizer step inside backward | 3.5k | 7.73 / 8.37 GiB | 7.73 GiB |
| | TinyBitTern with block recompute (`--recompute`) | 3.7k | **3.74** / 5.68 GiB | 4.55 GiB |

The packed path without recomputation, measured in a separate batch the same afternoon: 83.2k tokens/s and 2.50 / 3.45
GiB at 53M, 10.0k and 4.71 / 6.39 GiB at 490M, 4.7k and 8.57 / 10.54 GiB at 1.09B; with recomputation in that batch
67.1k, 8.0k and 3.66k tokens/s, the same memory as above (`step_<size>_recompute_earlier_batch.json`).

What this shows:

* **The 8-bit Adam reference (chunked head, checkpointing, step inside backward) needs less memory than the packed path without recomputation at every
  size:** 1.14 against 2.50 GiB at 53M, 3.83 against 4.71 at 490M, 7.73 against 8.57 at 1.09B. 8-bit Adam's state is
  not smaller than the packed path's (about 6 bytes per parameter with fp32 weights, against about 2); the difference
  is activations, which that reference recomputes and the packed path keeps (each layer's float input plus its 4-bit codes).
* **With recomputation the packed path allocates the least memory measured at every size:** 1.24× less than the
  8-bit Adam reference at 53M, 1.87× at 490M, 2.07× at 1.09B. By reserved memory, which is closer to what the
  card must hold, it uses 8% more than that reference at 53M (2.20 against 2.03 GiB) and 1.29× and 1.47× less at 490M and 1.09B. These reserved
  figures include the cold start (compilation and warm-up). In a follow-up pair at 53M with the allocator cache
  emptied after warm-up, the steady reserved memory was 1.10 GiB for the packed path with recomputation against
  1.34 GiB for the 8-bit Adam reference, 1.21× less (`step_53M_*_emptycache.json`; random tokens, one run each,
  cache emptied by a hook outside the repository; not repeated at 490M and 1.09B).
* **Speed:** with recomputation the packed path is 5% slower than that reference at 53M and 3–6% faster at 490M and 1.09B.
  Recomputation costs the packed path 19–22% of its own speed.
* **The fp32 reference that did not fit at 1.09B runs with 8-bit moments** (7.73 GiB). "Conventional training does
  not fit at 1.09B" holds only for fp32 Adam.
* **Not compared: training quality.** These runs time 35 steps; none of the references was trained to a
  result. At 1.09B the 8-bit reference's loss rose from 10.9 to 11.57 in its first two steps (the other references
  fell to about 9.5), which suggests its default learning rate is too high at that size; this was not investigated.
* **After the timed steps,** the benchmark's own head-cost measurement (forward and backward with and without the
  head) pushed the 1.09B 8-bit reference to 15.9 GiB on the card, and its timings in that measurement are invalid. The
  timed steps above needed 8.37 GiB reserved.

`train_real.py --recompute` was also checked in training: 150 steps at 53M with `--fast --clip_passes lagged`, the
command of the spot check above, ran at 66.9k tokens/s (83.5k without) with a peak of 2,297 MiB set at the step-0 evaluation, before any training step
(2,305 MiB at the final evaluation; the evaluation's dead-unit diagnostic builds the full output logits), and a CPU test
requires the logged losses with and without `--recompute` to be equal. Its validation loss after 150 steps was 4.08
against 4.76 without; GPU runs with `--fast` are not repeatable (an interrupted earlier run of the same command had
drifted by 0.13 at step 75), so one pair of short runs does not show an effect on quality.

### Proof of learning on CUDA, 2026-12-09

Whether the packed path learns on CUDA, on the release code, one RTX 5060 Ti. Every run uses the packed low-bit
state (8-bit latents, 4-bit moments) and `--fast`. Commands, outputs and logs are in
`benchmarks/results/2026-12-09-audit/` (`proof_of_learning_outputs.txt`, `train_real_6.8M_*.jsonl`).

**String reversal** (`examples/quickstart.py`, 0.86M parameters, 1,500 steps of 32 × 64 tokens). Accuracy is exact
reversal of 200 random words of 4 to 12 letters that never occurred in training:

| Device | Seed | Validation loss | Held-out accuracy | 4–6 letters | 7–9 letters | 10–12 letters | Time |
|---|---|---|---|---|---|---|---|
| CUDA, `--fast` | 0 | 1.676 | 188/200 (94%) | 56/57 | 56/58 | 76/85 | 52 s |
| CUDA, `--fast` | 1 | 1.667 | 196/200 (98%) | 57/57 | 58/58 | 81/85 | 41 s |
| CUDA, `--fast` | 2 | 1.669 | 200/200 (100%) | 57/57 | 58/58 | 85/85 | 52 s |
| CPU (4 threads, alongside the GPU runs) | 0 | 1.668 | 190/200 (95%) | 47/57 | 58/58 | 85/85 | 298 s |

The validation loss cannot fall much below about 1.67, because the first half of every line is random letters; the
accuracy is the measure of learning. Errors differ between runs (the CPU run missed short words, CUDA seed 0 long
ones), so a single decoded word, such as "tiny" → "yiit" on CUDA with seed 0, can be wrong in an otherwise
trained model.

**Language model** (6.8M parameters: d256 × 8 layers, 4 heads, FFN 768; TinyStories with an 8k vocabulary;
2,000 steps of 64 × 256 tokens, peak learning rate 3e-3 with the default two-stage schedule; seed 1337; the
recipe of the 6.8M proxy in section 2). Validation loss in nats; chance is 9.06:

| Clip | Step 500 | Step 1,000 | Step 1,500 | Step 2,000 | Peak allocated | Tokens/s at the end |
|---|---|---|---|---|---|---|
| exact (default; two backward passes for the first 575 steps, then one) | 2.603 | 2.150 | 1.986 | **1.934** | 1,380 MB | 296k |
| lagged (`--clip_passes lagged`) | 2.766 | 2.235 | 2.050 | 1.992 | 1,380 MB | 294k |
| lagged with block recompute (`--recompute`) | 2.606 | 2.152 | 1.981 | **1.929** | 674 MB | 240k |

A sample from the exact-clip model after export to the 2-bit format (`scripts/generate.py` with its defaults: prompt
"Once", seed 0, temperature 0.8, top-k 50, at most 200 tokens):

> Once upon a time, there was a boy named Tim. He had a big, strong dog named Max. They loved to play together all
> day. Yesterday, Tim saw a big, heavy rock. He knew it was a gift. Tim took the rock to Max. He showed it to Max.
> Max was very happy.

What this shows:

* **The packed path learns on CUDA:** the reversal task to 94–100% on unseen words, and language to 1.93 nats with
  coherent text from the exported 2-bit model, whose outputs matched the training path exactly (top-1 agreement
  100%).
* **The lagged-clip comparison is confounded by recomputation.** Its two runs share the seed but differ in block
  recomputation as well, and ended 0.063 apart: the run without recomputation 0.058 worse than the exact clip, the
  run with it 0.005 better. The worse run had fallen behind by step 500 and logged more spikes (14 against 7).
  Earlier same-seed GPU runs of `train.py` on this model differed by about 0.002, but recomputation was not
  separated from the clip, so these runs do not give the lagged clip's cost. That needs more seeds, with and
  without recomputation.
* **Block recomputation halved peak memory** (1,380 → 674 MB) at 18% lower speed, and trained normally.

### Packed trainer against fp32 state, 2026-12-09

The same 6.8M model, data and schedule as the language run above (2,000 steps of 64 × 256 tokens, peak learning
rate 3e-3, two-stage schedule, gradient clip 1.0, weight decay 0.1, evaluation on 40 batches), three seeds per arm,
one run at a time on the same card. fp32 state: `train.py` (fp32 latent weights and fp32 AdamW, compiled). Packed:
`train_real.py --fast` with the default exact clip (seed 1337 is the run above). Validation loss in nats at step
2,000:

| Seed | fp32 state (`train.py`) | Packed (`train_real.py --fast`) | Packed − fp32 |
|---|---|---|---|
| 1337 | 1.933 | 1.934 | +0.001 |
| 1338 | 1.912 | 1.939 | +0.027 |
| 1339 | 1.906 | 1.914 | +0.009 |
| Mean | 1.917 | 1.929 | **+0.012** |

* The packed trainer ended behind in all three pairs, by 0.012 nats on average. The runs are paired (same seed and
  batch order), so the yardstick is the standard error of the differences, 0.008: three pairs do not separate the
  final gap from zero (95% interval about −0.02 to +0.05), and they do not establish that the two trainers are
  equivalent: the interval allows a gap several times the measured one. It was also behind at every earlier evaluation in every
  pair: by 0.062, 0.032 and 0.016 nats on average at steps 500, 1,000 and 1,500 (standard errors 0.028, 0.012 and
  0.009).
* The packed models have fewer zero weights from the start: 0.286 against 0.310 at step 0 and 0.26 against 0.34 at
  step 2,000. The step-0 difference comes from the 8-bit grid, which spans ±1.99 times the mean |latent| and clips
  beyond it (14.5% of the initial weights sit on the outermost level, 2.6% at the end); the clipping lowers the
  mean |latent| by 8% and the ternary threshold with it. Why the difference widens in training was not
  investigated.
* This is one small model and one short schedule. Whether the gap stays this small at 53M and beyond has not been
  measured.

Commands, logs and outputs: `benchmarks/results/2026-12-09-audit/` (`train_6.8M_fp32_s*.jsonl`,
`train_real_6.8M_exact*.jsonl`, `followup_gpu_outputs.txt`).

### 0.1.2's options on the 6.8M model, 2026-12-21

The recipe of the two sections above (2,000 steps of 64 × 256 tokens, TinyStories with an 8k vocabulary, peak
learning rate 3e-3, `train_real.py --fast` with the default exact clip), on this release's code, seeds 1337 to 1339,
one run at a time. Each run went in segments of about a minute (`--stop_after`, then `--resume` from the last
checkpoint). Differences are paired by seed: the same initial weights and the same sequences in the same order.
Accumulation runs draw 4 micro-batches of 16 sequences, the same 64 sequences as one batch of 64. Validation loss in
nats at step 2,000, on the same 40 × 64 validation sequences for every run (see the last bullet for the accumulation
runs' own logs):

| Run | Mean of 3 seeds | Against the default (standard error) | Peak allocated | Tokens/s (median) |
|---|---|---|---|---|
| Default (d256 × 8, batch 64) | **1.934** | | 913 MiB | 346k |
| `--batch 16 --accum 4`, 32-bit sums | 1.934 | +0.000 (0.005) | 386 MiB | 144k |
| the same, 16-bit sums | 1.930 | −0.004 (0.005) | 386 MiB | 142k |
| the same, 8-bit sums | 1.933 | −0.001 (0.004) | 386 MiB | 142k |
| the same, 4-bit sums | 1.951 | +0.018 (0.008) | 386 MiB | 143k |
| Looped core: blocks 2–5 run twice (8 blocks of weights, 12 passes) | 1.929 | −0.005 (0.014) | 1,059 MiB | 216k |
| 12 plain blocks (the looped model's depth, 1.5× its block weights) | 1.919 | −0.015 (0.016) | 1,066 MiB | 247k |
| Grouped-query attention, 2 key/value heads (`--n_kv_heads 2`) | 1.945 | +0.011 (0.019) | 912 MiB | 358k |
| Sliding window of 64 tokens, blocks 0 and 7 global | 1.931 | −0.003 (0.010) | 913 MiB | 352k |
| Control: the default with the exact clip on every step (`--clip_passes two`) | 1.927 | −0.007 (0.010) | 937 MiB | 222k |

* **The default matches 0.1.1.** Its mean is 0.005 nats from 0.1.1's three runs of the same recipe (standard error
  0.009; 1.926, 1.960, 1.916 against 1.934, 1.939, 1.914). It peaked at 913 MiB against 0.1.1's 1,380 MiB, because
  the rebuild from codes is on by default in 0.1.2, and ran at 346k to 353k tokens/s at the end against 0.1.1's 296k.
* **Accumulation trains as one batch of the same sequences**, at 32, 16 and 8 bits (+0.000, −0.004 and −0.001).
  Against the 32-bit sums, 16- and 8-bit sums differ by −0.005 (standard error 0.005) and −0.001 (0.002); 4-bit sums
  are 0.017 behind them (0.009). At this size accumulation is 2.4× slower; it is for updates that do not fit as one
  batch.
* **The accumulation runs' own logs read 0.016–0.021 higher, because they were scored on other sequences.**
  `train_real.py` (and `train.py`) drew `--eval_iters` validation batches of `--batch` sequences, so with `--batch 16
  --accum 4` a run was scored on 40 × 16 sequences, the first quarter of the 40 × 64 a run of batch 64 is scored on,
  and that quarter is harder: every final checkpoint here, of either kind, scores 0.016–0.021 higher on it
  (`val_rescored.json`, `val_rescore.py`). The table gives the accumulation runs' final checkpoints re-scored on the
  40 × 64 set. Both scripts now draw validation batches of the update's size (`--batch` × `--accum`) and evaluate
  them `--batch` at a time (`tests/test_training_smoke.py`). Before the cause was found, two other explanations were
  ruled out: a one-step check from the same weights and sequences found the two gradients within 0.3% of each other
  (`accum_one_step_check.txt`), and the exact clip on every step, which accumulation always uses, trains as the
  default does (the control row).
* **The looped core is level with the plain 8-block model and 0.010 behind 12 plain blocks** (standard error 0.002,
  behind in every seed). It costs a 12-block model's compute and activation memory (216k tokens/s, 1,059 MiB) with
  an 8-block model's weights and optimizer state.
* **Grouped-query attention and the window** are within the seed-to-seed noise of the default (standard errors 0.019
  and 0.010) at 256 tokens. These runs show that the options train; they do not test long context, which is what the
  options are for.
* Not in these runs: the byte-level H-Net (no matched baseline), block recomputation, models above 6.8M, and any run
  longer than 2,000 steps.

Logs, the arguments of every run, the scripts that ran and summarised them, and the one-step check:
`benchmarks/results/2026-12-21-0.1.2-quality/` (`run_quality.py`, `report.py`, `report.txt`, `progress.txt`).
Same machine and software as above, code of `061e931` (one baseline at `c721a6f`, which differs only in
documentation).

### Feasibility above 1B (preliminary)

Short checks, 3 warm-up and 4 timed steps each; no sustained run and no checkpoint save or resume at these sizes.
The mode was `real_lagged`, but its first 20 steps use the exact two-pass clip, so every step here, timed ones
included, ran two backward passes (one pass would be faster).

| Model (d_model × layers, heads, FFN) | Tokens per step | Step | Tokens/s | Steady peak allocated / reserved |
|---|---|---|---|---|
| about 1.52B (2048 × 26, 32, 6144) | 4,096 | 1,730 ms | 2.4k | 10.35 / 12.22 GiB |
| about 2.01B (2048 × 35, 32, 6144) | 2,048 | 1,276 ms | 1.6k | 9.17 / 10.98 GiB |

Both initialise and step on the 16 GB card. The whole-GPU readings, including the desktop's 1.7 GiB, were
13.80 and 12.56 GiB.

These checks show fit, not training. They use a constant learning rate of 1e-3 without warm-up. At 1.52B the
training loss rose from 9.96 (step 2) to 11.69 (step 7), above the 10.83 nats of a uniform guess over the
vocabulary; at 2.01B it fell from 9.51 to 8.45.

### What changed during 2026-12-05

| Change | Numerical effect |
|---|---|
| Output-head gradient by a select instead of a scatter-add | bit-identical |
| Head split and rotary step compiled as one function with a hand-written backward | last-bit rounding on the GPU compiled path |
| Layer input preparation and inverse RMS computed inside the compiled layer function | last-bit rounding on the GPU compiled path |
| Ternary weight rebuilt from the latent codes in forward and backward; no int8 ternary tensor kept in between | bit-identical (CPU: every state tensor equal, with a grid rebuild at every step) |
| Garbage from compile-time verification collected at once | none |

Over the day the packed path went from 1.47× slower to about 5% slower at 53M and from 1.20× slower to level at
490M. At 1.09B the step went from about 1,045 ms to 847 ms and steady peak allocated from 9.76 GiB to 8.57 GiB (different
batches and an older memory accounting, so this comparison is approximate).

Measured utilisation while stepping at 53M (`nvidia-smi`, 1 s samples): both paths keep a kernel running in more
than 92% of samples (reference 94.0%, packed 92.4%), so neither waits on the host. A model of the step as matmuls at
the card's bf16 throughput plus elementwise memory traffic at a measured 382 GB/s reproduces the measured phases at
53M within 2%: by that model about 58% of the packed step is matmuls, 8% attention, 32% memory traffic and about 1%
optimizer kernels. This split is an analysis, not a kernel-level trace.

### Validation of the released code

* CPU suites (`test_quant`, `test_lowbit`, `test_packed_opt`, `test_lean`, `test_real`) pass. On the GPU,
  `test_packed_opt` passes and `test_real` passes sections 1 to 6 (run with `--skip_compare --skip_cli`;
  `followup_gpu_outputs.txt`); `test_quant` and `test_lowbit` were not run on the GPU for this release (an earlier
  pass has no log). `test_lean.py --device cuda` fails (next item) and is marked as an expected failure in
  `TBT_GPU_TESTS=1 pytest -m gpu`.
* `test_lean.py --device cuda`, 2026-12-09. A first run stopped at a single-layer check that demanded bit-exact
  agreement and the fp32 bound (1e-4) on the quantizer scale (`followup_gpu_outputs.txt`). On the GPU the compiled
  layer's inverse RMS, summed in another order, differs from the plain one in the last bit (about 1e-7); under bf16
  autocast that can move 4-bit codes on a rounding boundary by one step (at most 0.17% here) and the scale of a
  bf16-input layer by one bf16 step (3.5e-3). The library's run-time check accepts these bounds (at most 0.2% of
  codes, one step each), and the released test now applies them on the GPU while still demanding identical bits on
  the CPU. With that, the single-layer checks, block recomputation (bit-identical in 40 configurations) and the
  whole-model fp32 comparison without the activation quantizer pass (`test_lean_cuda_gpu.txt`).
* **Unresolved:** the test then fails the whole-model 4-bit comparison of the compiled (`--fast`) layers with the
  default layers on the 256-wide, 8-layer model under bf16 autocast: the loss agrees to 1.1e-4, but 1 − cosine of
  the whole gradient is 0.25 (bound 0.05) and every layer's weight gradient differs by 60–110% at similar norm.
  Both paths are deterministic (each repeats exactly), and one bf16 ulp on 0.1% of the embedding moves the default
  path by only 3e-5, so this is not ordinary sensitivity. The same comparison passes in fp32 on that model and in
  fp32 and bf16 on a smaller one. The cause has not been found. The `--fast` training runs in this document
  (including the paired seeds and the example model) include whatever effect it has; the tests after this check
  did not run on the GPU.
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
4-bit Adam moments, fp16 embedding with 4-bit moments, 4-bit packed activation codes kept for backward, updates inside backward,
fused Triton optimizer kernel and compiled lean layers (11 of 11 compiled functions in use, none fell back).
Reference: compiled `train.py` with the same W1.58/A4 forward but **fp32 latent weights and fp32 AdamW**
(the conventional quantisation-aware-training setup for BitNet-style models).

GPT-2 vocabulary (50,304 padded), context 512, TinyStories tokens, batch 8 × 512 = 4,096 tokens per step except
53M (32 × 512 = 16,384). Median of fresh processes (three; two at 53M and 1.09B), each 20 warm-up and 60 timed steps.

| Model (d_model × layers, FFN) | Reference tok/s | Packed tok/s | Packed slowdown | Peak allocated, reference → packed | Peak reserved, reference → packed |
|---|---|---|---|---|---|
| 53M (512 × 8, 1536), 16,384 tokens | 88.5k | 60.4k | 1.47× | 9.65 → 2.85 GiB (3.4× less) | 10.87 → 3.63 GiB |
| 270M (1024 × 16, 3072) | 15.7k | 13.0k | 1.20× | 7.84 → 3.65 GiB (2.1×) | 8.13 → 4.22 GiB |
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
  usable 14.4 GiB. The packed number is an 80-step throughput run on real tokens. With the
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
| W1.58/A4 vs full-precision model, tuned recipes | 1.4980 vs 1.4268: **+0.071** | one seed (seed spread about 0.006); fp32 latents and AdamW for the ternary model |
| Low-bit training state (8-bit latents, 4-bit m and v) vs fp32 latents + fp32 AdamW, same W1.58/A4 model | **+0.0092 and +0.0082** (paired seeds), mean +0.009 | `train.py` with the *simulated* low-bit optimizer (m rounded to nearest, fp32 embedding state) |
| 6-bit instead of 8-bit latents | +0.026 | one seed |

The packed path's layout differs from the simulated arm in three details (stochastic rounding of m, fp16
embedding weight, 4-bit embedding moments). At 53M full length it has not been compared directly. On a 6.8M
proxy model (one seed each) a `train.py` simulation of the packed layout measured −0.001 and the fully low-bit variant including 4-bit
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
53M and above (one 6.8M comparison is in section 1); separate scales for q, k, v and for gate, up; rotation with data held fixed; trained (not
feasibility) models above 100M parameters in the low-bit configuration; training quality of the 8-bit Adam
references; `--recompute` in a full-length run.
