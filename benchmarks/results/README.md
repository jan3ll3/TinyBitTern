# Curated benchmark results

Raw JSON written by `benchmarks/stepprof.py` for completed runs. Summarised in
[docs/results.md](../../docs/results.md). Each file holds a `summary` (median tokens per second, range, peak
allocated and reserved GiB, number of fresh processes per mode) and the full per-run records (phase times, compile
statistics, GPU state before and after).

## 2026-12-05-final (code in this release)

Same machine and software. One fresh process per file, 15 timed steps after warm-up, no repeats. Packed rows use
`real_lagged` (lagged gradient clip; its trainer is not included in this repository); the 53M packed file also holds
a `real1_fast` run (no clipping).

| File | Model | Tokens per step | Modes |
|---|---|---|---|
| `step_53M_reference.json` | 53M, d512 × 8 | 16,384 | default |
| `step_53M_packed.json` | 53M, d512 × 8 | 16,384 | real1_fast, real_lagged |
| `step_490M_reference.json` | 490M, d1280 × 20 | 4,096 | default |
| `step_490M_packed.json` | 490M, d1280 × 20 | 4,096 | real_lagged |
| `step_1.09B_packed.json` | 1.09B, d1664 × 28 | 4,096 | real_lagged |
| `step_1.52B_feasibility.json` | about 1.52B, d2048 × 26 | 4,096 | real_lagged, 4 timed steps |
| `step_2.01B_feasibility.json` | about 2.01B, d2048 × 35 | 2,048 | real_lagged, 4 timed steps |

## 2026-12-05 (earlier code, morning of the same day)

RTX 5060 Ti 16 GB, Windows 11, Python 3.14.2, PyTorch 2.11.0+cu128, triton-windows 3.9.0; W1.58 / A4; GPT-2
vocabulary (50,304), TinyStories tokens, context 512. `default` = compiled `train.py` (fp32 latents, fp32 AdamW);
`real1_fast` = packed path with fused optimizer kernel and compiled lean layers; `real_lagged` and `real2_fast` as
in [benchmarks/README.md](../README.md).

| File | Model | Tokens per step | Modes | Processes per mode |
|---|---|---|---|---|
| `step_53M_matched.json` | 53M, d512 × 8 | 16,384 | default, real1_fast, real_lagged | 3 |
| `step_53M_order_check.json` | 53M, alternating order, later batch | 16,384 | default, real1_fast | 2 |
| `step_270M_matched.json` | 270M, d1024 × 16 | 4,096 | default, real1_fast, real_lagged | 3 |
| `step_336M_matched.json` | 336M, d1664 × 7 | 4,096 | default, real1_fast | 3 |
| `step_490M_matched.json` | 490M, d1280 × 20 | 4,096 | default, real1_fast, real_lagged | 3 |
| `step_1.09B_packed_only.json` | 1.09B, d1664 × 28 | 4,096 | real1_fast, real_lagged, real2_fast | 2 |

Data paths inside the files are relative to the development workspace.
