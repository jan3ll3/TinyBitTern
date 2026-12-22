# Curated benchmark results

Raw JSON written by `benchmarks/stepprof.py` for completed runs. Summarised in
[docs/results.md](../../docs/results.md). Each file holds a `summary` (median tokens per second, range, peak
allocated and reserved GiB, number of fresh processes per mode) and the full per-run records (phase times, compile
statistics, GPU state before and after).

## 2026-12-05-final (code in this release)

Same machine and software. One fresh process per file, 15 timed steps after warm-up, no repeats. Packed rows use
`real_lagged` (lagged gradient clip, `train_real.py --fast --clip_passes lagged`); the 53M packed file also holds
a `real1_fast` run (no clipping).

| File | Model | Tokens per step | Modes |
|---|---|---|---|
| `step_53M_reference.json` | 53M, d512 × 8 | 16,384 | default |
| `step_53M_packed.json` | 53M, d512 × 8 | 16,384 | real1_fast, real_lagged |
| `step_490M_reference.json` | 490M, d1280 × 20 | 4,096 | default |
| `step_490M_packed.json` | 490M, d1280 × 20 | 4,096 | real_lagged |
| `step_1.09B_packed.json` | 1.09B, d1664 × 28 | 4,096 | real_lagged |
| `step_1.52B_feasibility.json` | about 1.52B, d2048 × 26 | 4,096 | real_lagged (all steps in its exact two-pass phase), 4 timed steps |
| `step_2.01B_feasibility.json` | about 2.01B, d2048 × 35 | 2,048 | real_lagged (all steps in its exact two-pass phase), 4 timed steps |

## 2026-12-21-0.1.2-speed-memory (code of 0.1.2)

The README's speed and memory comparison run again with 0.1.2's code (`061e931`): `benchmarks/stepprof.py`, one fresh
process per file, 20 warm-up and 15 timed steps, GPT-2 vocabulary, TinyStories tokens (`data_ts`), context 512.
Summarised in [docs/results.md](../../docs/results.md#012-against-the-references-2026-12-21). The 8-bit Adam
reference was not run (no `bitsandbytes` in this environment).

| File | Model | Tokens per step | Mode |
|---|---|---|---|
| `step_53M_packed.json`, `step_53M_recompute.json` | 53M, d512 × 8 | 16,384 | real_lagged, without and with `TBT_LEAN_RECOMPUTE=1` |
| `step_53M_reference.json`, `step_53M_reference_chunked.json` | 53M | 16,384 | default, default_chunked |
| `step_490M_packed.json`, `step_490M_recompute.json` | 490M, d1280 × 20 | 4,096 | real_lagged, without and with recompute |
| `step_490M_reference.json`, `step_490M_reference_chunked.json` | 490M | 4,096 | default, default_chunked |
| `step_1.09B_packed.json`, `step_1.09B_recompute.json` | 1.09B, d1664 × 28 | 4,096 | real_lagged, without and with recompute |

## 2026-12-21-0.1.2-quality (code of 0.1.2)

Quality runs of 0.1.2's options on the 6.8M model of the 2026-12-09 quality runs (d256 × 8, 8k vocabulary,
TinyStories, 2,000 steps of 64 × 256 tokens, `train_real.py --fast`), seeds 1337 to 1339, one directory per run with
its `args.json` (paths replaced by `data_ts8k` and `<out_dir>`) and `log.jsonl`. Summarised in
[docs/results.md](../../docs/results.md#012s-options-on-the-68m-model-2026-12-21).

| File | What |
|---|---|
| `<run>_s<seed>/` | `base` (the default), `acc32`, `acc16`, `acc8`, `acc4` (`--batch 16 --accum 4 --accum_bits N`), `loop` (`--loop_start 2 --loop_end 6 --loop_iters 2`), `plain12` (`--n_layers 12`), `gqa2` (`--n_kv_heads 2`), `win64` (`--window 64 --global_blocks 0,7`) |
| `run_quality.py` | the script that ran them, in segments under 110 s (`--stop_after`, then `--resume`) |
| `progress.txt` | its log of every segment (one segment hit the 110-s limit and its run resumed from the last checkpoint) |
| `exact_s<seed>/` | control: the default with the exact clip on every step (`--clip_passes two`) |
| `report.py`, `report.txt` | the paired summary against the default and against 0.1.1's runs |
| `val_rescore.py`, `val_rescored.json` | every default and accumulation run's final checkpoint scored on the 40 × 64 and the 40 × 16 validation sets: the accumulation runs logged on 40 × 16 (`train_real.py` drew validation batches of `--batch` before the fix), and the docs use their 40 × 64 scores |
| `accum_one_step_check.py`, `accum_one_step_check.txt` | one step from the same weights and sequences: batch 64 against 4 × 16 with 32-bit sums |

## 2026-12-09-audit (code of release 0.1.0; the spot check and stronger references on 0.1.1)

Claims audit, same machine and software. Warm-up 20 and 15 timed steps per fresh process; all modes of one size in
one batch (two processes per mode at 53M, one at 490M). See docs/results.md, "Audit, 2026-12-09".

| File | Model | Tokens per step | Modes |
|---|---|---|---|
| `step_53M_audit.json` | 53M, d512 × 8 | 16,384 | default, default_chunked, real1_fast, real2_fast, real1_lean, real2_lean |
| `step_490M_audit.json` | 490M, d1280 × 20 | 4,096 | default, default_chunked, real1_fast, real1_lean |
| `train_real_53M_fast_lagged_spot.jsonl` | 53M, d512 × 8 | 16,384 | `train_real.py --fast --clip_passes lagged`, 150 steps: its own log (tokens/s per 25 steps, evaluations, `lagged_steps`, `lag_spikes`) |
| `step_53M_strongref.json` | 53M, d512 × 8 | 16,384 | default_chunked, default_chunked_oib, default_chunked_ckpt, default_chunked_oib_ckpt, real_lagged |
| `step_490M_strongref.json` | 490M, d1280 × 20 | 4,096 | the same five |
| `step_53M_8bit.json` | 53M, d512 × 8 | 16,384 | default_chunked_8bit, default_chunked_8bit_oib_ckpt |
| `step_490M_8bit.json` | 490M, d1280 × 20 | 4,096 | the same two |
| `step_1.09B_8bit.json` | 1.09B, d1664 × 28 | 4,096 | default_chunked_8bit_oib_ckpt |
| `step_<size>_recompute.json` (53M, 490M, 1.09B) | as above | as above | real_lagged with `TBT_LEAN_RECOMPUTE=1`, in the same batch as the 8-bit references |
| `step_<size>_recompute_vs_plain.json` (53M, 490M, 1.09B) | as above | as above | real_lagged without `TBT_LEAN_RECOMPUTE=1`, and default_chunked_oib_ckpt at 53M and 490M, in an earlier batch |
| `step_<size>_recompute_earlier_batch.json` (53M, 490M, 1.09B) | as above | as above | real_lagged with `TBT_LEAN_RECOMPUTE=1` in that earlier batch |
| `train_real_6.8M_exact.jsonl`, `train_real_6.8M_lagged.jsonl`, `train_real_6.8M_lagged_recompute.jsonl` | 6.8M, d256 × 8, 8k vocabulary | 16,384 | `train_real.py --fast`, 2,000 steps on TinyStories: exact clip, lagged clip, lagged clip with `--recompute` |
| `proof_of_learning_outputs.txt` | | | commands and outputs of the runs above and of `examples/quickstart.py` (CUDA seeds 0 to 2, CPU seed 0) and `scripts/generate.py` |
| `train_real_53M_fast_lagged_recompute_spot.jsonl` | 53M | 16,384 | `train_real.py --fast --clip_passes lagged --recompute`, 150 steps |
| `train_6.8M_fp32_s1337.jsonl`, `_s1338`, `_s1339` | 6.8M, d256 × 8, 8k vocabulary | 16,384 | `train.py` (fp32 latent weights, fp32 AdamW), 2,000 steps, the recipe of `train_real_6.8M_exact.jsonl`: fp32-state reference, seeds 1337 to 1339 |
| `train_real_6.8M_exact_s1338.jsonl`, `train_real_6.8M_exact_s1339.jsonl` | 6.8M | 16,384 | `train_real.py --fast`, exact clip, seeds 1338 and 1339 (seed 1337 is `train_real_6.8M_exact.jsonl`) |
| `step_53M_8bit_emptycache.json`, `step_53M_recompute_emptycache.json` | 53M, d512 × 8 | 16,384 | default_chunked_8bit_oib_ckpt, and real_lagged with `TBT_LEAN_RECOMPUTE=1`, with the allocator cache emptied before the steady peak is reset |
| `followup_gpu_outputs.txt` | | | commands and outputs of the follow-up GPU checks: the fp32 comparison, a non-finite gradient check, `tests/scripts/test_packed_opt.py`, `test_lean.py` and `test_real.py` with `--device cuda`, and the two runs above |
| `example_model_gpu_samples.txt` | | | output of `scripts/generate.py` on the GPU from the released example model (`docs/example_model.md`), prompt "Once" with the defaults: both published samples, token for token |
| `test_lean_cuda_gpu.txt` | | | output of `tests/scripts/test_lean.py --device cuda` with the single-layer checks on the library's run-time bounds: passes up to the whole-model bf16 fast-path comparison on the 256-wide model, which fails (`docs/results.md`, Validation of the released code) |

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
