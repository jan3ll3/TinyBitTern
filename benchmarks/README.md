# Benchmarks

Four reusable measurement scripts. Results discussed in [docs/results.md](../docs/results.md); curated raw
results in [results/](results/). New outputs go to `benchmarks/out/` (ignored by Git); copy a set into
`results/` by hand when it is curated.

All four run on CUDA by default and refuse to time while the GPU is busy (exit code 3) unless `--force` is given;
they hold a lock directory `.gpu.lock` in the repository root while measuring. `stepprof.py`, `memprof.py` and
`accum_loop_bench.py` run each configuration in a fresh process; `gemm_bench.py` runs all its shapes and formats
in one process. Run from the repository root after `pip install -e .`.

## `stepprof.py`: training throughput

Tokens per second (20 warm-up steps, median of 60 synchronised steps), per-phase time and peak allocated and
reserved memory, for the reference trainer (`train.py` arithmetic, eager or compiled) and the packed trainer.

| Mode | What it times |
|---|---|
| `eager`, `default`, `reduce-overhead`, `max-autotune-no-cudagraphs` | `train.py`'s model and optimizer, uncompiled or with that `torch.compile` mode |
| `real2`, `real1` | `RealTrainer`, plain PyTorch optimizer step, two or one backward passes |
| `real1_fopt` | `real1` with the fused Triton optimizer kernel |
| `real1_fast`, `real2_fast` | fused kernel plus compiled lean layers, one or two backward passes |
| `real_lagged` | `real1_fast` with the lagged gradient clip (`train_real.py --fast --clip_passes lagged`); used for the published rows |
| `real1_lean`, `real2_lean` | compiled lean layers without the fused kernel (`TBT_LEAN_FAST=1` without `--fast`), one or two backward passes |
| `default_chunked` | the compiled reference with the head and cross-entropy in chunks of `--chunk` tokens (`tbt.lean.chunked_ce`), to separate that saving from the low-bit state's |
| `default_chunked_<options>` | stronger references: `default_chunked` plus any of `8bit` (bitsandbytes AdamW8bit moments; needs `pip install bitsandbytes`), `oib` (optimizer step inside backward, no clip), `ckpt` (activation checkpointing per block), joined by `_`, for example `default_chunked_8bit_oib_ckpt`; `--opt fp32` only; all three measured on the GPU on 2026-12-09 (`8bit` with bitsandbytes 0.50.2) |

```bash
# the 2026-12-05 53M comparison (three fresh processes per mode)
python benchmarks/stepprof.py --shape full --opt fp32 --modes default,real1_fast --repeats 3 --chunk 1024
# a shape outside the table: d_model,n_layers,n_heads,ffn_dim[,vocab]
python benchmarks/stepprof.py --dims 1280,20,20,3840 --batch 8 --seq 512 --modes default,real1_fast --repeats 3
# CPU dry run, seconds
python benchmarks/stepprof.py --device cpu --shape tiny --modes eager,real1 --steps 5 --warmup 2
```

Shapes: `tiny`, `proxy` (d256 × 8, vocabulary 8,192, data `data_ts8k`), `full` (53M, d512 × 8, `data_ts`),
`d1024` (270M), `smol135`. Without the dataset folder the script uses random tokens and says so in its output.

## `memprof.py`: peak memory

Peak GPU (or CPU) memory of a training step, split into weights, optimizer state, gradients and
saved-for-backward, plus the peak over five steps; `--sweep` finds the largest batch under a memory cap and
`--ladder` the largest shape.

```bash
python benchmarks/memprof.py --shape full --opt fp32 --path real --batch 32 --seq 512
python benchmarks/memprof.py --shape full --path real --sweep --cap_gib 13.5
python benchmarks/memprof.py --device cpu --shape tiny --path real       # CPU check
```

## `gemm_bench.py`: matmul formats

Kernel and end-to-end time of the three products of every BitLinear at the model's shapes in bf16, fp32, TF32,
INT8 (`torch._int_mm`), FP8 (`torch._scaled_mm`) and NVFP4, with exactness checks for ternary × integer codes.

```bash
python benchmarks/gemm_bench.py --sets proxy,full,d1024 --tokens 4096,16384
```

## `accum_loop_bench.py`: looped blocks and gradient accumulation (0.1.2)

Runs `train_real.py` once per configuration and collects its log into one JSON per group in
`benchmarks/out/0.1.2/` (`--out` for another folder); checkpoints and per-run logs go to `runs/bench-0.1.2/`.
Groups: `quality-loop` (plain and looped 8-block models against a plain 12-block one, then the looped models'
validation loss with the core run 1 to 6 times), `quality-accum` (4 micro-batches with 32-, 16-, 8- and 4-bit
gradient sums, and the plain model with the same exact clip as baseline) and `memory` (490M and 1.09B, tokens per
second and peak allocated memory with and without accumulation). The peaks come from `train_real.py`'s per-phase
records: `peak_alloc_gib` is the training steps' steady state after the first log window, `peak_alloc_cold_gib`
the cold start (compilation, first-call verification) and `peak_alloc_eval_gib` the evaluations, kept apart since
an evaluation holds int8 codes of every layer at once. Each run replaces its run directory (`--overwrite`).
`TBT_ACCUM_KERNELS=0` measures the PyTorch path of the sums (`-unfused` in the names).

```bash
python benchmarks/accum_loop_bench.py --data data_ts --group memory
```

## `review_bench.py`: ablations, batch scaling, looped models, sum noise (0.1.2 review)

Same run discipline as `accum_loop_bench.py` (one fresh `train_real.py` process per configuration, the GPU lock,
one JSON per group, written after every run), into `benchmarks/out/0.1.2-review/`; runs go to `runs/review-0.1.2/`.
Groups: `ablation` (490M, one switch at a time: bf16 forward, integer forward without and with the rebuild, the
exact clip in one pass, in two passes and lagged, 2 x 4 accumulation at 32, 8 and 4 bits, fused and PyTorch sums,
a looped core), `batch` (batches 8 to 48 against batch 8 with 2 to 6 micro-batches), `loops` (d1280 / FFN 3840:
20 plain layers; 12 layers with blocks 2-9 twice; 20 layers with blocks 5-14 three and five times; the
three-times model with 8- and 4-bit sums; the same tokens for each, then `loop-infer` on the three-times model),
`loop-infer` (validation loss and the residual stream's norm and change after each core pass, with the core run 1,
2, 3, 4, 6 and 8 times) and `sum-noise` (`GradAccumulator` alone: K = 1 to 8 adds at 16, 8 and 4 bits against the
fp64 sum). Per run: the `effective` execution config from `args.json`, median and 10th / 90th percentile step
times and tokens per second over training steps only (the first log window, which holds compilation, is left
out), steady-state peak allocated and peak reserved memory, validation losses with the training time at each, and
the training time to the group's worst final validation loss. `--only` runs a subset by name.

```bash
python benchmarks/review_bench.py --data data_ts --group ablation
```

## Methodology

* Report the median of several fresh processes and the range, not a single run. Absolute throughput on the
  development machine moved by about 12% between batches of runs; compare configurations run in the same batch.
* Report peak **allocated** and peak **reserved** memory separately (`torch.cuda.max_memory_allocated` and
  `max_memory_reserved`). Reserved is what limits the batch size in practice.
* State the precision of storage and of arithmetic for every arm. The reference arm uses fp32 latents and fp32
  AdamW; the packed arm low-bit storage with bf16/fp32 arithmetic.
* Use separate compile caches per concurrent job (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`): concurrent
  processes sharing one cache can corrupt it.
* Speed runs do not compare convergence; quality needs full-length runs with paired seeds.
