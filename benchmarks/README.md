# Benchmarks

Three reusable measurement scripts. Results discussed in [docs/results.md](../docs/results.md); curated raw
results in [results/](results/). New outputs go to `benchmarks/out/` (ignored by Git).

All three run on CUDA by default and refuse to time while the GPU is busy (exit code 3) unless `--force` is given;
they hold a lock directory `.gpu.lock` in the repository root while measuring. Each configuration runs in a fresh
process. Run from the repository root after `pip install -e .`.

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
