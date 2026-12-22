# TinyBitTern

**Memory-efficient training of ternary-weight, 4-bit-activation transformers on consumer GPUs.**

TinyBitTern is a PyTorch library for training transformers whose weights are ternary (each weight is −1, 0 or +1 in the forward pass) and whose activations are 4-bit. Its main idea is that the training state is stored in low-bit form too: the latent weights use 8-bit codes, the Adam moments use 4 bits, and each layer's quantised activations are kept for the backward pass as 4-bit packed codes. Each layer's float input is also kept, by reference, and makes up about 90% of what backward holds; with `--recompute` only each block's input is kept. Weight updates are applied during the backward pass, so without gradient accumulation the full set of gradients never has to sit in memory at once; with it, one gradient sum per tensor is held during the step, in 4 down to 0.52 bytes per weight. The aim is to train larger models within the memory of a single consumer GPU.

The model architecture and quantisers come from published BitNet work. What TinyBitTern adds is the training-memory engineering.

Version 0.1.2 adds gradient accumulation with gradient sums held in 32, 16, 8 or 4 bits, looped blocks (a core of blocks run several times with shared weights), long-context attention options (grouped-query attention, sliding windows, RoPE scaling, a KV cache for decoding), a byte-level H-Net with its own packed trainer ([architecture](docs/architecture.md#byte-level-h-net-012)), and faster kernels for the packed step ([performance](docs/performance.md)); the [changelog](CHANGELOG.md) lists every change. Except for the H-Net, their quality has been measured only on a 6.8M model, for 2,000 steps with three seeds ([results](docs/results.md#012s-options-on-the-68m-model-2026-12-21)): accumulation with 32-, 16- or 8-bit gradient sums trained as one batch of the same sequences does, and 4-bit sums ended 0.018 nats behind; looped blocks were level with a plain model of the same weights and 0.010 behind one of the same depth; grouped-query attention and windows were within noise at 256 tokens. Accumulation has also had short memory and speed runs at 490M and 1.09B ([raw results](benchmarks/results/2026-12-16-0.1.2/memory.json), [re-run](docs/performance.md#gradient-accumulation-speed-2026-12-21)); looped blocks have not been run on the GPU above 6.8M, and the H-Net has a CPU toy example.

Quality has been measured at 53M parameters with the reference trainer and a simulation of the low-bit state, and with the packed trainer itself only on a 6.8M model, where it ended 0.012 nats behind an fp32-state reference (three paired seeds). Memory and throughput are measured up to 1.09B parameters (with a short feasibility check up to 2.01B); [limitations](docs/limitations.md) lists what the release does and does not cover. Version 0.1.1 corrected performance claims made in 0.1.0.

## Why use it

Quantisation-aware training of a BitNet-style model usually keeps an fp32 latent copy of every weight plus fp32 Adam moments. That is 12 bytes per parameter before gradients and activations, even though the forward pass only uses ternary weights. With that state, a 16 GB card holds a few hundred million parameters. Standard savings (8-bit optimizer states, activation checkpointing) take a conventional trainer further, and the comparison below includes them.

TinyBitTern stores that state in about 2 bytes per ternary weight. For backward it keeps each layer's float input and its 4-bit activation codes, and since 0.1.2 rebuilds the attention and FFN intermediates from those codes instead of keeping them; with `--recompute` it keeps only each block's input. The table gives the steady-state peak memory on one 16 GB card. The first figure is memory **allocated** by PyTorch's tensors; the figure in parentheses is memory **reserved**: what PyTorch's caching allocator has taken from the GPU, including cached free blocks, which is what other programs on the card cannot use. The 8-bit Adam reference runs without gradient clipping; the others clip. Each step trains on 16,384 tokens at 53M and 4,096 tokens at 490M and 1.09B. TinyBitTern and the fp32 references were measured with 0.1.2's code on 2026-12-21; the 8-bit Adam reference with 0.1.1's code on 2026-12-09:

| Model | Reference: fp32 Adam | Reference: fp32 Adam, chunked head | Reference: 8-bit Adam, chunked head, activation checkpointing, optimizer step inside backward (2026-12-09) | TinyBitTern | TinyBitTern with block recompute, `--recompute` |
|---|---|---|---|---|---|
| 53M | 8.12 GiB (9.32) | 3.84 GiB (4.33) | 1.14 GiB (2.03) | 1.10 GiB (2.13) | **0.86 GiB** (1.93) |
| 490M | 11.94 GiB (12.81) | 11.23 GiB (11.95) | 3.83 GiB (4.76) | 2.37 GiB (3.37) | **1.88 GiB** (3.00) |
| 1.09B | not run (weights, optimizer state and gradients alone need 16.3 GiB) | not run | 7.73 GiB (8.37) | 4.36 GiB (5.56) | **3.51 GiB** (5.02) |

Against the fp32 Adam reference with a chunked head (a common technique any trainer can use), TinyBitTern allocated 3.5× less memory at 53M and 4.7× less at 490M. Against the 8-bit Adam reference it allocated less at every size, also without `--recompute`: 3% less at 53M, 1.62× less at 490M and 1.77× less at 1.09B, though at 53M it reserved 5% more (2.13 against 2.03 GiB). With `--recompute` it allocated 1.33×, 2.04× and 2.20× less and reserved 1.05×, 1.59× and 1.67× less. That reference runs without gradient clipping (its optimizer step inside backward applies each gradient as soon as it is complete), while TinyBitTern clips. It was not run again for 0.1.2 because `bitsandbytes` is not installed in the environment of the 0.1.2 runs; the fp32 references, which were, allocated what they allocated on 2026-12-09 (8.12 and 11.94 GiB; 3.84 and 11.23 against 11.26 GiB with a chunked head). TinyBitTern ran at 89.8k, 12.6k and 5.8k tokens per second, and with `--recompute` at 83.0k, 10.9k and 5.1k (8–13% slower), against 68.9k, 7.6k and 3.5k for the 8-bit reference on 2026-12-09; speeds from two sessions compare only roughly. These are memory and speed measurements; the references' training quality was not compared ([details](docs/results.md#012-against-the-references-2026-12-21)).

Since 0.1.2 the packed path accumulates gradients (`--accum N`): it holds one gradient sum per ternary matrix and for the embedding during the step, at 4, 2, 1.016 or 0.516 bytes per weight with `--accum_bits` 32 (the default), 16, 8 or 4. A conventional trainer accumulates over micro-batches for about 4 more bytes per parameter (2 in bf16). Below 32 bits the sums add rounding noise ([changelog](CHANGELOG.md)). On a 6.8M model accumulation with 32-, 16- or 8-bit sums trained as one batch of the same sequences does, and 4-bit sums ended 0.018 nats behind ([results](docs/results.md#012s-options-on-the-68m-model-2026-12-21)). The largest update each setup fits on 16 GB has not been measured.

With `train_real.py --fast --clip_passes lagged`, training speed was level with the fp32 reference at 53M (89.8k against 89.0k tokens per second; 3% slower than its chunked-head variant) and 1.21× faster at 490M, one run per size. The lagged one-pass gradient clip that this needs has not been checked over a full-length run. On a 6.8M model, two same-seed runs with the lagged clip ended 0.005 nats better and 0.058 nats worse than the exact clip; the better run also used block recomputation, so the comparison is confounded by it. The lagged clip can cost quality, by an amount these runs do not isolate ([details](docs/results.md#proof-of-learning-on-cuda-2026-12-09)). With the default exact clip, steps are 1.42× slower while the clip needs two backward passes.

Where a step's time goes, and how to find a fast configuration for a GPU and memory budget (`autotune.py`):
[docs/performance.md](docs/performance.md).

## Installation

You need Python 3.11 or newer and PyTorch 2.11 or newer. The project has been tested on Windows 11 with Python 3.14.2, PyTorch 2.11.0+cu128 and triton-windows 3.9.0 ([environment](docs/environment.md)); continuous integration runs the CPU tests on Ubuntu with Python 3.12.

```bash
git clone https://github.com/jan3ll3/TinyBitTern.git
cd TinyBitTern
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -e ".[gpu,test]"     # gpu: Triton for the fused kernel; omit on CPU-only machines
```

Optional extras: `data` (tiktoken and huggingface_hub, for `scripts/prepare_data.py`, which the TinyStories commands below need) and `generate` (safetensors and tiktoken, for `.safetensors` models and `scripts/generate.py`).

## Quick start

The first example needs no download. It runs on a desktop CPU in about three minutes:

```bash
python examples/quickstart.py
```

It trains a 0.86M-parameter ternary model with 4-bit activations and packed low-bit state on a synthetic string-reversal task. It then exports the model to the 2-bit format, reloads it, and reports how many of 200 words never seen in training it reverses exactly. With `--device cuda --fast` the result varies from run to run, because GPU runs are not bit-repeatable: seeds 0 to 2 gave 100%, 77% and 83.5% with 0.1.2, and 87%, 96% and 53.5% with 0.1.1 in the same session (2026-12-21). On the CPU, with 0.1.1, seed 0 gave 95%.

A byte-level H-Net, also without a download or a tokenizer, trains on generated toy documents in under a minute on a desktop CPU, then saves, reloads and exports itself and checks that the logits agree ([examples](examples/README.md#byte-level-h-net-no-download-no-tokenizer-cpu)):

```bash
python examples/hnet_toy.py
```

The same steps in code:

```python
from tbt import Config, TernaryLM
from tbt.real import RealTrainer, load_exported

cfg = Config(vocab_size=64, seq_len=64, d_model=128, n_layers=4, n_heads=4, ffn_dim=384, act_bits=4)
trainer = RealTrainer(TernaryLM(cfg), device="cuda", seed=0)   # converts the model to packed state
for x, y in batches:                                           # int64 [batch, seq] token tensors
    trainer.step(x, y, lr=3e-3, wd=0.1)
trainer.export("packed.pt")
model = load_exported("packed.pt", device="cuda")                # weights_only=True: runs no pickled code
```

To train a language model on TinyStories (see [datasets](docs/datasets.md)):

```bash
python scripts/prepare_data.py --full --out data_ts --val_frac 0.01
python train_real.py --data data_ts --run lm53m --act_bits 4 --lr 3e-3 --device cuda --fast
```

A run directory (`runs/<run>`) that already holds a run is refused: continue it with `--resume runs/<run>/last.pt`,
replace it with `--overwrite`, or pick another `--run`.

`--fast` turns on the compiled layers and the fused optimizer kernel (CUDA with Triton; the status line printed at the start says whether the kernel is in use). Without it the trainer is much slower ([limitations](docs/limitations.md#engineering)).

The command above keeps the default exact gradient clip, which runs two backward passes per step until the gradient norm settles. At 53M that is 1.42× slower than the reference while it lasts; how long it lasts in a full run has not been measured (in a 300-step run it had not settled). The speeds in the results table use a one-pass lagged clip instead:

```bash
python train_real.py --data data_ts --run lm53m_lagged --act_bits 4 --lr 3e-3 --device cuda --fast --clip_passes lagged
```

A 150-step check of this command ran at 83.5k tokens per second at 53M. Its effect on final quality has not been measured at this size, only on a 6.8M model ([details](docs/results.md#audit-2026-12-09-a-fairer-reference-and-the-documented-command)).

For the least memory, add `--recompute`: each block then keeps only its input and is run again in backward, 8–13% slower in 0.1.2 (about 20% in 0.1.1). In the benchmark loop the steady training peak at 53M falls from 1.10 to 0.86 GiB allocated (0.1.1: 2.50 to 0.92). With 0.1.1, `train_real.py` itself peaked at 2.25 GiB with `--recompute`, because its evaluation step builds the full output logits at this batch size; without `--recompute` the training step's 3.21 GiB was the peak.

## What it does

| Feature | Details |
|---|---|
| Ternary forward weights | absmean ternary {−1, 0, +1}, one scale per matrix, straight-through estimator |
| 4-bit activations | per-token absmax, optional Hadamard rotation, optional A8 → A4 schedule |
| Low-bit latent ("shadow") weights | 8-bit integer codes on a per-matrix mid-rise grid aligned with the ternary threshold, stochastic rounding, drift-triggered grid rebuild |
| Packed optimizer state | AdamW with 4-bit first and second moments, one bf16 scale per 128 values; fp16 embedding with 4-bit moments |
| Memory-lean backward | custom autograd keeps a reference to each layer's float input, 4-bit packed activation codes and two scalars per token; chunked output head; optional block recomputation |
| Layer-local updates | each matrix is updated as soon as its gradient exists, as in LOMO and PyTorch's optimizer-in-backward pattern; without accumulation no full gradient set is ever held |
| Gradient accumulation, looped blocks | one gradient sum per tensor during a step, in 32, 16, 8 or 4 bits (4 to 0.52 bytes per weight), added and read in fused kernels on CUDA; a core of blocks run several times with shared weights (0.1.2) |
| Long-context attention | grouped-query attention (`n_kv_heads`), causal sliding windows with chosen global blocks, RoPE position interpolation; `tbt/infer.py` decodes with a KV cache (0.1.2) |
| Byte-level H-Net | a learned router groups bytes into chunks for a ternary core, several documents packed per row with attention isolated between them; packed trainer with save, load and 2-bit export (`tbt/hnet_packed.py`, 0.1.2) |
| Exact global-norm clipping | two backward passes over one graph (LOMO's scheme), with an automatic one-pass mode; optional lagged one-pass clip (`--clip_passes lagged`) |
| Fused kernels | one Triton kernel per tensor for the whole packed update; compiled lean layers with self-verification; both on with `--fast` |
| Configurable precision | latent bits, moment rounding, scale type, activation bits, rotation sites; a simulated low-bit optimizer for precision experiments and as a bit-exact test oracle |
| Inference export | 2-bit packed weights (0.25 bytes per ternary weight) with exact reproduction of training-time evaluation logits |

## How it works

Training runs in a loop. The latent weights are turned into ternary weights, the forward pass runs, and each layer keeps its input and its 4-bit activation codes for backward. The backward pass then updates one matrix at a time, and the optimizer state is stored in packed low-bit form.

![Training loop: the persistent state is stored in low-bit form; the forward pass uses ternary weights and 4-bit activations; the lean backward pass hands one matrix gradient at a time to the packed AdamW update](docs/images/training_loop.svg)

The model itself is a decoder-only transformer:

![Model: tokens, embedding, N blocks of RMSNorm, 4-bit activations and ternary projections with RoPE attention and a ReLU² gate, final RMSNorm, tied head with chunked cross-entropy](docs/images/model.svg)

Storage is low-bit, but arithmetic is not. Training matmuls run in bf16, and the quantisers and updates run in fp32; only the packed trainer's evaluation multiplies the int8 codes themselves (`torch._int_mm`). For the details, see [architecture](docs/architecture.md), [training mechanics](docs/training.md) and [storage formats](docs/storage_formats.md).

## Results

### It learns, on CUDA

Two checks with 0.1.1's code and the packed low-bit training state, on one RTX 5060 Ti (2026-12-09):

* **String reversal** (`examples/quickstart.py --device cuda --fast`, 0.86M parameters, 1,500 steps, under a minute): exact reversal of 200 words never seen in training: 94%, 98% and 100% with seeds 0, 1 and 2 (95% on the CPU, seed 0). Run again on 2026-12-21, the same seeds gave 87%, 96% and 53.5% with 0.1.1 and 100%, 77% and 83.5% with 0.1.2: on CUDA this result varies widely between runs.
* **Language** (6.8M parameters, TinyStories with an 8k vocabulary, 2,000 steps of 16,384 tokens, about 3 minutes): validation loss fell from 9.06 nats (chance) to 2.60 after 500 steps and **1.93** after 2,000. Over three seeds the packed trainer ended at 1.929 on average against 1.917 for the same model trained with fp32 latent weights and fp32 AdamW (`train.py`): 0.012 nats behind (paired standard error 0.008). It was behind in all three pairs at every evaluation, by 0.06 at step 500 narrowing to 0.012 at step 2,000; three pairs neither separate the final gap from zero nor establish that the two trainers are equivalent.

A sample from the exported 2-bit language model, prompt "Once" (the model continued with "upon a time"):

> Once upon a time, there was a boy named Tim. He had a big, strong dog named Max. They loved to play together all day. Yesterday, Tim saw a big, heavy rock. He knew it was a gift. Tim took the rock to Max. He showed it to Max. Max was very happy.

Commands, full outputs and logs: [docs/results.md](docs/results.md#proof-of-learning-on-cuda-2026-12-09). The model itself is a 5.7 MiB download attached to the v0.1.1 release and runs on a GPU or a CPU; on the GPU it reproduces this sample token for token ([example model](docs/example_model.md)).

### Speed and memory

Measured on one RTX 5060 Ti 16 GB (Windows 11, PyTorch 2.11.0+cu128) on 2026-12-21, with 0.1.2's code ([raw results and the 0.1.1 figures](docs/results.md#012-against-the-references-2026-12-21)). Both setups train the same model: ternary weights and 4-bit activations in the forward pass, GPT-2 vocabulary, context 512, TinyStories text.

* **Reference: fp32 Adam** is compiled `train.py`. It keeps an fp32 copy of every weight and fp32 Adam moments, and clips gradients exactly.
* **TinyBitTern** is `train_real.py --fast --clip_passes lagged`. It keeps the training state in about 2 bytes per weight, uses the fused optimizer kernel, and clips with the gradient norms of earlier steps (lagged clip).
* Each figure comes from one fresh process: 15 timed steps after 20 warm-up steps, both setups in the same session. Each step trains on 4,096 tokens (16,384 at 53M).

**Speed** in tokens per second (higher is better):

| Model | Reference: fp32 Adam | TinyBitTern | Difference |
|---|---|---|---|
| 53M | 89.0k | 89.8k | level (0.1.1: 84.2k, about 5% slower) |
| 490M | 10.4k | 12.6k | TinyBitTern 1.21× faster (0.1.1: 10.5k, level) |
| 1.09B | does not fit on the card | 5.8k (0.1.1: 4.8k) | |

**Peak memory** in GiB after the first steps (lower is better): allocated by PyTorch's tensors, then in parentheses reserved by its caching allocator (allocated memory plus cached free blocks, the amount the card cannot give to other programs):

| Model | Reference: fp32 Adam, allocated (reserved) | TinyBitTern, allocated (reserved) | TinyBitTern uses |
|---|---|---|---|
| 53M | 8.12 (9.32) | 1.10 (2.13) | 7.3× less (0.1.1: 2.50 (3.45), 3.2× less) |
| 490M | 11.94 (12.81) | 2.37 (3.37) | 5.0× less (0.1.1: 4.71 (6.39), 2.5× less) |
| 1.09B | does not fit on the card | 4.36 (5.56) (0.1.1: 8.57 (10.54)) | |

These tables compare against fp32 Adam only. TinyBitTern also allocates less than fp32 Adam with a chunked head and, at every size, less than the 8-bit Adam reference (chunked head, activation checkpointing, optimizer step inside backward, no gradient clipping), though at 53M it reserves 5% more than that reference unless block recompute is on (`--recompute`, 8–13% slower); see the table under [Why use it](#why-use-it) and [docs/results.md](docs/results.md), which also has cold-start peaks and the caveats.

The 1.09B figures come from a throughput run, not a trained model. Models of about 1.52B and 2.01B parameters also initialise and take training steps on this card; those short checks show only that the models fit ([feasibility](docs/results.md#feasibility-above-1b-preliminary)).

Quality (53M, TinyStories, 82M tokens): storing latents in 8 bits and moments in 4 bits cost **+0.009 nats** over fp32 state (two paired seeds, simulated layout). Ternary weights with 4-bit activations cost +0.071 nats against a full-precision model of the same size (one seed).

## Precision configurations

| Component | Packed trainer (`train_real.py`) | Reference trainer (`train.py`) |
|---|---|---|
| Forward weights | ternary | ternary or full precision (`--quant none`) |
| Activations | 4, 8 or 16 bits (`--act_bits`), A8 → A4 (`--a8_frac`), Hadamard (`--hadamard`, `--hadamard_layers`) | same |
| Latent weights | 2–16-bit codes (`--lat_bits`, default 8) | fp32, or simulated 4/5/6/8 bits |
| First moment | 4-bit, stochastic or nearest rounding (`--m_round`), or none (`--lat_beta1 0`) | fp32, or simulated 4/8 bits |
| Second moment | 4-bit, nearest | fp32, or simulated 4/8 bits, or one per row (`--v_row`) |
| Block scales | bf16, fp16 or fp32 (`--scale_dtype`) | — |
| Embedding | fp16 weight, 4-bit moments | fp32, optional simulated 4-bit moments |
| Saved activations | each layer's input (bf16/fp32, by reference) plus 4-bit packed codes (int8 with `--no_pack`) | autograd's |
| Forward arithmetic | bf16 autocast (`--no_autocast` for fp32) | bf16 autocast |

## Hardware and software

| | Status |
|---|---|
| NVIDIA GPU with CUDA, PyTorch 2.11 | tested on RTX 5060 Ti 16 GB (sm_120) |
| Triton (fused optimizer kernel, compiled layers) | tested with triton-windows 3.9.0; falls back to plain PyTorch without it |
| CPU | correctness tests, tiny training runs, export and inference |
| Linux | expected to work; CI runs the CPU tests on Linux |
| Multi-GPU | not supported |

## Repository layout

```
tbt/            framework: model, quantisers, lean backward, packed and simulated optimizers, packed trainer,
                byte-level H-Net, KV-cache inference
train.py        reference trainer (autograd, fp32 or simulated low-bit optimizer)
train_real.py   packed low-bit trainer
scripts/        data preparation, export, generation
examples/       quick start, byte-level H-Net, algorithmic tasks, enwik8 compression, MNIST
benchmarks/     throughput, memory and matmul benchmarks; curated results
tests/          CPU and optional GPU correctness tests, smoke tests
docs/           technical documentation
```

## Testing

```bash
pytest                        # CPU: package, smoke and quick correctness tests (a few minutes)
pytest -m slow                # longer CPU correctness suites
TBT_GPU_TESTS=1 pytest -m gpu # GPU suites, including the fused optimizer and gradient-sum kernels (needs a free GPU)
TBT_GPU_TESTS=1 TBT_TEST_DEVICE=cuda pytest -m gpu tests/test_accum_loop.py   # accumulation and looped blocks on the GPU
```

On the GPU, `test_correctness.py::test_gpu[test_lean]` runs for several minutes and fails one check: on a small
60-wide model with Hadamard rotations, a compiled input-preparation function matches the default arithmetic on its
first call and differs on a later one (0.25% of its 4-bit codes). The fast path detects this and falls back to the
default arithmetic for that function, as designed ([limitations](docs/limitations.md#engineering)); the same check
fails on 0.1.2's first commits. Every other GPU test passes. `python tests/scripts/test_lean.py --device cuda
--fast_models proxy --fast_amp bf16` (and `odd`, `fp32`) runs the script's fast-path part one piece at a time.

## Example tasks

* **Language modelling** on TinyStories and byte-level enwik8.
* **Exact computation**: multi-digit addition, sorting, reversal and bracket matching on synthetic data.
* **Sequence classification and generation**: MNIST as a pixel sequence.
* **Neural compression**: arithmetic coding with the 2-bit model.
* **Byte-level modelling without a tokenizer**: a small H-Net on generated toy documents.

The task scripts are described in [examples/README.md](examples/README.md).

## Limitations

The full list is in [docs/limitations.md](docs/limitations.md). The main points are:

* **Low-precision storage, not low-precision arithmetic.** Every training matmul runs in bf16, and the quantisers and updates run in fp32. Training has no native INT8 or FP4 compute path; only the packed trainer's evaluation multiplies int8 codes (`torch._int_mm`, exact int32 sums).
* **Not yet low-bit in memory traffic everywhere.** The largest item is the float activations kept for backward (each layer's bf16 input and attention's q, k, v: about 90% of what backward holds; `--recompute` is the only mitigation today). The embedding is stored in fp16 (3.03 bytes per weight with its moments); in training on CUDA the head uses it in fp16 as it is, while evaluation and the CPU still copy it to bf16 for the head. Some paths still move fp32 tensors the size of a weight matrix: the inference layer's per-call unpack, the head's embedding gradient, the fp32 gradient read back from a 16-, 8- or 4-bit gradient sum, and others. [Limitations](docs/limitations.md#low-bit-memory-traffic-what-is-not-low-bit-yet) lists each with its planned fix.
* **Speed was measured in single runs** with a lagged gradient clip. The packed path was about 5% slower than the fp32 reference at 53M and level at 490M. The lagged clip's quality cost was measured only on a 6.8M model.
* **At 53M the memory advantage over the 8-bit Adam reference is small.** Against a reference with 8-bit Adam, a chunked head, activation checkpointing and the optimizer step inside backward, 0.1.2 allocates less at every size measured (53M to 1.09B), but only 3% less at 53M without `--recompute`, where it reserves 5% more (cold start included); with `--recompute` it allocates and reserves less at every size. That reference runs without gradient clipping, and it was measured with 0.1.1's code (it needs `bitsandbytes`, which the environment of the 0.1.2 runs does not have). `--recompute` has been checked in a 150-step run at 53M, a 2,000-step run at 6.8M, a CPU equality test and a GPU bit-identity test of the uncompiled layers; not in a full-length run at 53M or above.
* **Quality evidence covers small models.** At 53M the low-bit training state was measured at +0.009 nats with a simulated optimizer in which the embedding (49% of the parameters at this size) kept fp32 weights and fp32 Adam state. The packed trainer itself was compared with an fp32-state reference only on a 6.8M model, for 2,000 steps: +0.012 nats on average over three paired seeds (+0.001, +0.027 and +0.009; paired standard error 0.008). The packed runs were behind at every evaluation, by 0.06 on average at step 500. Three pairs do not establish equivalence.
* **Single GPU only.** No data, tensor or pipeline parallelism. Gradient accumulation (`--accum`) holds one sum per tensor during a step: 4 bytes per weight at the default 32 bits, down to 0.52 at 4 bits. Below 32 bits the sums add noise, accumulation has had only short runs on the GPU, and looped blocks no GPU run.
* **Model family.** Only decoder-only transformers with a tied embedding. The packed trainer does not support untied heads or `--quant none`.
* **Numerics.** The 4-bit second moment is rounded to nearest, and its effect on long runs is not measured. GPU runs are not bit-repeatable; CPU runs are. The compiled layers changed rounding in the last bit in 0.1.1; one regression check shows a small shift that is not yet explained (see [docs/results.md](docs/results.md#validation-of-the-released-code)). Under bf16 on a 256-wide test model, the compiled (`--fast`) and default layers' gradients differ in direction (1 − cosine 0.18–0.32), about as much as bf16 alone moves either from the fp32 gradient (0.40–0.46); the GPU test bounds the compiled path by that. The compiled path checks each function against the default arithmetic and falls back where they differ; on one small test model one function differs only on a later call (see Testing).
* **Engineering.** The published speeds need `--fast`; without the fused optimizer kernel the packed trainer was 1.4× to 2.0× slower than the reference. Inference is not optimised. Checkpoints are not self-describing. GPU paths were tested on one Windows machine with an RTX 5060 Ti; CI covers the CPU tests on Linux.
* **Interfaces may change.** Module paths, command-line options and checkpoint formats may change between 0.x releases.

## Documentation

[Architecture and quantisation](docs/architecture.md) · [Training mechanics](docs/training.md) ·
[Storage formats](docs/storage_formats.md) · [Results](docs/results.md) · [Benchmarks](benchmarks/README.md) ·
[Datasets](docs/datasets.md) · [Environment](docs/environment.md) · [Limitations](docs/limitations.md) ·
[Example model](docs/example_model.md) · [References](docs/references.md)

## References

TinyBitTern builds on BitNet [1], BitNet b1.58 [2, 3], BitNet a4.8 and v2 [4, 5], stochastic rounding [6], 8-bit integer latent weights with stochastic rounding [20], block-wise and 4-bit optimizer states [7, 8], updates inside backward and the two-pass clip of LOMO [18, 19], and related work. The full list, with what each reference contributes, is in [docs/references.md](docs/references.md).

## Third-party data

The datasets used in the examples have their own licences; see [docs/datasets.md](docs/datasets.md).

## Citation

If you use TinyBitTern in your work, please cite it using the metadata in [CITATION.cff](CITATION.cff).
