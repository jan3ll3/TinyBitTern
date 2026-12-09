# TinyBitTern

**Memory-efficient training of ternary-weight, 4-bit-activation transformers on consumer GPUs.**

TinyBitTern is a PyTorch library for training transformers whose weights are ternary (each weight is −1, 0 or +1 in the forward pass) and whose activations are 4-bit. Its main idea is that the training state is stored in low-bit form too: the latent weights use 8-bit codes, the Adam moments use 4 bits, and each layer's quantised activations are kept for the backward pass as 4-bit packed codes. Each layer's float input is also kept, by reference, and makes up about 90% of what backward holds; with `--recompute` only each block's input is kept. Weight updates are applied during the backward pass, so the full set of gradients never has to sit in memory at once. The aim is to train larger models within the memory of a single consumer GPU.

The model architecture and quantisers come from published BitNet work. What TinyBitTern adds is the training-memory engineering.

Version 0.1.1 corrects performance claims made in 0.1.0 and adds the switches that reproduce the published speeds ([changelog](CHANGELOG.md)). Quality has been measured at 53M parameters with the reference trainer and a simulation of the low-bit state, and with the packed trainer itself only on a 6.8M model, where it ended 0.012 nats behind an fp32-state reference (three paired seeds). Memory and throughput are measured up to 1.09B parameters (with a short feasibility check up to 2.01B); [limitations](docs/limitations.md) lists what the release does and does not cover.

## Why use it

Quantisation-aware training of a BitNet-style model usually keeps an fp32 latent copy of every weight plus fp32 Adam moments. That is 12 bytes per parameter before gradients and activations, even though the forward pass only uses ternary weights. With that state, a 16 GB card holds a few hundred million parameters. Standard savings (8-bit optimizer states, activation checkpointing) take a conventional trainer further, and the comparison below includes them.

TinyBitTern stores that state in about 2 bytes per ternary weight. For backward it keeps each layer's float input and its 4-bit activation codes; with `--recompute` it keeps only each block's input. Steady-state peak allocated memory on one 16 GB card (reserved in brackets in the 8-bit Adam and block recompute columns). The 8-bit Adam reference runs without gradient clipping; the others clip. Each step trains on 16,384 tokens at 53M and 4,096 tokens at 490M and 1.09B:

| Model | Reference: fp32 Adam | Reference: fp32 Adam, chunked head | Reference: 8-bit Adam, chunked head, activation checkpointing, optimizer step inside backward | TinyBitTern | TinyBitTern with block recompute (`--recompute`) |
|---|---|---|---|---|---|
| 53M | 8.12 GiB | 3.84 GiB | 1.14 GiB (2.03) | 2.50 GiB | **0.92 GiB** (2.20) |
| 490M | 11.94 GiB | 11.26 GiB | 3.83 GiB (4.76) | 4.71 GiB | **2.05 GiB** (3.69) |
| 1.09B | not run (weights, optimizer state and gradients alone need 16.3 GiB) | not run | 7.73 GiB (8.37) | 8.57 GiB | **3.74 GiB** (5.68) |

Against the fp32 Adam reference with a chunked head (a common technique any trainer can use), TinyBitTern used 1.53× less memory at 53M and 2.39× less at 490M. Against the 8-bit Adam reference, it used **more** memory without `--recompute` at every size, because it keeps every layer's float input and 4-bit codes for backward, while that reference recomputes them. That reference runs without gradient clipping (its optimizer step inside backward applies each gradient as soon as it is complete), while TinyBitTern clips. With `--recompute` TinyBitTern used 1.24× less allocated memory at 53M, 1.87× less at 490M and 2.07× less at 1.09B. By reserved memory, cold start included, it used 8% **more** at 53M (2.20 against 2.03 GiB) and 1.29× and 1.47× less at 490M and 1.09B; with the allocator cache emptied after warm-up, it reserved 1.21× less at 53M (one run each). It ran at about the same speed (5% slower at 53M, 3–6% faster at 490M and 1.09B). `--recompute` costs TinyBitTern about 20% of its own speed. These are memory and speed measurements; the references' training quality was not compared ([details](docs/results.md#8-bit-references-and-block-recomputation-2026-12-09)).

The packed path cannot accumulate gradients, so its tokens per update are limited by activation memory. A conventional trainer can accumulate over micro-batches for about 4 more bytes per parameter. The largest update each setup fits on 16 GB has not been measured.

With `train_real.py --fast --clip_passes lagged`, training speed was within about 5% of the fp32 reference at 53M and level at 490M, one run per size. The lagged one-pass gradient clip that this needs has not been checked over a full-length run. On a 6.8M model, two same-seed runs with the lagged clip ended 0.005 nats better and 0.058 nats worse than the exact clip; the better run also used block recomputation, so the comparison is confounded by it. The lagged clip can cost quality, by an amount these runs do not isolate ([details](docs/results.md#proof-of-learning-on-cuda-2026-12-09)). With the default exact clip, steps are 1.42× slower while the clip needs two backward passes.

## Installation

You need Python 3.11 or newer and PyTorch 2.11 or newer. The project has been tested on Windows 11 with Python 3.14.2, PyTorch 2.11.0+cu128 and triton-windows 3.9.0 ([environment](docs/environment.md)); continuous integration runs the CPU tests on Ubuntu with Python 3.12.

```bash
git clone https://github.com/jan3ll3/TinyBitTern.git
cd TinyBitTern
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -e ".[gpu,test]"     # gpu: Triton for the fused kernel; omit on CPU-only machines
```

Optional extra: `data` (tiktoken, for tokenising text).

## Quick start

The first example needs no download. It runs on a desktop CPU in about three minutes:

```bash
python examples/quickstart.py
```

It trains a 0.86M-parameter ternary model with 4-bit activations and packed low-bit state on a synthetic string-reversal task. It then exports the model to the 2-bit format, reloads it, and reports how many of 200 words never seen in training it reverses exactly (95% on the CPU; 94%, 98% and 100% on CUDA with `--device cuda --fast` and seeds 0 to 2).

The same steps in code:

```python
from tbt import Config, TernaryLM
from tbt.real import RealTrainer, load_exported

cfg = Config(vocab_size=64, seq_len=64, d_model=128, n_layers=4, n_heads=4, ffn_dim=384, act_bits=4)
trainer = RealTrainer(TernaryLM(cfg), device="cuda", seed=0)   # converts the model to packed state
for x, y in batches:                                           # int64 [batch, seq] token tensors
    trainer.step(x, y, lr=3e-3, wd=0.1)
trainer.export("packed.pt")
model = load_exported("packed.pt", device="cuda")
```

To train a language model on TinyStories (see [datasets](docs/datasets.md)):

```bash
python scripts/prepare_data.py --full --out data_ts --val_frac 0.01
python train_real.py --data data_ts --run lm53m --act_bits 4 --lr 3e-3 --device cuda --fast
```

`--fast` turns on the compiled layers and the fused optimizer kernel (CUDA with Triton; the status line printed at the start says whether the kernel is in use). Without it the trainer is much slower ([limitations](docs/limitations.md#engineering)).

The command above keeps the default exact gradient clip, which runs two backward passes per step until the gradient norm settles. At 53M that is 1.42× slower than the reference while it lasts; how long it lasts in a full run has not been measured (in a 300-step run it had not settled). The speeds in the results table use a one-pass lagged clip instead:

```bash
python train_real.py --data data_ts --run lm53m --act_bits 4 --lr 3e-3 --device cuda --fast --clip_passes lagged
```

A 150-step check of this command ran at 83.5k tokens per second at 53M. Its effect on final quality has not been measured at this size, only on a 6.8M model ([details](docs/results.md#audit-2026-12-09-a-fairer-reference-and-the-documented-command)).

For the least memory, add `--recompute`: each block then keeps only its input and is run again in backward, about 20% slower. In the benchmark loop the steady training peak at 53M falls from 2.50 to 0.92 GiB allocated. `train_real.py` itself peaked at 2.25 GiB with `--recompute`, because its evaluation step builds the full output logits at this batch size; without `--recompute` the training step's 3.21 GiB is the peak.

## What it does

| Feature | Details |
|---|---|
| Ternary forward weights | absmean ternary {−1, 0, +1}, one scale per matrix, straight-through estimator |
| 4-bit activations | per-token absmax, optional Hadamard rotation, optional A8 → A4 schedule |
| Low-bit latent ("shadow") weights | 8-bit integer codes on a per-matrix mid-rise grid aligned with the ternary threshold, stochastic rounding, drift-triggered grid rebuild |
| Packed optimizer state | AdamW with 4-bit first and second moments, one bf16 scale per 128 values; fp16 embedding with 4-bit moments |
| Memory-lean backward | custom autograd keeps a reference to each layer's float input, 4-bit packed activation codes and two scalars per token; chunked output head; optional block recomputation |
| Layer-local updates | each matrix is updated as soon as its gradient exists, as in LOMO and PyTorch's optimizer-in-backward pattern; no full gradient set is ever held |
| Exact global-norm clipping | two backward passes over one graph (LOMO's scheme), with an automatic one-pass mode; optional lagged one-pass clip (`--clip_passes lagged`) |
| Fused kernels | one Triton kernel per tensor for the whole packed update; compiled lean layers with self-verification; both on with `--fast` |
| Configurable precision | latent bits, moment rounding, scale type, activation bits, rotation sites; a simulated low-bit optimizer for precision experiments and as a bit-exact test oracle |
| Inference export | 2-bit packed weights (0.25 bytes per ternary weight) with exact reproduction of training-time evaluation logits |

## How it works

Training runs in a loop. The latent weights are turned into ternary weights, the forward pass runs, and each layer keeps its input and its 4-bit activation codes for backward. The backward pass then updates one matrix at a time, and the optimizer state is stored in packed low-bit form.

![Training loop: the persistent state is stored in low-bit form; the forward pass uses ternary weights and 4-bit activations; the lean backward pass hands one matrix gradient at a time to the packed AdamW update](docs/images/training_loop.svg)

The model itself is a decoder-only transformer:

![Model: tokens, embedding, N blocks of RMSNorm, 4-bit activations and ternary projections with RoPE attention and a ReLU² gate, final RMSNorm, tied head with chunked cross-entropy](docs/images/model.svg)

Storage is low-bit, but arithmetic is not. Matmuls run in bf16, and the quantisers and updates run in fp32. For the details, see [architecture](docs/architecture.md), [training mechanics](docs/training.md) and [storage formats](docs/storage_formats.md).

## Results

### It learns, on CUDA

Two checks on the release code with the packed low-bit training state, on one RTX 5060 Ti (2026-12-09):

* **String reversal** (`examples/quickstart.py --device cuda --fast`, 0.86M parameters, 1,500 steps, under a minute): exact reversal of 200 words never seen in training: 94%, 98% and 100% with seeds 0, 1 and 2 (95% on the CPU, seed 0).
* **Language** (6.8M parameters, TinyStories with an 8k vocabulary, 2,000 steps of 16,384 tokens, about 3 minutes): validation loss fell from 9.06 nats (chance) to 2.60 after 500 steps and **1.93** after 2,000. Over three seeds the packed trainer ended at 1.929 on average against 1.917 for the same model trained with fp32 latent weights and fp32 AdamW (`train.py`): 0.012 nats behind (paired standard error 0.008). It was behind in all three pairs at every evaluation, by 0.06 at step 500 narrowing to 0.012 at step 2,000; three pairs neither separate the final gap from zero nor establish that the two trainers are equivalent.

A sample from the exported 2-bit language model, prompt "Once" (the model continued with "upon a time"):

> Once upon a time, there was a boy named Tim. He had a big, strong dog named Max. They loved to play together all day. Yesterday, Tim saw a big, heavy rock. He knew it was a gift. Tim took the rock to Max. He showed it to Max. Max was very happy.

Commands, full outputs and logs: [docs/results.md](docs/results.md#proof-of-learning-on-cuda-2026-12-09). The model itself is a 5.7 MiB download attached to the v0.1.1 release and runs on a GPU or a CPU; on the GPU it reproduces this sample token for token ([example model](docs/example_model.md)).

### Speed and memory

Measured on one RTX 5060 Ti 16 GB (Windows 11, PyTorch 2.11.0+cu128) on 2026-12-05, with the code in this release. Both setups train the same model: ternary weights and 4-bit activations in the forward pass, GPT-2 vocabulary, context 512, TinyStories text.

* **Reference: fp32 Adam** is compiled `train.py`. It keeps an fp32 copy of every weight and fp32 Adam moments, and clips gradients exactly.
* **TinyBitTern** is `train_real.py --fast --clip_passes lagged`. It keeps the training state in about 2 bytes per weight, uses the fused optimizer kernel, and clips with the gradient norms of earlier steps (lagged clip).
* Each figure comes from one fresh process: 15 timed steps after warm-up, both setups in the same batch. Each step trains on 4,096 tokens (16,384 at 53M).

**Speed** in tokens per second (higher is better):

| Model | Reference: fp32 Adam | TinyBitTern | Difference |
|---|---|---|---|
| 53M | 88.1k | 84.2k | TinyBitTern about 5% slower |
| 490M | 10.3k | 10.5k | level (within the spread of single runs) |
| 1.09B | does not fit on the card | 4.8k | |

**Peak memory** in GiB, allocated by PyTorch after the first steps; reserved in brackets (lower is better):

| Model | Reference: fp32 Adam | TinyBitTern | TinyBitTern uses |
|---|---|---|---|
| 53M | 8.12 (10.87) | 2.50 (3.45) | 3.2× less |
| 490M | 11.94 (12.81) | 4.71 (6.39) | 2.5× less |
| 1.09B | does not fit on the card | 8.57 (10.54) | |

These tables compare against fp32 Adam only. TinyBitTern also uses less memory than fp32 Adam with a chunked head, but more than the 8-bit Adam reference (chunked head, activation checkpointing, optimizer step inside backward, no gradient clipping) unless block recompute is on (`--recompute`, about 20% slower; with it TinyBitTern allocates less at every size but reserved 8% more at 53M); see the table under [Why use it](#why-use-it) and [docs/results.md](docs/results.md), which also has cold-start peaks and the caveats.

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
tbt/            framework: model, quantisers, lean backward, packed and simulated optimizers, packed trainer
train.py        reference trainer (autograd, fp32 or simulated low-bit optimizer)
train_real.py   packed low-bit trainer
scripts/        data preparation, export, generation
examples/       quick start, algorithmic tasks, enwik8 compression, MNIST
benchmarks/     throughput, memory and matmul benchmarks; curated results
tests/          CPU and optional GPU correctness tests, smoke tests
docs/           technical documentation
```

## Testing

```bash
pytest                        # CPU: package, smoke and quick correctness tests (a few minutes)
pytest -m slow                # longer CPU correctness suites
TBT_GPU_TESTS=1 pytest -m gpu # GPU suites, including the fused kernel (needs a free GPU); test_lean is a known failure (xfail)
```

## Example tasks

* **Language modelling** on TinyStories and byte-level enwik8.
* **Exact computation**: multi-digit addition, sorting, reversal and bracket matching on synthetic data.
* **Sequence classification and generation**: MNIST as a pixel sequence.
* **Neural compression**: arithmetic coding with the 2-bit model.

The task scripts are described in [examples/README.md](examples/README.md).

## Limitations

The full list is in [docs/limitations.md](docs/limitations.md). The main points are:

* **Low-precision storage, not low-precision arithmetic.** Every matmul runs in bf16, and the quantisers and updates run in fp32. There is no native INT8 or FP4 compute path.
* **Speed was measured in single runs** with a lagged gradient clip. The packed path was about 5% slower than the fp32 reference at 53M and level at 490M. The lagged clip's quality cost was measured only on a 6.8M model.
* **The memory advantage over the 8-bit Adam reference needs `--recompute`.** Against a reference with 8-bit Adam, a chunked head, activation checkpointing and the optimizer step inside backward, TinyBitTern without `--recompute` uses more memory at every size measured (53M to 1.09B). That reference runs without gradient clipping. With `--recompute`, TinyBitTern allocates less at every size but reserved 8% more than it at 53M (cold start included). `--recompute` has been checked in a 150-step run at 53M, a 2,000-step run at 6.8M, a CPU equality test and a GPU bit-identity test of the uncompiled layers; not in a full-length run at 53M or above.
* **Quality evidence covers small models.** At 53M the low-bit training state was measured at +0.009 nats with a simulated optimizer in which the embedding (49% of the parameters at this size) kept fp32 weights and fp32 Adam state. The packed trainer itself was compared with an fp32-state reference only on a 6.8M model, for 2,000 steps: +0.012 nats on average over three paired seeds (+0.001, +0.027 and +0.009; paired standard error 0.008). The packed runs were behind at every evaluation, by 0.06 on average at step 500. Three pairs do not establish equivalence.
* **Single GPU only.** The packed path does not support gradient accumulation, because updates happen inside the backward pass.
* **Model family.** Only decoder-only transformers with a tied embedding. The packed trainer does not support untied heads or `--quant none`.
* **Numerics.** The 4-bit second moment is rounded to nearest, and its effect on long runs is not measured. GPU runs are not bit-repeatable; CPU runs are. The compiled layers changed rounding in the last bit in this release; one regression check shows a small shift that is not yet explained (see [docs/results.md](docs/results.md#validation-of-the-released-code)). On the GPU, a whole-model test of the compiled (`--fast`) layers under bf16 fails: on a 256-wide, 8-layer model their gradients differ in direction from the default layers' (1 − cosine 0.25), for a reason not yet found; the published `--fast` runs include its effect.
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
