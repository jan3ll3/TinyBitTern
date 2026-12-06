# TinyBitTern

**Memory-efficient training of ternary-weight, 4-bit-activation transformers on consumer GPUs.**

TinyBitTern is a PyTorch library for training transformers whose weights are ternary (each weight is −1, 0 or +1 in the forward pass) and whose activations are 4-bit. Its main idea is that the training state is stored in low-bit form too: the latent weights use 8-bit codes, the Adam moments use 4 bits, and the activations kept for the backward pass use 4 bits. Weight updates are applied during the backward pass, so the full set of gradients never has to sit in memory at once. The aim is to train larger models within the memory of a single consumer GPU.

The model architecture and quantisers come from published BitNet work. What TinyBitTern adds is the training-memory engineering.

Version 0.1.0 is the first release. Quality has been measured on models up to 53M parameters, and memory and throughput up to 1.09B parameters (with a short feasibility check up to 2.01B); [limitations](docs/limitations.md) lists what the release does and does not cover.

## Why use it

Quantisation-aware training of a BitNet-style model usually keeps an fp32 latent copy of every weight plus fp32 Adam moments. That is 12 bytes per parameter before gradients and activations, even though the forward pass only uses ternary weights. On a 16 GB card, conventional training is limited to a few hundred million parameters at useful batch sizes.

TinyBitTern stores that state in about 2 bytes per ternary weight and keeps the activations saved for backward at 4 bits. In the measured configurations, peak memory falls by 2.5× to 3.2× at about the same speed, and training steps of a 1.09B-parameter model run in 8.57 GiB.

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

It trains a 0.86M-parameter ternary model with 4-bit activations and packed low-bit state on a synthetic string-reversal task. It then exports the model to the 2-bit format and decodes a few answers.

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
TBT_LEAN_FAST=1 python train_real.py --data data_ts --run lm53m --act_bits 4 --lr 3e-3 --device cuda
```

## What it does

| Feature | Details |
|---|---|
| Ternary forward weights | absmean ternary {−1, 0, +1}, one scale per matrix, straight-through estimator |
| 4-bit activations | per-token absmax, optional Hadamard rotation, optional A8 → A4 schedule |
| Low-bit latent ("shadow") weights | 8-bit integer codes on a per-matrix mid-rise grid aligned with the ternary threshold, stochastic rounding, drift-triggered grid rebuild |
| Packed optimizer state | AdamW with 4-bit first and second moments, one bf16 scale per 128 values; fp16 embedding with 4-bit moments |
| Memory-lean backward | custom autograd keeps 4-bit packed activation codes and two scalars per token; chunked output head; optional block recomputation |
| Layer-local updates | each matrix is updated as soon as its gradient exists; no full gradient set is ever held |
| Exact global-norm clipping | two backward passes over one graph, with an automatic one-pass mode |
| Fused kernels | one Triton kernel per tensor for the whole packed update; compiled lean layers with self-verification |
| Configurable precision | latent bits, moment rounding, scale type, activation bits, rotation sites; a simulated low-bit optimizer for precision experiments and as a bit-exact test oracle |
| Inference export | 2-bit packed weights (0.25 bytes per ternary weight) with exact reproduction of training-time evaluation logits |

## How it works

Training runs in a loop. The latent weights are turned into ternary weights, the forward pass runs, and the saved activations are kept in 4 bits. The backward pass then updates one matrix at a time, and the optimizer state is stored in packed low-bit form.

![Training loop: the persistent state is stored in low-bit form; the forward pass uses ternary weights and 4-bit activations; the lean backward pass hands one matrix gradient at a time to the packed AdamW update](docs/images/training_loop.svg)

The model itself is a decoder-only transformer:

![Model: tokens, embedding, N blocks of RMSNorm, 4-bit activations and ternary projections with RoPE attention and a ReLU² gate, final RMSNorm, tied head with chunked cross-entropy](docs/images/model.svg)

Storage is low-bit, but arithmetic is not. Matmuls run in bf16, and the quantisers and updates run in fp32. For the details, see [architecture](docs/architecture.md), [training mechanics](docs/training.md) and [storage formats](docs/storage_formats.md).

## Results

Training throughput and peak memory on one RTX 5060 Ti 16 GB (Windows 11, PyTorch 2.11.0+cu128), measured at the end of 2026-12-05 on the code in this release.

* **Packed path:** ternary weights, 4-bit activations, 8-bit latents, 4-bit moments, fused kernel and compiled layers, with a lagged gradient clip (the clip scale comes from earlier steps' norms; see the note below).
* **Reference:** compiled `train.py` with the same W1.58/A4 forward pass, but fp32 latents, fp32 AdamW and exact clipping.
* **Data and size:** GPT-2 vocabulary, context 512, TinyStories tokens. Batches are 4,096 tokens per step, except 53M, which uses 16,384.
* **Method:** one fresh process per row, 15 timed steps after warm-up; reference and packed run in the same batch. Peaks are steady-state (after the first steps).

| Model | Reference step | Packed step | Reference tok/s | Packed tok/s | Peak allocated (reference → packed) | Peak reserved |
|---|---|---|---|---|---|---|
| 53M | 186.0 ms | 194.5 ms | 88.1k | 84.2k | 8.12 → 2.50 GiB (3.2× less) | 10.87 → 3.45 GiB |
| 490M | 395.8 ms | 390.9 ms | 10.3k | 10.5k | 11.94 → 4.71 GiB (2.5× less) | 12.81 → 6.39 GiB |
| 1.09B | does not fit | 846.8 ms | — | 4.8k | — → 8.57 GiB | — → 10.54 GiB |

At 53M the packed path is about 5% slower than the reference; at 490M the two are level (1% apart, within the spread of single runs). The 1.09B row is a throughput run, not a trained model. Models of about 1.52B parameters (4,096 tokens per step, 10.35 GiB) and 2.01B parameters (2,048 tokens per step, 9.17 GiB) also initialise and take training steps on this card; that is a short feasibility check (4 timed steps), not a training result.

The lagged clip used for the packed rows comes from the development workspace and is not included in this release. The release's own trainer without clipping measured 196.9 ms (83.2k tok/s) at 53M in the same run, with the same memory; its default automatic clip mode starts with two backward passes per step and drops to one once the gradient norm has stayed below the clip threshold for 100 steps. Full conditions, cold-start peaks, the earlier measurements and the caveats are in [docs/results.md](docs/results.md).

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
| Saved activations | 4-bit packed (int8 with `--no_pack`) | autograd's |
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
TBT_GPU_TESTS=1 pytest -m gpu # GPU suites, including the fused kernel (needs a free GPU)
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
* **Speed was measured in single runs.** The packed path was about 5% slower than compiled `train.py` with fp32 state at 53M and level at 490M, one run per size; the comparison used a lagged clip that is not part of this release.
* **Quality evidence covers small models.** The low-bit training state was measured at +0.009 nats at 53M, using a simulated optimizer whose layout differs slightly from the packed trainer. The packed layout itself was compared only on 6.8M and tiny models. The runs from 1.09B to 2.01B are memory and throughput tests, not trained models.
* **Single GPU only.** The packed path does not support gradient accumulation, because updates happen inside the backward pass.
* **Model family.** Only decoder-only transformers with a tied embedding. The packed trainer does not support untied heads or `--quant none`.
* **Numerics.** The 4-bit second moment is rounded to nearest, and its effect on long runs is not measured. GPU runs are not bit-repeatable; CPU runs are. The compiled layers changed rounding in the last bit in this release; one regression check shows a small shift that is not yet explained (see [docs/results.md](docs/results.md#validation-of-the-released-code)).
* **Engineering.** The fused optimizer kernel is enabled in code, not from the `train_real.py` command line. Inference is not optimised. Checkpoints are not self-describing. GPU paths were tested on one Windows machine with an RTX 5060 Ti; CI covers the CPU tests on Linux.
* **Interfaces may change.** Module paths, command-line options and checkpoint formats may change between 0.x releases.

## Documentation

[Architecture and quantisation](docs/architecture.md) · [Training mechanics](docs/training.md) ·
[Storage formats](docs/storage_formats.md) · [Results](docs/results.md) · [Benchmarks](benchmarks/README.md) ·
[Datasets](docs/datasets.md) · [Environment](docs/environment.md) · [Limitations](docs/limitations.md) ·
[References](docs/references.md)

## References

TinyBitTern builds on BitNet [1], BitNet b1.58 [2, 3], BitNet a4.8 and v2 [4, 5], stochastic rounding [6], block-wise and 4-bit optimizer states [7, 8], and related work. The full list, with what each reference contributes, is in [docs/references.md](docs/references.md).

## Licence

TinyBitTern is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE) (CC BY-NC 4.0). You may use, share and adapt it for non-commercial purposes, provided you give appropriate credit, link to the licence and indicate if changes were made. Commercial use is not permitted under this licence.

The datasets used in the examples have their own licences; see [docs/datasets.md](docs/datasets.md).

## Citation

If you use TinyBitTern in your work, please cite it using the metadata in [CITATION.cff](CITATION.cff).
