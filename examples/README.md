# Examples

Run from the repository root after `pip install -e .`. The probe examples train with `train.py` and its simulated
low-bit optimizer (8-bit latents, 4-bit moments, stored in fp32), because the evaluation scripts read `train.py`
checkpoints; the quick start uses the packed low-bit trainer.

## Quick start (no download, CPU)

```bash
python examples/quickstart.py
```

Trains a 0.86M-parameter ternary, 4-bit-activation model with the packed low-bit trainer on a synthetic
string-reversal task (about three minutes on a desktop CPU), exports it to the 2-bit inference format, reloads it
and reports exact-match accuracy on 200 words never seen in training (95% on the CPU with 0.1.1, seed 0; on CUDA the
result varies between runs: seeds 0 to 2 gave 100%, 77% and 83.5% with 0.1.2 on 2026-12-21). `--device cuda --fast` uses the fused optimizer kernel and compiled layers; `--seed` picks the seed.

## Byte-level H-Net (no download, no tokenizer, CPU)

```bash
python examples/hnet_toy.py
```

Trains a 0.94M-parameter byte-level H-Net (`tbt/hnet_packed.py`) for 200 steps on toy documents the script
generates: sentences, `key=value;` records and counting sequences, packed several to a 256-byte row with attention
isolated between them. On a desktop CPU it took 47 s, and the held-out loss fell from 8.04 to 1.55 bits per byte
(seed 0, 2026-12-19). It then saves, reloads and exports the model, checks that the reload and the
export give the same logits and the reload the same next update, and prints a greedy continuation. This is a
smoke test of the training path, not a language model.

## Algorithmic tasks (synthetic data)

```bash
python examples/algo_data.py --tasks reverse                 # writes data_algo_reverse/ (no download)
python train.py --data data_algo_reverse --run algo_reverse_a4 --act_bits 4 --lat_bits 8 --state_bits 4 --m_round sr \
    --d_model 256 --n_layers 8 --n_heads 4 --ffn_dim 768 --seq_len 256 --batch 64 --steps 2000 --lr 4e-3 --schedule cosine
python examples/algo_eval.py runs/algo_reverse_a4              # exact-match accuracy on held-out questions
```

`algo_data.py` generates five tasks (multi-digit addition written normally and least-significant digit first,
sorting, reversal, bracket closing) with held-out and longer-than-trained test questions.
`algo_eval.py` decodes greedily and counts an answer only if every token is right.

## Byte-level compression: enwik8

```bash
python -I examples/enwik8_prep.py downloads/enwik8.zip data_enwik8
python train.py --data data_enwik8 --run enwik8_a4 --act_bits 4 --lat_bits 8 --state_bits 4 --m_round sr --d_model 256 --n_layers 8 --n_heads 4 \
    --ffn_dim 768 --seq_len 512 --batch 32 --steps 13000 --lr 4e-3 --schedule cosine
python examples/enwik8_eval.py runs/enwik8_a4                  # bits per byte vs gzip / bz2 / xz on the test split
python scripts/export.py runs/enwik8_a4/best.pt                # 2-bit export (CUDA) of the checkpoint scored above
python examples/enwik8_roundtrip.py runs/enwik8_a4/packed.pt   # real arithmetic-coding round trip on the CPU
```

`rangecoder.py` is a small integer arithmetic coder (`python examples/rangecoder.py` runs its self-test);
`cached.py` provides one-token-at-a-time inference with cached keys and values.

## MNIST as a pixel sequence

```bash
python -I examples/mnist_prep.py downloads/mnist data_mnist
python train.py --data data_mnist --run mnist_a4 --act_bits 4 --lat_bits 8 --state_bits 4 --m_round sr --d_model 256 --n_layers 8 --n_heads 4 \
    --ffn_dim 768 --seq_len 1570 --batch 16 --steps 6000 --lr 4e-3 --schedule cosine
python examples/mnist_eval.py runs/mnist_a4                    # accuracy, bits per pixel, sample images
```

## Notes

* The published probe results ([docs/results.md](../docs/results.md)) were produced with fp32 training state. The
  commands above use the low-bit options instead; their accuracy on these tasks is not part of the published
  results.
* The evaluators load `train.py` checkpoints (a full `model` state dict): `enwik8_eval.py` and `mnist_eval.py`
  default to `best.pt`, `algo_eval.py` to `last.pt` (`--ckpt` picks another). They load without running pickled
  code (`weights_only=True`). Checkpoints of the packed trainer (`train_real.py`, format `tbt-real-v1`) are not read
  by them; load its exported `packed.pt` with `tbt.load_packed`, which also runs no pickled code.
* The evaluation scripts take a GPU lock (`gpulock.py`, a `.gpu.lock` directory in the repository root) so that
  concurrent jobs do not disturb each other. Without `nvidia-smi` it relies on the lock alone, a GPU that stays busy
  for 30 minutes is used anyway (with a warning), and a lock left by a killed process is removed.
* Outputs go to `runs/` (ignored by Git).
