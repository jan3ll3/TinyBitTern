# Example model: TinyStories 6.8M

A small language model trained with TinyBitTern's packed low-bit trainer. It is published so that the sample in the
README can be checked and the inference path tried without training first. It demonstrates the trainer; it is not
a useful language model.

**Intended use:** checking the README sample and trying the inference path. It is not meant for generating text for
any other purpose.

## File

| | |
|---|---|
| File | `tinybittern-tinystories-6.8m.safetensors`, attached to the [v0.1.1 release](https://github.com/jan3ll3/TinyBitTern/releases/tag/v0.1.1) with a `SHA256SUMS` file |
| Size | 5,990,688 bytes (5.71 MiB) |
| SHA-256 | `e9cd96ef4ffd324543561df7ed7d134b68a1e8ae08d98c048b850794096cb891` |
| Content | the `tbt-packed2-v1` tensors (2-bit packed ternary weights, fp16 embedding shared with the output head, fp32 norm gains and scales); the small-vocabulary table as `tokenizer.new2old`; the format name, model config and tokenizer metadata as one JSON object in the header ([storage formats](storage_formats.md#files)) |

The weights are not in the Git repository, which holds no binary files.

## Use

```bash
pip install -e ".[generate]"     # safetensors and tiktoken
curl -LO https://github.com/jan3ll3/TinyBitTern/releases/download/v0.1.1/tinybittern-tinystories-6.8m.safetensors
curl -LO https://github.com/jan3ll3/TinyBitTern/releases/download/v0.1.1/SHA256SUMS
sha256sum -c SHA256SUMS
python scripts/generate.py tinybittern-tinystories-6.8m.safetensors --prompt "Once upon a time" --tokens 120
```

`generate.py` runs on the GPU when CUDA is available and on the CPU otherwise (`--device cpu` to choose). From
Python:

```python
from tbt import load_packed

model, cfg, meta = load_packed("tinybittern-tinystories-6.8m.safetensors")   # packed TernaryLM in eval mode
```

`load_packed` reads the file without running pickled code. `meta["new2old"]` maps the model's 8,192 token ids to
GPT-2 ids (`-1` for `<unk>`); `meta["unk"]` and `meta["eot"]` are the unknown and end-of-text ids. With
`TBT_EXAMPLE_MODEL` set to the file's path, `pytest tests/test_example_model.py` checks the download against the
SHA-256 above and scores the README sample with it.

## Model

| | |
|---|---|
| Shape | 8 layers, d_model 256, 4 heads, FFN 768 (ReLU²), rotary positions, context 256 tokens |
| Parameters | 8.93M in all: 6.82M ternary weights in every attention and FFN projection (the "6.8M" in the name); 2.10M in the embedding, shared with the output head; 12.5k norm gains |
| Activations | 4-bit at the input of every ternary layer |
| Vocabulary | 8,192: the 8,191 most frequent GPT-2 tokens of the TinyStories training set (99.87% of its tokens) and `<unk>` |

## Training

Trained by `train_real.py`, the packed trainer: 8-bit latent weight codes, 4-bit Adam moments, an fp16 embedding with
4-bit moments, updates applied inside backward, and the default exact gradient clip. No full-precision copy of the
ternary weights, the embedding or their optimizer state was kept; the 12.5k norm gains and their AdamW moments are
fp32.

```bash
python train_real.py --data data_ts8k --d_model 256 --n_layers 8 --n_heads 4 --ffn_dim 768 --seq_len 256 --batch 64 --steps 2000 --warmup 200 --lr 3e-3 --act_bits 4 --eval_every 500 --eval_iters 40 --log_every 100 --device cuda --fast --seed 1337 --run tinystories-6.8m
python scripts/to_safetensors.py runs/tinystories-6.8m/packed.pt tinybittern-tinystories-6.8m.safetensors
```

* Data: TinyStoriesV2-GPT4 with the 8k vocabulary (`data_ts8k`, [datasets](datasets.md)). 2,000 steps of 64 × 256
  tokens, 32.8M tokens in all, about 6% of one pass over the training set.
* Hardware: one RTX 5060 Ti 16 GB, about 3 minutes, peak 1,380 MiB allocated.
* `train_real.py` writes `packed.pt` at its last step (`train_real.py --export <checkpoint> --device cpu` writes it
  from a saved checkpoint). Its logits matched the trainer's evaluation forward exactly (largest difference 0, top-1
  agreement 100%), and exporting the saved checkpoint again on the CPU gave identical tensors. `to_safetensors.py`
  checks that the new file's config, metadata and logits equal the export's, and converting the same export again
  gives the same SHA-256. The published run used another output folder; `--run` does not change the training.
* Training log: [`train_real_6.8M_exact.jsonl`](../benchmarks/results/2026-12-09-audit/train_real_6.8M_exact.jsonl);
  terminal output: [`proof_of_learning_outputs.txt`](../benchmarks/results/2026-12-09-audit/proof_of_learning_outputs.txt).

## Evaluation

Validation loss on the TinyStories validation split (40 batches of 64 × 256 tokens):

| Step | 0 | 500 | 1,000 | 1,500 | 2,000 |
|---|---|---|---|---|---|
| Loss (nats per token) | 9.057 | 2.603 | 2.150 | 1.986 | **1.934** |

On this seed the same model trained with fp32 latent weights and fp32 AdamW (`train.py`, same batches) ended at 1.933.
Over three seeds the packed trainer ended 0.012 nats behind on average and was behind in every pair (paired standard
error 0.008; [results](results.md#packed-trainer-against-fp32-state-2026-12-09)); three pairs do not establish that the two
trainers are equivalent.

## The README sample

The README quotes the beginning of the second of two samples that `scripts/generate.py` wrote on the GPU with its
defaults: prompt "Once", seed 0, temperature 0.8, top-k 50, at most 200 tokens. The model continued with "upon a
time" itself, and the sample ended with an end-of-text token after 190 tokens. The command was meant to pass
`--prompt "Once upon a time" --tokens 120`, but the script that launched it dropped those arguments. On the GPU, the
same settings are:

```bash
python scripts/generate.py tinybittern-tinystories-6.8m.safetensors --prompt Once
```

The GPU and the CPU draw different random numbers, so on the CPU the same command writes a different story, such as:

> Once upon a time, there was a big, strong bird who lived in a tree. The bird was very graceful and everyone loved
> to play.

Checked on the CPU with this file: each of the 190 tokens the sample adds after "Once" is among the model's 50 most
likely next tokens (largest rank 42), as top-k sampling requires. The model's loss on them is 1.31 nats per token,
against 10.2 to 10.3 with the same tokens shuffled (five shuffles). On the GPU, the command above reproduces both
samples of the published run token for token, from this file and from the original export
([output](../benchmarks/results/2026-12-09-audit/example_model_gpu_samples.txt)).

## Limitations

* 8.93M parameters and 32.8M training tokens: stories stay grammatical for a few sentences, then lose track of
  characters and events.
* It knows only the TinyStories vocabulary and style. Text outside it is largely `<unk>` or low in probability.
* One training run with one seed. No evaluation beyond the validation loss, and no safety evaluation.

## Training data

TinyStories ("TinyStories: How Small Can Language Models Be and Still Speak Coherent English?",
arXiv:2305.07759, 2023), from its dataset on the Hugging Face Hub (downloaded by `scripts/prepare_data.py`). Its dataset card says the stories were generated by GPT-3.5
and GPT-4; the TinyStoriesV2-GPT4 files used here are GPT-4 only.

## Citation

To cite TinyBitTern, use [`CITATION.cff`](../CITATION.cff).
