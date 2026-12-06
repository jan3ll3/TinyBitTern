"""Tokenize a corpus into uint16 train.bin / val.bin memmaps.

  python prepare_data.py                       # TinyStories validation file only (~20 MB, quick)
  python prepare_data.py --full                # full TinyStoriesV2-GPT4 train file (~2.2 GB)
  python prepare_data.py --text my_corpus.txt  # your own text; docs split on blank lines

Tokenizer: GPT-2 BPE via tiktoken (vocab 50257), or --tokenizer byte (vocab 256).
"""
import argparse
import json
import os

import numpy as np


def get_tokenizer(name):
    """Returns (encode, batch_encode or None, vocab_size, eot_id)."""
    if name == "byte":
        return (lambda s: list(s.encode("utf-8"))), None, 256, 0
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    return enc.encode_ordinary, enc.encode_ordinary_batch, enc.n_vocab, enc.eot_token


def iter_docs(path, sep):
    buf = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip() == sep or (sep == "" and not line.strip()):
                if buf:
                    yield "".join(buf).strip()
                    buf = []
            else:
                buf.append(line)
    if buf:
        yield "".join(buf).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="local UTF-8 text file (docs separated by blank lines)")
    ap.add_argument("--full", action="store_true", help="download the full TinyStoriesV2 train split")
    ap.add_argument("--tokenizer", default="gpt2", choices=["gpt2", "byte"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--max_docs", type=int, default=0)
    args = ap.parse_args()

    if args.text:
        files, sep = [args.text], ""
    else:
        from huggingface_hub import hf_hub_download
        name = "TinyStoriesV2-GPT4-train.txt" if args.full else "TinyStoriesV2-GPT4-valid.txt"
        files = [hf_hub_download("roneneldan/TinyStories", name, repo_type="dataset")]
        sep = "<|endoftext|>"

    encode, batch_encode, vocab, eot = get_tokenizer(args.tokenizer)
    os.makedirs(args.out, exist_ok=True)
    docs = [d for f in files for d in iter_docs(f, sep) if d]
    if args.max_docs:
        docs = docs[: args.max_docs]
    rng = np.random.default_rng(0)
    rng.shuffle(docs)
    n_val = max(1, int(len(docs) * args.val_frac))
    splits = {"val": docs[:n_val], "train": docs[n_val:]}

    meta = {"tokenizer": args.tokenizer, "vocab_size": vocab, "eot": eot}
    for split, ds in splits.items():
        path = os.path.join(args.out, f"{split}.bin")
        total = 0
        with open(path, "wb") as f:
            for start in range(0, len(ds), 20000):
                batch = ds[start: start + 20000]
                if batch_encode:
                    toks = batch_encode(batch, num_threads=8)
                else:
                    toks = [encode(d) for d in batch]
                chunk = []
                for t in toks:
                    chunk.extend(t)
                    chunk.append(eot)
                np.asarray(chunk, dtype=np.uint16).tofile(f)
                total += len(chunk)
        meta[f"{split}_tokens"] = total
        print(f"{split}: {len(ds):,} docs, {total:,} tokens -> {path}")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
