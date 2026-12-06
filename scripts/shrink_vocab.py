"""Make a small-vocabulary copy of a GPT-2-tokenized dataset by keeping the K-1 most frequent
train ids and mapping every other id to one <unk> id (K-1). No retokenization.

TinyStories uses ~28k of GPT-2's 50k ids and 3.7k cover 99% of the text, so K=8192 loses ~0.1%
of tokens to <unk>. Losses are not comparable with full-vocab runs; comparisons within the small
vocab are. Used for fast proxy experiments (cheap LM head).

  python shrink_vocab.py --src data_ts --dst data_ts8k --vocab 8192
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_ts")
    ap.add_argument("--dst", default="data_ts8k")
    ap.add_argument("--vocab", type=int, default=8192)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.src, "meta.json")))
    assert meta["tokenizer"] == "gpt2", "expects a GPT-2-tokenized source"
    train = np.memmap(os.path.join(args.src, "train.bin"), dtype=np.uint16, mode="r")
    counts = np.zeros(meta["vocab_size"], dtype=np.int64)
    chunk = 1 << 26
    for i in range(0, len(train), chunk):
        counts += np.bincount(train[i:i + chunk], minlength=len(counts))

    k = args.vocab
    order = np.argsort(-counts, kind="stable")
    keep = order[:k - 1]
    if meta["eot"] not in keep:
        keep[-1] = meta["eot"]
    unk = k - 1
    old2new = np.full(len(counts), unk, dtype=np.uint16)
    old2new[keep] = np.arange(k - 1, dtype=np.uint16)
    new2old = np.concatenate([keep, [-1]]).astype(np.int64)  # -1 = <unk>
    covered = counts[keep].sum() / counts.sum()

    os.makedirs(args.dst, exist_ok=True)
    for split in ("train", "val"):
        src = np.memmap(os.path.join(args.src, f"{split}.bin"), dtype=np.uint16, mode="r")
        dst = np.memmap(os.path.join(args.dst, f"{split}.bin"), dtype=np.uint16, mode="w+", shape=src.shape)
        for i in range(0, len(src), chunk):
            dst[i:i + chunk] = old2new[src[i:i + chunk]]
        dst.flush()
        unk_frac = float((dst == unk).mean())
        print(f"{split}: {len(src):,} tokens, <unk> {unk_frac:.4%}")
    np.save(os.path.join(args.dst, "new2old.npy"), new2old)
    json.dump({**meta, "tokenizer": "gpt2_remap", "vocab_size": k, "eot": int(old2new[meta["eot"]]),
               "unk": unk, "remap": os.path.join(args.dst, "new2old.npy").replace(os.sep, "/"), "source": args.src, "train_coverage": float(covered)},
              open(os.path.join(args.dst, "meta.json"), "w"), indent=2)
    print(f"kept {k - 1} ids covering {covered:.4%} of train tokens -> {args.dst}")


if __name__ == "__main__":
    main()
