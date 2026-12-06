"""U3 data: MNIST as a token sequence. 784 pixel tokens (row by row, brightness cut to 16 levels: value // 16)
followed by one label token (16 + digit). 785 tokens per example, vocabulary 26.

Run with -I from the repo root, the download folder as an argument (the files are untrusted data: parsed only):

  python -I examples/mnist_prep.py downloads/mnist data_mnist

train.bin = the first 55,000 training images, val.bin = the last 5,000 training images, test.bin = the
10,000 test images. Standard library and numpy only.
"""
import gzip
import json
import os
import struct
import sys

import numpy as np

LEVELS = 16
EXPECT = {"train-images-idx3-ubyte.gz": 9912422, "train-labels-idx1-ubyte.gz": 28881,
          "t10k-images-idx3-ubyte.gz": 1648877, "t10k-labels-idx1-ubyte.gz": 4542}


def read_gz(path, limit):
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)             # never inflates more than one byte past the expected size
    assert len(raw) == limit, f"{path}: inflated to {len(raw)} bytes, expected {limit}"
    return raw


def images(path, n):
    raw = read_gz(path, 16 + n * 784)
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    assert (magic, count, rows, cols) == (2051, n, 28, 28), (magic, count, rows, cols)
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, 784)


def labels(path, n):
    raw = read_gz(path, 8 + n)
    magic, count = struct.unpack(">II", raw[:8])
    assert (magic, count) == (2049, n), (magic, count)
    lab = np.frombuffer(raw, dtype=np.uint8, offset=8)
    assert lab.max() <= 9
    return lab


def tokens(img, lab):
    seq = np.empty((len(img), 785), dtype=np.uint16)
    seq[:, :784] = img // (256 // LEVELS)
    seq[:, 784] = LEVELS + lab
    return seq


def main():
    src, out = sys.argv[1], sys.argv[2]
    for name, size in EXPECT.items():
        got = os.path.getsize(os.path.join(src, name))
        print(f"{name}: {got:,} bytes" + ("" if got == size else f"  (expected {size:,})"))
        assert got == size, name
    tr = tokens(images(os.path.join(src, "train-images-idx3-ubyte.gz"), 60000),
                labels(os.path.join(src, "train-labels-idx1-ubyte.gz"), 60000))
    te = tokens(images(os.path.join(src, "t10k-images-idx3-ubyte.gz"), 10000),
                labels(os.path.join(src, "t10k-labels-idx1-ubyte.gz"), 10000))
    os.makedirs(out, exist_ok=True)
    splits = {"train": tr[:55000], "val": tr[55000:], "test": te}
    meta = {"tokenizer": "mnist16", "vocab_size": LEVELS + 10, "eot": 0, "levels": LEVELS, "example_len": 785,
            "format": "784 pixel tokens (value // 16), then label token 16 + digit"}
    for name, part in splits.items():
        part.tofile(os.path.join(out, f"{name}.bin"))
        meta[f"{name}_tokens"], meta[f"{name}_examples"] = int(part.size), int(len(part))
        print(f"{name}: {len(part):,} examples, label counts {np.bincount(part[:, 784] - LEVELS, minlength=10).tolist()}")
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    art = " .:-=+*#%@"
    print("first test image, label", int(te[0, 784]) - LEVELS)
    for r in range(0, 28, 2):
        print("".join(art[min(9, int(v) * 10 // LEVELS)] for v in te[0, r * 28:(r + 1) * 28]))


if __name__ == "__main__":
    main()
