"""U2: exact-computation mini tasks as token streams in the project's data format. No download.

  python examples/algo_data.py            # writes data_algo_add, _sort, _reverse, _brackets, _addr

Each task directory gets train.bin and val.bin (uint16 ids, examples back to back, each ended by a newline
token), meta.json, and test.jsonl: 2,000 held-out examples drawn like the training ones ("test") and 1,000
that are longer than anything trained ("long"). A training or validation example whose question equals a
test question is thrown away, so no test question is ever seen in training.

One line per example, question up to and including the marker, then the answer:
  add       123+4567=0964        answer = digits of the sum, least-significant first. Operands 1..10 digits
                                 (long: the longer operand has 11 or 12). A quarter of the examples have a
                                 run of digit pairs that sum to 9, so long carry chains are trained and tested.
  addr      321+7654=0964        the same sums with all three numbers least-significant digit first, so
                                 the digits to be added sit at one fixed distance for the whole example
  sort      31,07,31,90>07,31,31,90   2..10 two-digit numbers (long: 11..14), repeats allowed
  reverse   hello>olleh          4..24 random lower-case letters (long: 25..32)
  brackets  ([]{(>)})            a bracket prefix of 8..40 symbols (long: 41..60), three bracket kinds,
                                 nesting at most 12; the answer closes everything still open, and is
                                 empty when nothing is open
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHARS = "0123456789+=,>\n()[]{}abcdefghijklmnopqrstuvwxyz"
STOI = {c: i for i, c in enumerate(CHARS)}
SEP = "\n"


def _digits(rng, n):
    """n random digits, least-significant first, no leading zero unless n == 1."""
    d = [rng.randrange(10) for _ in range(n)]
    if n > 1 and d[-1] == 0:
        d[-1] = rng.randrange(1, 10)
    return d


def gen_add(rng, long):
    if long:
        la, lb = rng.choice((11, 12)), rng.randint(1, 12)
        if rng.random() < 0.5:
            la, lb = lb, la
    else:
        la, lb = rng.randint(1, 10), rng.randint(1, 10)
    a, b = _digits(rng, la), _digits(rng, lb)
    if rng.random() < 0.25:                      # a run of pairs that sum to 9: any carry entering it travels
        m = min(la, lb)
        s = rng.randrange(m)
        e = rng.randint(s + 1, m)
        for i in range(s, e):
            b[i] = 9 - a[i]
        if lb > 1 and b[-1] == 0:
            b[-1] = rng.randrange(1, 10)
    sa, sb = "".join(map(str, a[::-1])), "".join(map(str, b[::-1]))
    return f"{sa}+{sb}=", str(int(sa) + int(sb))[::-1]


def gen_addr(rng, long):
    q, ans = gen_add(rng, long)
    sa, sb = q[:-1].split("+")
    return f"{sa[::-1]}+{sb[::-1]}=", ans


def gen_sort(rng, long):
    k = rng.randint(11, 14) if long else rng.randint(2, 10)
    xs = [rng.randrange(100) for _ in range(k)]
    return ",".join(f"{x:02d}" for x in xs) + ">", ",".join(f"{x:02d}" for x in sorted(xs))


def gen_reverse(rng, long):
    n = rng.randint(25, 32) if long else rng.randint(4, 24)
    s = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n))
    return s + ">", s[::-1]


_OPEN, _CLOSE, _MAXDEPTH = "([{", ")]}", 12


def gen_brackets(rng, long):
    n = rng.randint(41, 60) if long else rng.randint(8, 40)
    out, stack = [], []
    for _ in range(n):
        if not stack or (len(stack) < _MAXDEPTH and rng.random() < 0.5):
            k = rng.randrange(3)
            stack.append(k)
            out.append(_OPEN[k])
        else:
            out.append(_CLOSE[stack.pop()])
    return "".join(out) + ">", "".join(_CLOSE[k] for k in reversed(stack))


TASKS = {"add": gen_add, "sort": gen_sort, "reverse": gen_reverse, "brackets": gen_brackets, "addr": gen_addr}


def encode(text: str) -> np.ndarray:
    lut = np.zeros(256, dtype=np.uint16)
    for c, i in STOI.items():
        lut[ord(c)] = i
    return lut[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]


def stream(gen, rng, n_tokens, held):
    parts, total, n, dropped = [], 0, 0, 0
    while total < n_tokens:
        q, a = gen(rng, False)
        if q in held:
            dropped += 1
            continue
        parts.append(q + a + SEP)
        total += len(q) + len(a) + 1
        n += 1
    return "".join(parts), n, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--train_tokens", type=int, default=20_000_000)
    ap.add_argument("--val_tokens", type=int, default=200_000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--n_long", type=int, default=1000)
    args = ap.parse_args()
    for task in args.tasks.split(","):
        gen, ti = TASKS[task], list(TASKS).index(task)      # seeds depend on the task only
        out = ROOT / f"data_algo_{task}"
        out.mkdir(exist_ok=True)
        rng = random.Random(1000 + ti)
        test, long = {}, {}
        while len(test) < args.n_test:
            q, a = gen(rng, False)
            test[q] = a
        while len(long) < args.n_long:
            q, a = gen(rng, True)
            long[q] = a
        held = set(test) | set(long)
        with open(out / "test.jsonl", "w") as f:
            for split, d in (("test", test), ("long", long)):
                for q, a in d.items():
                    f.write(json.dumps({"split": split, "prompt": q, "answer": a}) + "\n")
        meta = {"tokenizer": "char", "chars": CHARS, "vocab_size": len(CHARS), "eot": STOI[SEP], "task": task}
        for split, n_tok, seed in (("val", args.val_tokens, 2000 + ti), ("train", args.train_tokens, 3000 + ti)):
            text, n, dropped = stream(gen, random.Random(seed), n_tok, held)
            ids = encode(text)
            ids.tofile(out / f"{split}.bin")
            meta[f"{split}_tokens"], meta[f"{split}_examples"] = int(len(ids)), n
            meta[f"{split}_dropped_as_test"] = dropped
            if split == "train":
                meta["train_unique_questions"] = len({line.split(">")[0].split("=")[0]
                                                     for line in text.split(SEP)[:-1]})   # text ends with SEP
        json.dump(meta, open(out / "meta.json", "w"), indent=2)
        print(f"{task}: train {meta['train_tokens']:,} tokens / {meta['train_examples']:,} examples "
              f"({meta['train_dropped_as_test']} dropped as test), val {meta['val_tokens']:,}, "
              f"test {len(test)} + long {len(long)} -> {out}")
        q, a = next(iter(test.items()))
        print(f"   e.g. {q}{a}")


if __name__ == "__main__":
    main()
