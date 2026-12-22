"""U2: exact-match accuracy of the whole answer, greedy decoding, on the held-out questions.

  python examples/algo_eval.py runs/useful/algo_add_t4 runs/useful/algo_add_fp ...

For each run directory: load last.pt (the final step; no checkpoint is chosen by looking at any data), read
the task from the checkpoint's meta, feed each question after one newline token, take the most likely token
until the model writes a newline. An answer counts only if every token and the final newline are right.
With --context N the question instead follows N tokens of other solved examples, as in a training window.
Runs in fp32 with gradients off, which for a ternary model is the same integer arithmetic as the packed
model. Writes <run>/exact.json and prints one line per run.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from gpulock import ROOT, gpu_lock  # noqa: E402
from tbt import Config, TernaryLM  # noqa: E402


def load(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=True)     # train.py checkpoints need no pickle
    cfg = Config.from_dict(ck["cfg"])
    model = TernaryLM(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck


@torch.no_grad()
def exact_match(model, examples, stoi, sep, device="cuda", batch=500, prefixes=None):
    """examples: list of (prompt, answer). Returns a list of booleans, in order.
    prefixes: optional list of equal-length id lists, each ending in the newline token, put before the
    question instead of a single newline (see --context)."""
    groups = defaultdict(list)
    for i, (q, _) in enumerate(examples):
        groups[len(q)].append(i)
    ok = [False] * len(examples)
    for _, idx in groups.items():
        for s in range(0, len(idx), batch):
            part = idx[s:s + batch]
            x = torch.tensor([(prefixes[i] if prefixes else [sep]) + [stoi[c] for c in examples[i][0]]
                              for i in part], device=device)
            want = [[stoi[c] for c in examples[i][1]] + [sep] for i in part]
            steps = max(map(len, want))
            start = x.shape[1]
            for _ in range(steps):
                nxt = model(x)[0][:, -1].float().argmax(-1, keepdim=True)
                x = torch.cat([x, nxt], 1)
            got = x[:, start:].tolist()
            for i, g, w in zip(part, got, want):
                ok[i] = g[:len(w)] == w
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--context", type=int, default=0,
                    help="put this many tokens of the validation stream (other solved examples, ending at an "
                         "example boundary, as in a training window) before each question; writes exact_ctx.json")
    args = ap.parse_args()
    with gpu_lock("algo_eval"):
        for run in args.runs:
            model, cfg, ck = load(Path(run) / args.ckpt)
            meta = ck["meta"]
            stoi = {c: i for i, c in enumerate(meta["chars"])}
            rows = [json.loads(line) for line in open(ROOT / f"data_algo_{meta['task']}" / "test.jsonl")]
            prefixes = None
            if args.context:
                val = np.fromfile(ROOT / f"data_algo_{meta['task']}" / "val.bin", dtype=np.uint16)
                ends = np.nonzero(val == meta["eot"])[0] + 1
                ends = ends[ends >= args.context]
                pick = np.random.default_rng(0).choice(ends, len(rows))
                prefixes = [val[e - args.context:e].tolist() for e in pick]
            ok = exact_match(model, [(r["prompt"], r["answer"]) for r in rows], stoi, meta["eot"], prefixes=prefixes)
            res = {"run": str(run), "task": meta["task"], "quant": cfg.quant, "act_bits": cfg.act_bits,
                   "step": ck["step"], "val_loss": ck["val_loss"]}
            for split in ("test", "long"):
                hit = [o for o, r in zip(ok, rows) if r["split"] == split]
                res[split] = {"n": len(hit), "correct": sum(hit), "acc": sum(hit) / len(hit)}
            by_len = defaultdict(lambda: [0, 0])       # question length -> [right, total]
            for o, r in zip(ok, rows):
                by_len[len(r["prompt"])][0] += o
                by_len[len(r["prompt"])][1] += 1
            res["by_question_length"] = {str(k): v for k, v in sorted(by_len.items())}
            res["wrong_examples"] = [r["prompt"] for o, r in zip(ok, rows) if not o and r["split"] == "test"][:10]
            res["context_tokens"] = args.context
            json.dump(res, open(Path(run) / ("exact_ctx.json" if args.context else "exact.json"), "w"), indent=1)
            print(f"{Path(run).name:24} {meta['task']:9} {cfg.quant:7} A{cfg.act_bits:<2}  "
                  f"test {res['test']['correct']}/{res['test']['n']} = {100 * res['test']['acc']:.2f}%   "
                  f"long {res['long']['correct']}/{res['long']['n']} = {100 * res['long']['acc']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
