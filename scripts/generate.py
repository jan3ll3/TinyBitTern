"""Sample text from a packed 2-bit model (or a training checkpoint).

  python generate.py tinybittern-tinystories-6.8m.safetensors --prompt "Once upon a time"
  python generate.py runs/w158a8/packed.pt --device cpu
"""
import argparse
import sys

import torch

from tbt import Config, TernaryLM, load_packed


def load(path, device):
    if str(path).endswith(".safetensors"):
        return load_packed(path, device)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if str(ck.get("format", "")).startswith("tbt-packed2"):
        return load_packed(path, device)
    if "model" not in ck:
        raise SystemExit(f"{path}: not a packed export or a train.py checkpoint "
                         "(for a train_real.py checkpoint, run train_real.py --export first)")
    cfg = Config.from_dict(ck["cfg"])
    model = TernaryLM(cfg)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    return model.to(device).eval(), cfg, ck.get("meta") or {}


def remap_decoder(decode, new2old, unk):
    """Decoder for a small-vocabulary copy (shrink_vocab.py): ids are mapped back to GPT-2 ids and every run between
    two <unk> is decoded at once. GPT-2's byte-level tokens can split one character over several ids (a curly
    apostrophe, an emoji), which decoded one id at a time would come out as replacement characters."""
    def dec(ids):
        out, run = [], []
        for i in ids:
            if i == unk:
                if run:
                    out.append(decode(run))
                    run = []
                out.append("<unk>")
            else:
                run.append(int(new2old[i]))
        if run:
            out.append(decode(run))
        return "".join(out)
    return dec


def main():
    sys.stdout.reconfigure(errors="replace")      # consoles that cannot print every character
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--loop_iters", type=int, default=None,
                    help="a looped model: run its core this many times instead of the trained number")
    args = ap.parse_args()

    model, cfg, meta = load(args.model, args.device)
    if args.loop_iters is not None:
        model.cfg.loop_iters = args.loop_iters               # the forward pass reads the order from the config
    if meta.get("tokenizer", "gpt2") == "byte":
        enc, dec, eot = (lambda s: list(s.encode()), lambda t: bytes(t).decode("utf-8", "replace"), 0)
    else:
        import tiktoken
        tk = tiktoken.get_encoding("gpt2")
        enc, dec, eot = tk.encode_ordinary, tk.decode, tk.eot_token
        if meta.get("tokenizer") == "gpt2_remap":  # small-vocab copy made by shrink_vocab.py
            import numpy as np
            # stored in a .safetensors file; for a packed.pt, a path relative to the repository root
            new2old = meta["new2old"] if "new2old" in meta else np.load(meta["remap"])
            old2new = {int(o): n for n, o in enumerate(new2old) if o >= 0}
            unk = meta["unk"]
            enc = (lambda e: lambda s: [old2new.get(t, unk) for t in e(s)])(tk.encode_ordinary)
            dec = remap_decoder(tk.decode, new2old, unk)
            eot = meta["eot"]

    torch.manual_seed(args.seed)
    for s in range(args.samples):
        idx = torch.tensor([enc(args.prompt)], device=args.device)
        with torch.no_grad():
            for _ in range(args.tokens):
                logits, _ = model(idx[:, -cfg.seq_len:])
                logits = logits[:, -1].float() / args.temperature
                v, _ = torch.topk(logits, args.top_k)
                logits[logits < v[:, -1:]] = -float("inf")
                nxt = torch.multinomial(torch.softmax(logits, -1), 1)
                if nxt.item() == eot:
                    break
                idx = torch.cat([idx, nxt], 1)
        print(f"--- sample {s + 1} ---\n{dec(idx[0].tolist())}\n")


if __name__ == "__main__":
    main()
