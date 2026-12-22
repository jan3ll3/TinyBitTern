"""Export a trained checkpoint to a truly packed 2-bit model and verify it.

  python export.py runs/w158a8/best.pt            # writes runs/w158a8/packed.pt

Checks that the packed model reproduces the training-time (QAT) model's logits,
then reports storage: 2-bit ternary payload vs what fp16 / int4 would need.
"""
import argparse
import os

import torch

from tbt import Config, TernaryLM, build_packed


def mb(n_bytes):
    return n_bytes / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda", help="where the verify forward passes run")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "packed.pt")
    dev = args.device

    # The device holds at most one full-precision copy of the model, the QAT reference during its forward pass.
    # The checkpoint stays on the CPU, and the packed model reaches the device as 2-bit codes.
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)    # a train.py checkpoint: no pickled code
    cfg = Config.from_dict(ck["cfg"])

    def from_checkpoint():
        m = TernaryLM(cfg)
        m.load_state_dict(ck["model"], assign=True)     # the checkpoint's tensors themselves: no second CPU copy
        return m

    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randint(0, cfg.vocab_size, (4, min(256, cfg.seq_len)), device=dev, generator=g)

    packed = from_checkpoint().to_packed().to(dev).eval()     # packed on the CPU, then moved: codes only
    with torch.no_grad():
        b, _ = packed(x)

    # -- sizes -----------------------------------------------------------------
    sd = {k: v for k, v in packed.state_dict().items()}
    packed_bytes = sum(v.numel() for k, v in sd.items() if k.endswith(".packed"))
    n_tern = sum(m.in_features * m.out_features for m in packed.bitlinears())
    fp_rest = sum(v.numel() * v.element_size() for k, v in sd.items() if not k.endswith(".packed"))
    emb = packed.embed.weight.numel()
    print(f"ternary weights: {n_tern / 1e6:.2f}M params")
    print(f"  packed 2-bit : {mb(packed_bytes):8.2f} MB  ({packed_bytes * 8 / n_tern:.3f} bits/weight)")
    print(f"  as int4      : {mb(n_tern / 2):8.2f} MB")
    print(f"  as fp16      : {mb(n_tern * 2):8.2f} MB  ({n_tern * 2 / packed_bytes:.1f}x larger)")
    print(f"full-precision rest (embeddings {emb / 1e6:.2f}M, norms, scales): {mb(fp_rest):.2f} MB fp32"
          f" / {mb(fp_rest / 2):.2f} MB if stored fp16")

    # ternary part stays packed uint8; embedding/head goes to fp16; norm gains and scales stay
    # fp32 (tiny, and A4 rounding amplifies their fp16 error into flipped predictions)
    sd = {k: (v.half() if v.is_floating_point() and v.dim() >= 2 else v).cpu() for k, v in sd.items()}
    del packed
    tmp = out + ".tmp"                                  # written whole, then moved: a failed write keeps the old file
    torch.save({"cfg": cfg.to_dict(), "model": sd, "meta": ck.get("meta"), "format": "tbt-packed2-v1"}, tmp)
    os.replace(tmp, out)
    del sd
    print(f"wrote {out}  ({mb(os.path.getsize(out)):.2f} MB on disk; latent fp ckpt was "
          f"{mb(os.path.getsize(args.ckpt)):.2f} MB)")

    # -- verify: packed (integer-exact) vs QAT forward in fp32 -----------------
    qat = from_checkpoint().to(dev).eval()
    del ck                                              # qat holds the device copy; the CPU copy is no longer needed
    with torch.no_grad():
        a, _ = qat(x)
    del qat
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    diff = (a - b).abs().max().item()
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"verify: max |logit diff| = {diff:.2e}, top-1 agreement = {agree * 100:.2f}%")

    # sanity: reload from disk into a model built directly in packed form
    ck2 = torch.load(out, map_location="cpu", weights_only=True)
    m2 = build_packed(Config.from_dict(ck2["cfg"]), {k: v.float() if v.is_floating_point() else v
                                             for k, v in ck2["model"].items()}).to(dev).eval()
    del ck2
    with torch.no_grad():
        c, _ = m2(x)
    print(f"reload check: top-1 agreement with QAT = "
          f"{(a.argmax(-1) == c.argmax(-1)).float().mean().item() * 100:.2f}% (fp16 embeddings)")


if __name__ == "__main__":
    main()
