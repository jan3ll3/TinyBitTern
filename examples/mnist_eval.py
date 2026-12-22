"""U3: three numbers and a picture from each MNIST sequence model.

  python examples/mnist_eval.py runs/useful/mnist_t4 runs/useful/mnist_fp

Each of the 10,000 test images is scored on its own: one separator token (the previous example's label
token, which says nothing about this image), then the 784 pixel tokens, then the label.
  accuracy          the most likely token after the 784 pixels (over the whole vocabulary) is the right label
  bits per pixel    -log2 p(pixel | earlier pixels of the same image), averaged over the 7.84M test pixels;
                    pixels are 16 brightness levels, so storing them raw costs 4 bits per pixel
  PNG reference     the same 16-level images as 4-bit grayscale PNG (examples/png.py): one file per image
                    (57 bytes of every file are fixed headers), and all 10,000 as one 2800x2800 sheet
  samples           64 images drawn pixel by pixel from the model (temperature 1, only pixel tokens allowed),
                    saved as runs/useful/mnist_samples_<run>.png, with the label the model itself gives each
  errors            the first 32 test images it labels wrongly, as runs/useful/mnist_errors_<run>.png

Scored in fp32 with gradients off (for a ternary model, the integer arithmetic of the packed model).
Writes runs/useful/mnist_eval.json.
"""
from __future__ import annotations

import argparse
import bz2
import json
import lzma
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import png  # noqa: E402
from algo_eval import load  # noqa: E402
from gpulock import ROOT, gpu_lock  # noqa: E402
from cached import new_cache, step_cached  # noqa: E402

LEVELS, NPIX = 16, 784


def grid(images: np.ndarray, cols: int, scale: int = 3, gap: int = 2) -> np.ndarray:
    """[N, 784] tokens 0..15 -> one 8-bit grayscale sheet."""
    n = len(images)
    rows = math.ceil(n / cols)
    t = 28 * scale
    sheet = np.full((rows * t + (rows + 1) * gap, cols * t + (cols + 1) * gap), 64, dtype=np.uint8)
    for i, im in enumerate(images):
        tile = np.kron(im.reshape(28, 28).astype(np.uint8) * 17, np.ones((scale, scale), dtype=np.uint8))
        r, c = divmod(i, cols)
        y, x = gap + r * (t + gap), gap + c * (t + gap)
        sheet[y:y + t, x:x + t] = tile
    return sheet


def png_reference(test: np.ndarray) -> dict:
    pix = test[:, :NPIX]
    sizes = np.array([len(png.encode(im.reshape(28, 28), 4)) for im in pix])
    sheet = pix.reshape(100, 100, 28, 28).transpose(0, 2, 1, 3).reshape(2800, 2800)
    sheet_bytes = len(png.encode(sheet, 4))
    packed = ((pix[:, 0::2] << 4) | pix[:, 1::2]).astype(np.uint8).tobytes()      # 392 bytes per image
    n = pix.size
    return {
        "raw_bits_per_pixel": 4.0,
        "png_per_image_bytes": float(sizes.mean()),
        "png_per_image_bits_per_pixel": float(8 * sizes.mean() / NPIX),
        "png_per_image_without_headers_bits_per_pixel": float(8 * (sizes.mean() - png.OVERHEAD) / NPIX),
        "png_one_sheet_bytes": sheet_bytes,
        "png_one_sheet_bits_per_pixel": 8 * sheet_bytes / n,
        "xz_all_images_bits_per_pixel": 8 * len(lzma.compress(packed, preset=9 | lzma.PRESET_EXTREME)) / n,
        "bz2_all_images_bits_per_pixel": 8 * len(bz2.compress(packed, 9)) / n,
    }


@torch.no_grad()
def score(model, test: np.ndarray, device="cuda", batch=100):
    seq = torch.from_numpy(test.astype(np.int64)).to(device)
    sep = torch.roll(seq[:, NPIX], 1)
    pix_nats = torch.zeros((), dtype=torch.float64, device=device)
    lab_nats = torch.zeros((), dtype=torch.float64, device=device)
    right, right10, stray, preds = 0, 0, torch.zeros((), dtype=torch.float64, device=device), []
    for i in range(0, len(seq), batch):
        y = seq[i:i + batch]
        x = torch.cat([sep[i:i + batch, None], y[:, :NPIX]], 1)
        logits = model(x)[0].float()
        nll = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").double()
        pix_nats += nll[:, :NPIX].sum()
        lab_nats += nll[:, NPIX].sum()
        last = logits[:, NPIX]
        preds.append(last.argmax(-1))
        right += int((last.argmax(-1) == y[:, NPIX]).sum())
        right10 += int((last[:, LEVELS:LEVELS + 10].argmax(-1) + LEVELS == y[:, NPIX]).sum())
        stray += 1 - logits[:, :NPIX].softmax(-1)[..., :LEVELS].sum(-1).double().mean()   # mass off pixel tokens
    n = len(seq)
    return {"accuracy": right / n, "errors": n - right, "accuracy_among_10_labels": right10 / n,
            "bits_per_pixel": pix_nats.item() / math.log(2) / (n * NPIX),
            "bytes_per_image": pix_nats.item() / math.log(2) / 8 / n,
            "label_bits": lab_nats.item() / math.log(2) / n,
            "prob_mass_on_non_pixel_tokens": stray.item() / math.ceil(n / batch)}, torch.cat(preds).cpu().numpy()


@torch.no_grad()
def sample(model, n=64, seed=0, device="cuda"):
    """Returns (images [n, 784], the label the model gives each, max |logit| gap to a full forward pass)."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = (LEVELS + torch.arange(n, device=device) % 10)[:, None]          # separator: any label token
    cache = new_cache(model)
    for t in range(NPIX):
        p = step_cached(model, x[:, -1], t, cache)[:, :LEVELS].float().softmax(-1)
        x = torch.cat([x, torch.multinomial(p, 1, generator=g)], 1)
    last = step_cached(model, x[:, -1], NPIX, cache).float()
    gap = (last - model(x)[0][:, -1].float()).abs().max().item()         # check the cache against the plain model
    said = last[:, LEVELS:LEVELS + 10].argmax(-1)
    return x[:, 1:].cpu().numpy(), said.cpu().tolist(), gap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data_mnist")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--out", default="runs/useful/mnist_eval.json")
    args = ap.parse_args()
    test = np.fromfile(ROOT / args.data / "test.bin", dtype=np.uint16).reshape(-1, NPIX + 1)
    res = {"test_images": len(test), "reference": png_reference(test), "models": {}}
    for k, v in res["reference"].items():
        print(f"  {k:48} {v:,.3f}")
    out_dir = ROOT / "runs" / "useful"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mnist_real.png").write_bytes(png.encode(grid(test[:64, :NPIX], 8)))
    with gpu_lock("mnist_eval"):
        for run in args.runs:
            model, cfg, ck = load(Path(run) / args.ckpt)
            t0 = time.time()
            r, pred = score(model, test)
            r.update(quant=cfg.quant, act_bits=cfg.act_bits, step=ck["step"], val_loss_nats=ck["val_loss"])
            imgs, said, gap = sample(model)
            name = Path(run).name
            (out_dir / f"mnist_samples_{name}.png").write_bytes(png.encode(grid(imgs, 8)))
            r["sample_labels_by_the_model"] = said
            r["sampler_vs_full_forward_max_logit_gap"] = gap
            bad = np.nonzero(pred != test[:, NPIX])[0]
            (out_dir / f"mnist_errors_{name}.png").write_bytes(png.encode(grid(test[bad[:32], :NPIX], 8)))
            r["first_errors_true_to_predicted"] = [
                f"{int(test[i, NPIX]) - LEVELS}->{int(pred[i]) - LEVELS if LEVELS <= pred[i] < LEVELS + 10 else '?'}"
                for i in bad[:32]]
            res["models"][name] = r
            print(f"{name:12} ({cfg.quant}, A{cfg.act_bits}) step {ck['step']}: accuracy {100 * r['accuracy']:.2f}% "
                  f"({r['errors']} errors), {r['bits_per_pixel']:.4f} bits/pixel = {r['bytes_per_image']:.1f} "
                  f"bytes/image, label {r['label_bits']:.4f} bits; samples labelled {said[:16]}...  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        res["models"] = {**json.load(open(out)).get("models", {}), **res["models"]}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
