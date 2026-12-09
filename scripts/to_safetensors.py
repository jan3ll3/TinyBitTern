"""Convert a packed export (packed.pt) to one .safetensors file for distribution, and check it.

  python to_safetensors.py runs/lm/packed.pt tinybittern-model.safetensors

The small-vocabulary table named in the export's metadata (a path relative to the repository root,
such as data_ts8k/new2old.npy) is stored in the file, so it loads without the dataset folder. The new file
is loaded back on the CPU: its config, metadata and vocabulary table must equal the export's, and its logits must
be identical. Converting the same export again gives the same bytes.
"""
import argparse
import hashlib
import os

import numpy as np
import torch

from tbt import load_packed, save_packed_safetensors


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("packed", help="a packed.pt written by train_real.py --export or export.py")
    ap.add_argument("out", help="the .safetensors file to write")
    ap.add_argument("--remap", default=None, help="small-vocabulary table (default: the path in the export's metadata)")
    args = ap.parse_args()
    if not args.out.endswith(".safetensors"):
        ap.error("the output name must end in .safetensors")

    ck = torch.load(args.packed, map_location="cpu", weights_only=True)
    meta = ck.get("meta") or {}
    remap = args.remap or meta.get("remap")
    if remap and not os.path.exists(remap):
        ap.error(f"vocabulary table {remap} not found (paths in the export are relative to the repository root; "
                 "run from there or pass --remap)")
    new2old = np.load(remap) if remap else None
    save_packed_safetensors(ck, args.out, new2old=new2old)

    a, cfg, meta_a = load_packed(args.packed)
    b, cfg_b, meta_b = load_packed(args.out)
    assert cfg_b == cfg, "the stored config differs"
    if new2old is not None:
        assert meta_b.pop("new2old") == new2old.tolist(), "the stored vocabulary table differs"
    meta_a.pop("remap", None)
    assert meta_b == meta_a, "the stored metadata differs"
    x = torch.randint(0, cfg.vocab_size, (4, min(256, cfg.seq_len)), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        diff = (a(x)[0] - b(x)[0]).abs().max().item()
    assert diff == 0, f"logits differ from the packed export by up to {diff:.3e}"
    digest = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 2 ** 20:.2f} MiB); config, metadata and logits "
          f"identical to {args.packed}")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
