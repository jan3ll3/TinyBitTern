"""U1 data: enwik8 as bytes, the standard split (first 90 MB train, next 5 MB validation, last 5 MB test).

Run with -I from the repo root, the download path as an argument (the zip is untrusted data: it is only
parsed; nothing in it is executed and nothing is extracted to disk under its own name):

  python -I examples/enwik8_prep.py downloads/enwik8/enwik8.zip data_enwik8

Standard library and numpy only.
"""
import json
import os
import sys
import zipfile

import numpy as np

SIZE = 100_000_000


def main():
    zpath, out = sys.argv[1], sys.argv[2]
    print(f"{zpath}: {os.path.getsize(zpath):,} bytes")
    with zipfile.ZipFile(zpath) as z:
        infos = z.infolist()
        print("members:", [(i.filename, i.file_size) for i in infos])
        assert len(infos) == 1 and infos[0].filename == "enwik8", "expected exactly one member named enwik8"
        assert infos[0].file_size == SIZE, f"declared size {infos[0].file_size}, expected {SIZE}"
        with z.open(infos[0]) as f:
            raw = f.read(SIZE + 1)          # never reads more than one byte past the expected size
    assert len(raw) == SIZE, f"unzipped to {len(raw)} bytes, expected exactly {SIZE}"
    print(f"unzipped size: {len(raw):,} bytes (exactly 100,000,000: ok)")
    data = np.frombuffer(raw, dtype=np.uint8)
    os.makedirs(out, exist_ok=True)
    splits = {"train": data[:90_000_000], "val": data[90_000_000:95_000_000], "test": data[95_000_000:]}
    meta = {"tokenizer": "byte", "vocab_size": 256, "eot": 0, "source": "enwik8",
            "split": "bytes 0-90M train, 90M-95M val, 95M-100M test"}
    for name, part in splits.items():
        part.astype(np.uint16).tofile(os.path.join(out, f"{name}.bin"))
        meta[f"{name}_tokens"] = int(len(part))
        print(f"{name}: {len(part):,} bytes, {len(np.unique(part))} distinct byte values")
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("first 80 bytes:", bytes(raw[:80]))


if __name__ == "__main__":
    main()
