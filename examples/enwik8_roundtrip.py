"""U1: a real compress / decompress round trip with the packed ternary model, and decoding speed on one CPU core.

  python examples/enwik8_roundtrip.py runs/useful/enwik8_proxy_t4/packed.pt            # CPU only
  python examples/enwik8_roundtrip.py runs/useful/enwik8_proxy_t4/packed.pt --gpu      # + GPU encoder

The model is the file export.py writes (2-bit weights, fp16 embeddings): the thing a contest would charge for.
The data is the first --bytes of the enwik8 test split. The coder is examples/rangecoder.py; probabilities
become integer counts summing to 65,536 (floor(p * 65280) + 1 per byte value, remainder to the most likely).

  1  CPU, one thread, encoder and decoder both stepping one byte at a time (examples/cached.py): the decoder
     has only the coded bytes and the model. Reports decode(encode(data)) == data, coded size against the
     ideal -log2 p total, and bytes per second, which is the speed a contest would see from this code path.
  2  The same count tables computed another way, as an encoder free to batch would: full forward passes over
     overlapping windows, on the CPU and (with --gpu) on the GPU. For each: how many count tables differ
     from the decoder's, and the first byte a real decode of that encoder's output gets wrong.
  3  With --gpu: the byte-at-a-time procedure itself on the GPU for the first --gpu_seq bytes, which
     separates "another device" from "another order of operations".

The CPU parts use one thread and pause (uncounted) whenever another process holds the GPU lock, so they do
not disturb its timing run. Nothing is fixed if a mismatch shows up: where it breaks is the result. Writes runs/useful/enwik8_roundtrip.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import rangecoder as rc  # noqa: E402
from cached import StreamPredictor  # noqa: E402
from gpulock import ROOT, gpu_lock, wait_while_locked  # noqa: E402
from tbt import Config, build_packed  # noqa: E402
from tbt.quant import PackedBitLinear, act_quant, apply_hadamard, unpack_ternary  # noqa: E402


class Unpacked(nn.Module):
    """A PackedBitLinear whose 2-bit weights are expanded to {-1, 0, 1} once at load instead of on every
    call. Same arithmetic, same results; only the repeated unpacking is gone."""

    def __init__(self, m: PackedBitLinear):
        super().__init__()
        self.norm, self.act_bits, self.use_hadamard = m.norm, m.act_bits, m.use_hadamard
        self.register_buffer("w", unpack_ternary(m.packed, m.in_features, dtype=torch.float32))
        self.register_buffer("w_scale", m.w_scale.clone())
        self.register_buffer("bias", m.bias)                 # a buffer, so model.to(device) moves it
        if m.use_hadamard:
            self.register_buffer("h", m.h)

    def forward(self, x):
        dtype = x.dtype
        x = self.norm(x).float()
        if self.use_hadamard:
            x = apply_hadamard(x, self.h)
        xq, xs = act_quant(x, self.act_bits) if self.act_bits < 16 else (x, torch.ones_like(x[..., :1]))
        y = F.linear(xq, self.w) * (xs * self.w_scale)
        return (y if self.bias is None else y + self.bias).to(dtype)


def load_packed(path, device="cpu", unpack_once=True):
    ck = torch.load(path, map_location="cpu", weights_only=True)    # tensors, dicts and strings: no pickle needed
    assert ck.get("format", "").startswith("tbt-packed2"), "expected the file written by export.py"
    cfg = Config.from_dict(ck["cfg"])
    model = build_packed(cfg, {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    if unpack_once:
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, PackedBitLinear):
                    setattr(parent, name, Unpacked(child))
    return model.to(device).eval(), cfg


UNIFORM = np.full(256, rc.TOTAL // 256, dtype=np.int64)      # the first byte has no context


def context_of(cfg):
    """How many earlier bytes a window restart keeps (StreamPredictor's `context`)."""
    return cfg.seq_len // 2


@torch.no_grad()
def encode_stream(model, cfg, data, device="cpu", polite=True):
    """Byte-at-a-time encoder. Returns (coded bytes, count tables [n, 256] uint16, logits [n-1, 256], ideal bits, s)."""
    pred = StreamPredictor(model, cfg.seq_len, context_of(cfg), device)
    enc, tables, logs, bits, t0 = rc.Encoder(), np.zeros((len(data), 256), np.uint16), [], 0.0, time.time()
    counts, paused = UNIFORM, 0.0
    for i, s in enumerate(data):
        if polite and i % 128 == 0:
            paused += wait_while_locked()
        tables[i] = counts
        enc.encode(counts, s)
        bits += rc.ideal_bits(counts, s)
        if i + 1 < len(data):
            lg = pred.feed(s).float().cpu()
            logs.append(lg)
            counts = rc.counts_from_logits(lg)
    return enc.finish(), tables, torch.stack(logs).numpy(), bits, time.time() - t0 - paused


@torch.no_grad()
def decode_stream(model, cfg, blob, n, device="cpu", polite=True):
    pred = StreamPredictor(model, cfg.seq_len, context_of(cfg), device)
    dec, out, t0 = rc.Decoder(blob), bytearray(), time.time()
    counts, paused = UNIFORM, 0.0
    for i in range(n):
        if polite and i % 128 == 0:
            paused += wait_while_locked()
        s = dec.decode(counts)
        out.append(s)
        if i + 1 < n:
            counts = rc.counts_from_logits(pred.feed(s).float().cpu())
    return bytes(out), time.time() - t0 - paused


@torch.no_grad()
def batched_logits(model, cfg, data, device, batch=32):
    """Logits for bytes 1..n-1 from plain forward passes over overlapping windows, with exactly the context
    the byte-at-a-time decoder has: windows start every seq_len - context bytes (context = seq_len // 2), the
    first one supplies all of its positions and later ones all but their first `context`; the last window is
    simply shorter. So any difference from the decoder's logits is numerical (another order of operations or
    another device), not another context."""
    ids = torch.tensor(list(data), device=device)
    T, n = cfg.seq_len, len(data)
    ctx = context_of(cfg)
    los, end = [0], T - 1                                    # rows 0..end are covered so far
    while end < n - 2:
        los.append(los[-1] + T - ctx)                        # where StreamPredictor restarts its window
        end = los[-1] + T - 1
    out = torch.zeros(n - 1, 256)
    full = [lo for lo in los if lo + T <= n - 1]
    ar = torch.arange(T, device=device)
    for i in range(0, len(full), batch):
        if device == "cpu":
            wait_while_locked()
        part = full[i:i + batch]
        lg = model(ids[torch.tensor(part, device=device)[:, None] + ar[None]])[0].float().cpu()
        for j, lo in enumerate(part):
            a = 0 if lo == 0 else ctx
            out[lo + a: lo + T] = lg[j, a:]                   # row t holds the prediction of byte t + 1
    for lo in los:
        if lo + T > n - 1:                                    # the short last window
            lg = model(ids[None, lo:n - 1])[0][0].float().cpu()
            a = 0 if lo == 0 else ctx
            out[lo + a: n - 1] = lg[a:]
    return out.numpy()


def compare(name, logits, ref_tables, ref_logits, data):
    """An encoder using `logits` against a decoder that would compute ref_tables: where does it break?"""
    tables = np.zeros_like(ref_tables)
    tables[0] = UNIFORM
    for t in range(len(logits)):
        tables[t + 1] = rc.counts_from_logits(torch.from_numpy(logits[t]))
    differ = np.nonzero((tables != ref_tables[:len(tables)]).any(1))[0]
    res = {"bytes": len(tables), "tables_that_differ": int(len(differ)),
           "first_differing_table_at_byte": int(differ[0]) if len(differ) else None,
           "logits_bit_identical_rows": int((logits == ref_logits[:len(logits)]).all(1).sum()),
           "max_logit_gap": float(np.abs(logits - ref_logits[:len(logits)]).max())}
    enc = rc.Encoder()
    for t in range(len(tables)):
        enc.encode(tables[t].astype(np.int64), data[t])
    dec, wrong = rc.Decoder(enc.finish()), None
    for t in range(len(tables)):                             # the decoder's tables are right until its first wrong byte
        if dec.decode(ref_tables[t].astype(np.int64)) != data[t]:
            wrong = t
            break
    res["first_wrongly_decoded_byte"] = wrong
    res["round_trips"] = wrong is None
    print(f"{name}: {res['tables_that_differ']} of {res['bytes']} count tables differ from the decoder's "
          f"(first at byte {res['first_differing_table_at_byte']}), max logit gap {res['max_logit_gap']:.3g}; "
          + ("decodes correctly" if wrong is None else f"decoding goes wrong at byte {wrong}"), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packed")
    ap.add_argument("--bytes", type=int, default=100_000)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--gpu_seq", type=int, default=3000)
    ap.add_argument("--slow_bytes", type=int, default=600, help="bytes for timing PackedBitLinear as it is")
    ap.add_argument("--out", default="runs/useful/enwik8_roundtrip.json")
    a = ap.parse_args()
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)       # before the long run, not after it
    torch.set_num_threads(1)
    data = np.fromfile(ROOT / "data_enwik8" / "test.bin", dtype=np.uint16)[a.offset:a.offset + a.bytes].astype(np.uint8).tobytes()
    model, cfg = load_packed(ROOT / a.packed)
    res = {"model": a.packed, "bytes": len(data), "threads": 1, "count_total": rc.TOTAL}

    blob, tables, logits, bits, enc_s = encode_stream(model, cfg, data)
    back, dec_s = decode_stream(model, cfg, blob, len(data))
    ok = back == data
    wrong = None if ok else next(i for i, (x, y) in enumerate(zip(back, data)) if x != y)
    res["cpu_to_cpu"] = {"round_trips": ok, "first_wrong_byte": wrong, "coded_bytes": len(blob),
                         "ideal_bytes": bits / 8, "bits_per_byte": 8 * len(blob) / len(data),
                         "encode_bytes_per_s": len(data) / enc_s, "decode_bytes_per_s": len(data) / dec_s}
    r = res["cpu_to_cpu"]
    print(f"CPU -> CPU, 1 thread: {len(data):,} bytes -> {len(blob):,} coded (ideal {bits / 8:,.1f}, "
          f"{r['bits_per_byte']:.3f} bits/byte); round trip {'OK' if ok else f'FAILS at byte {wrong}'}; "
          f"encode {r['encode_bytes_per_s']:.0f} B/s, decode {r['decode_bytes_per_s']:.0f} B/s", flush=True)
    for label, size in (("100 MB", 1e8), ("1 GB", 1e9)):
        res[f"decode_hours_{label}"] = size / r["decode_bytes_per_s"] / 3600
        print(f"  at that speed {label} decodes in {res[f'decode_hours_{label}']:,.0f} hours")

    slow, _ = load_packed(ROOT / a.packed, unpack_once=False)       # PackedBitLinear as shipped: unpacks every call
    head = data[:a.slow_bytes]
    _, slow_s = decode_stream(slow, cfg, encode_stream(model, cfg, head)[0], len(head))   # pauses not counted
    res["decode_bytes_per_s_unpacking_every_call"] = len(head) / slow_s
    print(f"  with PackedBitLinear unpacking its weights on every call: {res['decode_bytes_per_s_unpacking_every_call']:.0f} B/s")

    res["cpu_batched_encoder"] = compare("CPU encoder using batched full forwards", batched_logits(model, cfg, data, "cpu"),
                                         tables, logits, data)
    if a.gpu:
        with gpu_lock("enwik8_roundtrip"):
            g = model.to("cuda")
            res["gpu_batched_encoder"] = compare("GPU encoder using batched full forwards",
                                                 batched_logits(g, cfg, data, "cuda"), tables, logits, data)
            _, _, lg, _, _ = encode_stream(g, cfg, data[:a.gpu_seq], "cuda", polite=False)
            res["gpu_stepwise_encoder"] = compare(f"GPU encoder stepping byte by byte (first {a.gpu_seq} bytes)",
                                                  lg, tables[:a.gpu_seq], logits, data[:a.gpu_seq])
    json.dump(res, open(ROOT / a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
