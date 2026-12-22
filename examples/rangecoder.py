"""A small integer arithmetic coder (Witten, Neal and Cleary's scheme, 32-bit state), plus the rule that
turns a model's probabilities into the integer counts a real coder needs.

Nothing here uses floating point after `counts_from_logits`: encoder and decoder agree exactly as long as
they are handed the same count tables. So the whole question of "does the decoder reproduce the encoder"
is whether the two sides compute the same counts.

  python examples/rangecoder.py        # self-test with an adaptive byte-frequency model, no neural model
"""
from __future__ import annotations

import math

import numpy as np

BITS = 32
TOP = (1 << BITS) - 1
HALF = 1 << (BITS - 1)
QUARTER = 1 << (BITS - 2)
TOTAL_BITS = 16
TOTAL = 1 << TOTAL_BITS           # every count table sums to exactly this


def counts_from_probs(p: np.ndarray) -> np.ndarray:
    """Probabilities (float64, any length n) -> positive integer counts summing to TOTAL.
    count = floor(p * (TOTAL - n)) + 1, so no symbol is impossible; whatever is left over after the
    flooring (at most n) goes to the most probable symbol (the lowest index on a tie)."""
    n = len(p)
    c = np.floor(p * (TOTAL - n)).astype(np.int64) + 1
    c[int(np.argmax(p))] += TOTAL - int(c.sum())
    return c


def counts_from_logits(logits) -> np.ndarray:
    """One row of logits (a CPU torch tensor) -> counts. The softmax is taken in float64 one value at a time
    (math.exp, an exactly rounded sum, then plain divisions), not by vectorized kernels whose choice and summation
    order depend on the CPU. So with the same C math library (exp) the counts are a fixed function of the logits,
    and a disagreement between two machines comes from the logits. Across operating systems exp itself may
    differ in its last bit; that changes a count only if p * (TOTAL - n) lies within about an ulp of an integer."""
    import torch
    x = logits.detach().to("cpu", torch.float64).numpy()
    e = list(map(math.exp, (x - x.max()).tolist()))      # about 20 us more per table than torch.softmax
    return counts_from_probs(np.array(e) / math.fsum(e))


def ideal_bits(counts: np.ndarray, symbol: int) -> float:
    """What an ideal coder would spend on `symbol` under these counts."""
    return float(TOTAL_BITS - np.log2(counts[symbol]))


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending = 0, TOP, 0
        self.out = bytearray()
        self._acc, self._n = 0, 0

    def _bit(self, b):
        self._acc = (self._acc << 1) | b
        self._n += 1
        if self._n == 8:
            self.out.append(self._acc)
            self._acc, self._n = 0, 0

    def _emit(self, b):
        self._bit(b)
        while self.pending:
            self._bit(b ^ 1)
            self.pending -= 1

    def encode(self, counts: np.ndarray, symbol: int):
        lo = int(counts[:symbol].sum())
        hi = lo + int(counts[symbol])
        r = self.high - self.low + 1
        self.high = self.low + r * hi // TOTAL - 1
        self.low = self.low + r * lo // TOTAL
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self) -> bytes:
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        while self._n:
            self._bit(0)
        return bytes(self.out)


class Decoder:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0
        self.low, self.high, self.value = 0, TOP, 0
        for _ in range(BITS):
            self.value = (self.value << 1) | self._bit()

    def _bit(self):
        i = self.pos
        self.pos += 1
        if i >= 8 * len(self.data):
            return 0
        return (self.data[i >> 3] >> (7 - (i & 7))) & 1

    def decode(self, counts: np.ndarray) -> int:
        cum = np.cumsum(counts)
        r = self.high - self.low + 1
        target = ((self.value - self.low + 1) * TOTAL - 1) // r
        symbol = int(np.searchsorted(cum, target, side="right"))
        hi = int(cum[symbol])
        lo = hi - int(counts[symbol])
        self.high = self.low + r * hi // TOTAL - 1
        self.low = self.low + r * lo // TOTAL
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.value -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.value -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._bit()
        return symbol


def _selftest():
    """Round trip with an adaptive order-0 model (counts of the bytes seen so far) on three inputs."""
    import os
    rng = np.random.default_rng(0)
    cases = {"random bytes": rng.integers(0, 256, 20000, dtype=np.uint8).tobytes(),
             "skewed": bytes(rng.choice(4, 20000, p=[0.9, 0.07, 0.02, 0.01]).astype(np.uint8)),
             "one symbol": b"\x07" * 5000, "empty": b"", "single": b"z"}
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_enwik8", "test.bin")
    if os.path.exists(path):
        cases["enwik8 test, first 100 kB"] = np.fromfile(path, dtype=np.uint16, count=100_000).astype(np.uint8).tobytes()
    for name, data in cases.items():
        def tables():
            seen = np.ones(256, dtype=np.float64)
            while True:
                s = yield counts_from_probs(seen / seen.sum())
                seen[s] += 1
        enc, t, bits = Encoder(), tables(), 0.0
        c = next(t)
        for s in data:
            enc.encode(c, s)
            bits += ideal_bits(c, s)
            c = t.send(s)
        blob = enc.finish()
        dec, t, out = Decoder(blob), tables(), bytearray()
        c = next(t)
        for _ in range(len(data)):
            s = dec.decode(c)
            out.append(s)
            c = t.send(s)
        assert bytes(out) == data, name
        print(f"{name:28} {len(data):>7} bytes -> {len(blob):>7} coded, ideal {bits / 8:>10.1f} "
              f"(+{len(blob) - bits / 8:.1f} bytes)  round trip ok")


if __name__ == "__main__":
    _selftest()
