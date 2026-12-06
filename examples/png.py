"""A minimal grayscale PNG writer (zlib and numpy only), used for the sample grids and as the size reference.

encode(img, bit_depth) tries the five PNG row filters, each applied to every row, deflates at level 9 and
keeps the smallest. That is a competent PNG encoder but not an exhaustive optimiser (no per-row filter
choice, no zopfli), so "PNG size" from here is a few percent above the best possible PNG.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _pack_rows(img: np.ndarray, bit_depth: int) -> np.ndarray:
    """[H, W] integer image -> [H, bytes per row] uint8, samples packed most-significant bits first."""
    if bit_depth == 8:
        return img.astype(np.uint8)
    assert bit_depth == 4
    h, w = img.shape
    if w % 2:
        img = np.concatenate([img, np.zeros((h, 1), img.dtype)], 1)
    img = img.astype(np.uint8)
    return (img[:, 0::2] << 4) | img[:, 1::2]


def _filtered(rows: np.ndarray, kind: int) -> bytes:
    """Apply one PNG filter type to all rows (filter unit = 1 byte for 8-bit and for packed 4-bit gray)."""
    x = rows.astype(np.int16)
    a = np.zeros_like(x); a[:, 1:] = x[:, :-1]          # left
    b = np.zeros_like(x); b[1:] = x[:-1]                # above
    c = np.zeros_like(x); c[1:, 1:] = x[:-1, :-1]       # above left
    if kind == 0:
        f = x
    elif kind == 1:
        f = x - a
    elif kind == 2:
        f = x - b
    elif kind == 3:
        f = x - ((a + b) >> 1)
    else:
        p = a + b - c
        pa, pb, pc = np.abs(p - a), np.abs(p - b), np.abs(p - c)
        pred = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        f = x - pred
    out = np.empty((rows.shape[0], rows.shape[1] + 1), dtype=np.uint8)
    out[:, 0] = kind
    out[:, 1:] = (f & 0xFF).astype(np.uint8)
    return out.tobytes()


def encode(img: np.ndarray, bit_depth: int = 8) -> bytes:
    h, w = img.shape
    rows = _pack_rows(img, bit_depth)
    idat = min((zlib.compress(_filtered(rows, k), 9) for k in range(5)), key=len)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, 0, 0, 0, 0))
            + _chunk(b"IDAT", idat) + _chunk(b"IEND", b""))


OVERHEAD = 8 + 25 + 12 + 12     # signature, IHDR, IDAT framing, IEND: bytes every PNG file pays
