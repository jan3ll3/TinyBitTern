"""Gradient sums held between backward passes, in 32, 16, 8 or 4 bits (0.1.2).

The packed trainer applies each weight's update inside its own layer's backward, so it never holds a gradient.
Two things need one held anyway, for exactly one tensor at a time per layer:

  * gradient accumulation: an update from several micro-batches. Each micro-batch's gradient is added to the
    layer's sum, and the optimizer steps once, from the sum, after the last micro-batch;
  * looped blocks: a layer of the looped core is used several times in one forward pass, so its backward
    delivers one gradient per use. The weight must not change before the last of them (each use's backward
    rebuilds the weight the forward used), so the uses are summed and the layer steps once.

`GradAccumulator` holds one such sum. Its precision is the memory/accuracy trade-off:

  bits  storage                                                     bytes per weight   each add
  32    fp32                                                        4                  exact (fp32 rounding)
  16    bf16, stochastic rounding                                   2                  unbiased, ~2^-9 relative noise
  8     sign + 7-bit level, one bf16 scale per block of 128          1.016              unbiased
  4     sign + 3-bit level (two per byte), one bf16 scale per        0.516              unbiased
        block of 128

The 8- and 4-bit levels are squared, (k / L)^2 of the block's scale for k = 0..L (L = 127 or 7), the layout of the
packed optimizer's 4-bit first moment: gradients within a block are heavy-tailed, and evenly spaced levels leave the
many small values almost no resolution (with 7 even levels the 4-bit sum of 8 micro-batches was 71% off the exact
gradient in the worst layer of the test model; squared levels: see tests/test_accum_loop.py).

Stochastic rounding keeps every add unbiased: the stored sum's expected value is the exact sum. What the low
precisions add is noise, which compounds over the adds and is largest when a block's later gradients are much
smaller than its running sum. Whether that noise matters next to the sampling noise of the micro-batch gradients
themselves is an empirical question; tests/test_accum_loop.py measures it on a small model.

Block scales are the block's largest magnitude, rounded up to the next bf16 value (as the packed optimizer does
for its first moment), so no value clips. Every add re-derives the scale from the new sum and re-rounds the block.

Memory. The stored sum is the "bytes per weight" above. At 16, 8 and 4 bits `add` and `norm` work through the tensor
`chunk` weights at a time (default 2^20), so beyond the gradient being added and the stored sum they take at most about
16 fp32 copies of one chunk (64 MiB; measured 49 MiB at 8 bits), whatever the tensor's size (`workspace_bytes`).
A gradient that is not contiguous in memory (a transposed view) is read a chunk at a time too: each chunk is copied
out of the rows it spans (at most the chunk plus two rows), never the whole tensor; only a non-contiguous tensor of
more than two dimensions is made contiguous first. At 32 bits `add` is one in-place add (or addcmul) into the stored
sum, viewed in the gradient's shape: any layout, no workspace (`workspace_bytes(32)` is an upper estimate); a gradient
on another device than the sum is copied over whole first. `value()` / `take()` return the whole sum
as fp32: one tensor's worth, which the optimizer step consumes, as large as the gradient the plain path hands it.
Nothing is allocated until the first add; `free()` releases the storage.

Random numbers come from `generator`, chunk by chunk in a fixed order, so the same sequence of adds from the same
generator state gives the same bits (the trainer's two-pass clip replays it, see tbt/real.py).

GPU. On CUDA with Triton (and KERNELS true), add / norm / value of the 16-, 8- and 4-bit sums run in the fused kernels
of tbt/accum_kernels.py instead: one pass over the tensor, no workspace, random numbers from Philox keyed on `seed`
with the add number as counter (so the bits depend only on the seed and the adds; no generator state to replay).
`add_matmul` goes further for a ternary layer's weight gradient: it is formed tile by tile inside the kernel and added
before it is written anywhere. The paragraphs above on chunks and workspace describe the PyTorch path (a gradient of
more than two dimensions that is not contiguous is made contiguous for the kernel too). The kernels launch on the
sum's own device, whatever the current device is.
"""
from __future__ import annotations

import math
import os

import torch

from . import accum_kernels as _K
from .packed_opt import pack4, round_scale, unpack4

# The fused GPU kernels (tbt/accum_kernels.py) run every add, norm and read of a sum on CUDA when Triton is
# importable. TBT_ACCUM_KERNELS=0 (or KERNELS = False) keeps the PyTorch path everywhere, for comparisons.
KERNELS = os.environ.get("TBT_ACCUM_KERNELS", "1") != "0"

BITS = (32, 16, 8, 4)
BLOCK = 128
CHUNK = 1 << 20                    # weights per chunk of work in add / norm (a multiple of BLOCK)
_LEVELS = {8: 127, 4: 7}


def storage_bytes(numel: int, bits: int, block: int = BLOCK) -> int:
    """Exact storage of one sum of `numel` weights, as GradAccumulator allocates it: below 16 bits the codes are
    stored in whole blocks (the last one padded) plus one bf16 scale per block."""
    if bits == 32:
        return 4 * numel
    if bits == 16:
        return 2 * numel
    nblocks = -(-numel // block)
    return nblocks * (block if bits == 8 else block // 2) + 2 * nblocks


def bytes_per_weight(bits: int, block: int = BLOCK) -> float:
    """Storage of one accumulated weight, block scales included."""
    if bits == 32:
        return 4.0
    if bits == 16:
        return 2.0
    return bits / 8 + 2 / block


def _sr_bf16(x: torch.Tensor, generator=None) -> torch.Tensor:
    """fp32 -> bf16 with stochastic rounding: add uniform random low 16 bits to the fp32 bit pattern, then drop
    them. The magnitude is rounded up with probability equal to the dropped fraction, so the result is unbiased for
    either sign. Non-finite values pass through unchanged."""
    i = x.contiguous().view(torch.int32)
    r = torch.randint(0, 1 << 16, i.shape, dtype=torch.int32, device=x.device, generator=generator)
    out = ((i + r) & -65536).view(torch.float32)
    return torch.where(torch.isfinite(x), out, x).to(torch.bfloat16)


def block_ok(block):
    return block == BLOCK


def workspace_bytes(bits: int, chunk: int = CHUNK, row_len: int = 0) -> int:
    """Largest transient memory of one add or norm beyond the gradient and the stored sum (an upper estimate).
    row_len: for a gradient that is not contiguous in memory (a transposed view, say), the length of its last
    dimension: each chunk is then copied out of it with up to two rows more than the chunk."""
    copy = 4 * (chunk + 2 * row_len) if row_len else 0
    return copy + (2 * 4 * chunk if bits == 32 else 16 * 4 * chunk)


def add_workspace_bytes(g: torch.Tensor, bits: int, chunk: int = CHUNK) -> int:
    """Upper bound of the transient memory one `GradAccumulator.add(g)` takes beyond g and the stored sum, from g's
    own layout: a contiguous g, or any 1-d g, is read in place; a non-contiguous 2-d g (a transposed view) is read a
    chunk of rows at a time; a non-contiguous g with more than 2 dimensions is first copied whole (its own dtype).
    At 32 bits the add is one in-place multiply-add of g (no copy, no workspace), whatever the layout."""
    if bits == 32:
        return 0
    whole = g.numel() * g.element_size() if (not g.is_contiguous() and g.dim() > 2) else 0
    row = g.shape[-1] if (not g.is_contiguous() and g.dim() == 2) else 0
    return whole + workspace_bytes(bits, chunk, row)


class GradAccumulator:
    """The sum of the gradients added to it, for one tensor of `shape`, stored in `bits` (32, 16, 8 or 4)."""

    def __init__(self, shape, bits=32, device="cpu", generator=None, block=BLOCK, chunk=CHUNK, seed=None):
        if bits not in BITS:
            raise ValueError(f"accumulator bits must be one of {BITS}, not {bits}")
        assert block % 2 == 0
        self.shape, self.numel = tuple(shape), math.prod(shape)
        self.bits, self.device, self.generator, self.block = bits, torch.device(device), generator, block
        self.chunk = max(block, chunk // block * block)
        self.nblocks = -(-self.numel // block)
        self.adds = 0
        self.buf = self.q = self.scale = None
        self.seed = seed                   # the kernels' Philox key (drawn on first use if None)

    def kernels(self):
        """True if this sum's adds and reads run in the fused GPU kernels."""
        return KERNELS and block_ok(self.block) and _K.available(self.device)

    def _key(self):
        if self.seed is None:
            # A host draw (no device sync): from `generator` when it is a CPU generator, else from torch's global CPU
            # generator, which this then advances (reproducible under torch.manual_seed). The trainer passes a seed.
            gen = self.generator if (self.generator is not None and self.generator.device.type == "cpu") else None
            self.seed = int(torch.randint(0, 2 ** 62, (1,), generator=gen)) | 2 ** 62
        return self.seed

    def can_add_matmul(self, dy2, codes2, packed):
        """True if add_matmul can take this layer's weight gradient as dy2^T @ (codes * s) in the epilogue kernel."""
        return (self.kernels() and len(self.shape) == 2 and self.shape[1] % 128 == 0 and dy2.is_cuda
                and dy2.dtype in (torch.bfloat16, torch.float16) and codes2 is not None
                and codes2.dtype == (torch.uint8 if packed else torch.int8))

    @torch.no_grad()
    def add_matmul(self, dy2, codes2, s1, packed, alpha=1.0):
        """sum += alpha * dy2^T @ (codes2 * s1), the weight gradient of a ternary layer formed tile by tile inside
        the kernel and added before it is written anywhere (see tbt/accum_kernels.py). dy2: [tokens, out];
        codes2: the kept activation codes [tokens, in] (int8) or [tokens, in / 2] (packed nibbles, packed=True);
        s1: their per-token scales [tokens]. Check can_add_matmul first."""
        if self.buf is None and self.q is None:
            self._alloc()
        _K.dw_add(self, dy2, codes2, s1, packed, alpha, self._key(), self.adds)
        self.adds += 1

    # -- storage -----------------------------------------------------------------------------------

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.buf, self.q, self.scale) if t is not None)

    def free(self):
        self.buf = self.q = self.scale = None
        self.adds = 0

    def _alloc(self):
        if self.bits == 32:
            self.buf = torch.zeros(self.numel, device=self.device)
        elif self.bits == 16:
            self.buf = torch.zeros(self.numel, dtype=torch.bfloat16, device=self.device)
        else:
            width = self.block if self.bits == 8 else self.block // 2
            self.q = torch.zeros((self.nblocks, width), dtype=torch.int8 if self.bits == 8 else torch.uint8,
                                 device=self.device)
            self.scale = torch.zeros(self.nblocks, dtype=torch.bfloat16, device=self.device)

    def _ranges(self):
        """(first weight, end weight, first block, end block) of each chunk."""
        for i0 in range(0, self.numel, self.chunk):
            i1 = min(i0 + self.chunk, self.numel)
            yield i0, i1, i0 // self.block, -(-i1 // self.block)

    @staticmethod
    def _reader(g):
        """A function (i0, i1) -> weights i0..i1 of g in row-major order, as a 1-d tensor. Contiguous g: a view.
        A non-contiguous 1-d g: a strided view. A non-contiguous 2-d g (a transposed view, say): a copy of the rows
        those weights span only."""
        g = g.detach()
        if g.is_contiguous() or g.dim() == 1:
            flat = g.view(-1) if g.dim() != 1 else g
            return lambda i0, i1: flat[i0:i1]
        if g.dim() != 2:
            flat = g.contiguous().view(-1)                         # rare: a whole copy (see the module docstring)
            return lambda i0, i1: flat[i0:i1]
        cols = g.shape[1]

        def read(i0, i1):
            r0, r1 = i0 // cols, -(-i1 // cols)
            return g[r0:r1].reshape(-1)[i0 - r0 * cols:i1 - r0 * cols]
        return read

    def _rand(self, shape):
        return torch.rand(shape, device=self.device, dtype=torch.float32, generator=self.generator)

    def _store_q(self, b, b0, b1):
        """Blocks b0..b1 as [b1 - b0, block] fp32 (overwritten) -> codes and scales, stochastic rounding between the
        two nearest of the squared levels (k / L)^2, k = 0..L, of the block's scale (L = 127 for 8 bits, 7 for 4)."""
        L = _LEVELS[self.bits]
        neg = b < 0
        b.abs_()
        a = round_scale(b.amax(1, keepdim=True).clamp_min_(1e-30), torch.bfloat16, up=True)
        b.div_(a)                                                   # |x| / scale in [0, 1]
        k = b.sqrt().mul_(L).floor_().clamp_(0, L - 1)              # lower level
        lo = (k / L).square_()
        hi = ((k + 1) / L).square_()
        p = b.sub_(lo).div_(hi.sub_(lo))                            # where |x| lies between the two levels
        del lo, hi
        k += self._rand(p.shape) < p
        del p
        if self.bits == 8:
            self.q[b0:b1] = torch.where(neg, -k, k).to(torch.int8)  # sign and level, -127..127
        else:
            self.q[b0:b1] = pack4(k.to(torch.uint8) | (neg.to(torch.uint8) << 3))   # bit 3 sign, bits 0-2 level
        self.scale[b0:b1] = a.view(-1).to(torch.bfloat16)

    def _load_q(self, b0, b1):
        """Blocks b0..b1 -> [b1 - b0, block] fp32."""
        L = _LEVELS[self.bits]
        if self.bits == 8:
            q = self.q[b0:b1].float()
            v = (q.abs() / L).square_().mul_(q.sign())
        else:
            c = unpack4(self.q[b0:b1])
            v = ((c & 7).float() / L).square_()
            v = torch.where(c >= 8, -v, v)
        return v.mul_(self.scale[b0:b1].float().unsqueeze(1))

    def _chunk_value(self, i0, i1, b0, b1):
        """The stored sum of weights i0..i1 as a new fp32 vector."""
        if self.bits == 32:
            return self.buf[i0:i1].clone()
        if self.bits == 16:
            return self.buf[i0:i1].float()
        return self._load_q(b0, b1).view(-1)[i0 - b0 * self.block:i1 - b0 * self.block]

    # -- the operations ------------------------------------------------------------------------------

    @torch.no_grad()
    def add(self, g: torch.Tensor, alpha=1.0):
        """sum += alpha * g. g is read, not modified. alpha may be a number or a 0-dim tensor on the device (then
        no value is read back to the host)."""
        assert g.numel() == self.numel, (tuple(g.shape), self.shape)
        if self.buf is None and self.q is None:
            self._alloc()
        if self.bits == 32:                                    # one fused multiply-add, any layout, no temporary
            src = g.detach()
            dst = self.buf.view(src.shape)                     # buf is contiguous: a view in g's own shape, never a copy of g
            if torch.is_tensor(alpha):
                dst.addcmul_(src.to(dst.device), alpha.to(dst.device))
            else:
                dst.add_(src.to(dst.device), alpha=alpha)
            self.adds += 1
            return
        if self.kernels() and g.is_cuda:
            _K.add(self, g, alpha, self._key(), self.adds)
            self.adds += 1
            return
        read = self._reader(g)
        first = self.adds == 0
        for i0, i1, b0, b1 in self._ranges():
            x = read(i0, i1).to(device=self.device, dtype=torch.float32) * alpha
            if self.bits == 32:
                self.buf[i0:i1].add_(x)
                continue
            if self.bits == 16:
                if not first:
                    x.add_(self.buf[i0:i1].float())
                self.buf[i0:i1] = _sr_bf16(x, self.generator)
                continue
            n_pad = (b1 - b0) * self.block - (i1 - i0)
            if n_pad:
                x = torch.cat((x, x.new_zeros(n_pad)))
            b = x.view(b1 - b0, self.block)
            if not first:
                b.add_(self._load_q(b0, b1))
            self._store_q(b, b0, b1)
            del x, b
        self.adds += 1

    @torch.no_grad()
    def norm(self) -> torch.Tensor:
        """The sum's L2 norm (an fp32 scalar tensor on the device), chunk by chunk."""
        if self.adds == 0:
            return torch.zeros((), device=self.device)
        if self.bits == 32:
            return torch.linalg.vector_norm(self.buf)
        if self.kernels():
            return _K.value(self, write=False)[1].sqrt()
        sq = torch.zeros((), device=self.device)
        for r in self._ranges():
            sq += self._chunk_value(*r).square().sum()
        return sq.sqrt()

    @torch.no_grad()
    def value(self) -> torch.Tensor:
        """The sum as a new fp32 tensor of the accumulator's shape (zeros if nothing was added)."""
        if self.adds == 0:
            return torch.zeros(self.shape, device=self.device)
        if self.bits == 32:
            return self.buf.clone().view(self.shape)
        if self.kernels():
            return _K.value(self)[0].view(self.shape)
        out = torch.empty(self.numel, device=self.device)
        for r in self._ranges():
            out[r[0]:r[1]] = self._chunk_value(*r)
        return out.view(self.shape)

    @torch.no_grad()
    def take(self) -> torch.Tensor:
        """The sum as fp32, and the storage released (for fp32 the stored tensor itself is returned)."""
        out = self.buf.view(self.shape) if (self.bits == 32 and self.adds) else self.value()
        self.free()
        return out
