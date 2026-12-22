"""Simulated S4: AdamW for ternary latent weights with low-bit latents and low-bit optimizer states.

This is a *quality* simulation. Tensors stay fp32 in memory, but after every step their values are
forced onto the low-bit grids they would be stored on, so training sees exactly the information a
packed implementation would keep. Memory savings need packed storage and fused kernels, written
only once a variant is shown to work.

Per ternary weight, a real implementation would store (gradient not included, see the note below):
  fp32 AdamW                    latent 32 + m 32 + v 32                 = 96 bits
  lat4 + m4 + v4                latent 4 + m 4 + v 4 + block scales     ~ 12.3 bits
  lat8, no m, v per row         latent 8 + v 32 / in_features           ~ 8.1 bits
The gradient (16-32 bits per weight, held from backward until the step) is extra and becomes the
larger item below about 16 bits of state; removing it needs the update applied inside backward.

Latent grid
-----------
The forward pass ternarizes the latent with absmean: t = round(clip(w / g, -1, 1)), g = mean|w|,
so a weight is 0 below the threshold 0.5 g. The latent is a per-tensor step s times a code.

  midrise (default)  codes j + 0.5, j = -n .. n-1, n = 2^(bits-1); s = (2 / n) * g_ref, so the threshold
                     0.5 g sits at n/4 steps, exactly midway between two levels, at every width. Ranges
                     are 1.875 / 1.9375 / 1.969 / 1.992 absmean for 4 / 5 / 6 / 8 bits; all 2^bits codes
                     are used. The step is rebuilt only when the live absmean has drifted more than
                     `regrid_tol` (5%) from g_ref, the absmean measured right after the last rebuild
                     (post-clip, so the clip's own drop does not count as drift).
  midtread (round 1) codes k in [-L, L], L = 2^(bits-1) - 1, s = lat_range * g / L, rebuilt every
                     `regrid_every` steps. At 4 bits and range 1.75 the threshold falls ON level 2, so
                     that whole level (~12% of weights) flips with any drift of absmean, and rebuilding
                     from a clipped latent ratchets the range inward. Kept only to reproduce round 1.

Rounding the latent
-------------------
One Adam update is 8x to 600x smaller than a 4-bit step, so plain rounding would freeze training.
  sr      stochastic rounding: unbiased, the expected move equals the update, but adds noise.
  eco_sr  stochastic rounding, then the rounding error is added to the first moment so later
          updates cancel it (ECO, arXiv 2601.22101, its best form). m must be able to hold an error
          as large as a grid step, so it needs a wide m (8-bit m for a 4-bit latent).
  eco     round to nearest plus the same feedback. Stalls at coarse grids: momentum forgets in
          ~1/(1-b1) steps, so a weight only moves once a single update exceeds half a step
          (test_lowbit.py). Kept for the record.
Feedback derivation: adding d to m adds -lr * b1^k * d / denom to the k-th later update; the tail
sums to -lr * d * b1 / (1 - b1) / denom, so d = -e * denom * (1 - b1) / (lr * b1) repays the error e.
It ignores bias correction (~1 after warmup), weight decay and LR changes over those few steps.

Optimizer states
----------------
  m   blockwise over 128 weights, square-root companding (finer near zero), 2^(bits-1) - 1 levels a side.
      Stochastic rounding, when chosen, is done between the two neighbouring levels in the linear
      domain, so it is unbiased for m itself.
  v   either blockwise, stored as sqrt(v) on (k+1)/2^bits of the block max (zero excluded so
      1/sqrt(v) stays bounded, Li et al. 2023); or `v_row`: one fp32 second moment per output row
      (Adam-mini style), ~32/in_features bits per weight and no quantizer. A 4-bit blockwise v
      cannot follow a gradient that gets quieter.
  beta1 = 0 stores no first moment at all.
"""
from __future__ import annotations

import torch


def _blocks(x, block):
    flat = x.reshape(-1)
    pad = (-flat.numel()) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    return flat.view(-1, block), pad


def _unblocks(b, pad, like):
    flat = b.reshape(-1)
    if pad:
        flat = flat[:-pad]
    return flat.view_as(like)


def _round(x, mode):
    return torch.floor(x + torch.rand_like(x)) if mode == "sr" else torch.round(x)


@torch.no_grad()
def fake_quant_m(m, block=128, mode="rtn", bits=4):
    """Signed, sqrt-companded, blockwise. mode="sr" rounds between neighbouring levels with
    probability linear in m, so E[q(m)] = m."""
    b, pad = _blocks(m, block)
    a = b.abs().amax(1, keepdim=True).clamp_min(1e-30)
    n = 2 ** (bits - 1) - 1
    x = (b / a).abs()                                  # in [0, 1]
    if mode == "sr":
        k = torch.floor(x.sqrt() * n).clamp(0, n - 1)  # lower level index; levels are (k/n)^2
        lo, hi = (k / n).square(), ((k + 1) / n).square()
        up = torch.rand_like(x) < (x - lo) / (hi - lo)
        mag = torch.where(up, hi, lo)
    else:
        mag = (torch.round(x.sqrt() * n) / n).square()
    return _unblocks(b.sign() * mag * a, pad, m)


@torch.no_grad()
def fake_quant_v(v, block=128, mode="rtn", bits=4):
    """sqrt(v) on (k+1)/2^bits of the block max, k = 0 .. 2^bits - 1 (zero excluded). mode="sr" is
    unbiased for sqrt(v), which is what the update divides by."""
    b, pad = _blocks(v.clamp_min(0).sqrt(), block)
    mx = b.amax(1, keepdim=True).clamp_min(1e-30)
    n = 2 ** bits
    k = (_round(b / mx * n, mode) - 1).clamp(0, n - 1)
    r = (k + 1) / n * mx
    return _unblocks(r.square(), pad, v)


class LowBitAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 lat_bits=32, lat_round="sr", grid="midrise", regrid_tol=0.05,
                 lat_range=1.75, regrid_every=100,
                 state_bits=32, state_round="rtn", m_bits=None, v_bits=None,
                 m_round=None, v_round=None, v_row=False, block=128):
        m_bits = state_bits if m_bits is None else m_bits
        v_bits = state_bits if v_bits is None else v_bits
        m_round = state_round if m_round is None else m_round
        v_round = state_round if v_round is None else v_round
        assert lat_bits in (32, 8, 6, 5, 4) and m_bits in (32, 8, 4) and v_bits in (32, 8, 4)
        assert lat_round in ("sr", "eco", "eco_sr") and grid in ("midrise", "midtread")
        assert m_round in ("rtn", "sr") and v_round in ("rtn", "sr")
        if lat_round != "sr" and lat_bits < 32:
            assert betas[0] > 0, "ECO feeds the rounding error into the first moment; it needs beta1 > 0"
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.lat_bits, self.lat_round, self.grid = lat_bits, lat_round, grid
        self.regrid_tol, self.lat_range, self.regrid_every = regrid_tol, lat_range, regrid_every
        self.m_bits, self.v_bits, self.m_round, self.v_round = m_bits, v_bits, m_round, v_round
        self.v_row, self.block = v_row, block
        self.lowbit = lat_bits < 32
        self.n = 2 ** (lat_bits - 1)              # midrise: levels per side
        self.L = 2 ** (lat_bits - 1) - 1          # midtread: largest code
        self.regrids = 0
        self.track, self.last_track = False, {}   # set track=True for a step to record rho / code_change

    # -- accounting -----------------------------------------------------------------------------

    def bits_per_weight(self):
        """Stored training-state bits per ternary weight, averaged over the parameters (gradient excluded)."""
        tot, n = 0.0, 0
        for group in self.param_groups:
            keep_m = group["betas"][0] > 0
            for p in group["params"]:
                m = (self.m_bits + (16 / self.block if self.m_bits < 32 else 0)) if keep_m else 0
                if self.v_row:
                    v = 32 / (p.shape[-1] if p.dim() > 1 else 1)
                else:
                    v = self.v_bits + (16 / self.block if self.v_bits < 32 else 0)
                tot += (self.lat_bits + m + v) * p.numel()
                n += p.numel()
        return tot / max(n, 1)

    @torch.no_grad()
    def latent_stats(self):
        """Fraction of latents on the outermost level (mean over tensors) and grid rebuilds so far
        (summed over tensors, not counting the initial placement)."""
        edge, k = 0.0, 0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st or "s" not in st:
                    continue
                c = p / st["s"]
                top = (self.n - 0.5) if self.grid == "midrise" else self.L
                edge += (c.abs() >= top - 1e-3).float().mean().item()
                k += 1
        return {"edge": edge / max(k, 1), "regrids": self.regrids}

    # -- latent grid ----------------------------------------------------------------------------

    @torch.no_grad()
    def _rebuild(self, p, st, eco, count=True):
        g = p.abs().mean().clamp_min(1e-12)
        if self.grid == "midrise":
            # The forward pass takes its scale from the *clipped* latent, so solve s = (2/n) * mean|clip(p)|
            # (clip at the outer level, (n - 0.5) s). A few fixed-point steps converge; without them the
            # threshold lands ~14% off-centre at 4 bits (still between levels, but closer to one).
            s = (2.0 / self.n) * g
            for _ in range(4):
                s = (2.0 / self.n) * p.abs().clamp(max=(self.n - 0.5) * s).mean().clamp_min(1e-12)
            st["s"] = s
        else:
            st["s"] = self.lat_range * g / self.L
        self._snap(p, st, eco)
        st["g_ref"] = p.abs().mean().clamp_min(1e-12)   # live absmean right after the rebuild
        self.regrids += int(count)

    @torch.no_grad()
    def _snap(self, p, st, eco):
        """Round p onto its grid. eco: (lr, b1, denom) to feed the rounding error into m, or None."""
        s = st["s"]
        x = p / s
        if self.grid == "midrise":
            lo, hi = -self.n + 0.5, self.n - 0.5
            stochastic = self.lat_round in ("sr", "eco_sr") or eco is None
            q = (_round(x - 0.5, "sr" if stochastic else "rtn") + 0.5).clamp(lo, hi)
        else:
            lo, hi = -self.L, self.L
            stochastic = self.lat_round in ("sr", "eco_sr") or eco is None
            q = _round(x, "sr" if stochastic else "rtn").clamp(lo, hi)
        if eco is not None and eco[0] > 0:
            lr, b1, denom = eco
            # error of the in-range part only: clipping at the edge is intended, not a debt to repay.
            # lr = 0 (e.g. a group with lr_mult 0) has no later updates to repay it with, so it is skipped.
            e = (x.clamp(lo, hi) - q) * s
            st["m"].addcmul_(e, denom, value=-(1 - b1) / (lr * b1))
        p.copy_(q * s)

    # -- step -----------------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        todo = []
        for group in self.param_groups:
            lr, wd, (b1, b2), eps = group["lr"], group["weight_decay"], group["betas"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if not st:
                    st["t"] = 0
                    if b1 > 0:
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    vshape = (p.shape[0], 1) if (self.v_row and p.dim() > 1) else p.shape
                    st["v"] = torch.zeros(vshape, device=p.device, dtype=torch.float32)
                    if self.lowbit:
                        self._rebuild(p, st, None, count=False)   # initial placement
                st["t"] += 1
                t, v = st["t"], st["v"]
                if b1 > 0:
                    m = st["m"]
                    m.mul_(b1).add_(g, alpha=1 - b1)
                    mhat = m / (1 - b1 ** t)
                else:
                    mhat = g
                g2 = g.square().mean(1, keepdim=True) if v.shape != g.shape else g.square()
                v.mul_(b2).add_(g2, alpha=1 - b2)
                denom = (v / (1 - b2 ** t)).sqrt().add_(eps)
                old = p.detach().clone() if (self.track and self.lowbit) else None
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(-lr * mhat / denom)
                if old is not None:
                    st["_old"], st["_upd"] = old, (p - old).abs().mean()
                todo.append((p, st, lr, b1, denom))

        if self.lowbit and todo:
            if self.grid == "midrise":
                # one host sync for all drift checks
                live = torch.stack([p.abs().mean() for p, *_ in todo])
                ref = torch.stack([st["g_ref"] for _, st, *_ in todo])
                drifted = ((live / ref - 1).abs() > self.regrid_tol).tolist()
            else:
                drifted = [st["t"] % self.regrid_every == 0 for _, st, *_ in todo]
            for (p, st, lr, b1, denom), d in zip(todo, drifted):
                eco = (lr, b1, denom) if self.lat_round != "sr" else None
                if d:
                    self._rebuild(p, st, eco)
                else:
                    self._snap(p, st, eco)
            if self.track:
                tr = [(st["s"] / st.pop("_upd").clamp_min(1e-30), (p != st.pop("_old")).float().mean())
                      for p, st, *_ in todo if "_old" in st]
                if tr:
                    rho, moved = (torch.stack(x) for x in zip(*tr))
                    # rho: latent grid step / mean applied update (median over tensors);
                    # code_change: share of latent codes that changed this step (mean over tensors)
                    self.last_track = {"rho": round(rho.median().item(), 2),
                                       "code_change": round(moved.mean().item(), 5)}

        for p, st, *_ in todo:
            if "m" in st and self.m_bits < 32:
                st["m"].copy_(fake_quant_m(st["m"], self.block, self.m_round, self.m_bits))
            if self.v_bits < 32 and not self.v_row:
                st["v"].copy_(fake_quant_v(st["v"], self.block, self.v_round, self.v_bits))
        return loss
