"""Self-checks for the simulated S4 optimizer. Runs on CPU by default.

  python test_lowbit.py                 # CPU
  python test_lowbit.py --device cuda   # only when the GPU is free
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # tbt and train.py
from tbt.lowbit_opt import LowBitAdamW, fake_quant_m, fake_quant_v  # noqa: E402
from tbt.quant import ternary_quant  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
dev = ap.parse_args().device
torch.manual_seed(0)


def problem(rows=64, cols=64):
    target = torch.randn(rows, cols, device=dev) * 0.02
    w = torch.nn.Parameter(torch.randn(rows, cols, device=dev) * 0.02)
    return w, target


def loss_fn(w, target):
    return ((w - target) ** 2).sum()


def run(o, w, tgt, steps):
    for _ in range(steps):
        o.zero_grad()
        loss_fn(w, tgt).backward()
        o.step()


# 1. full precision path is exactly AdamW
w1, tgt = problem()
w2 = torch.nn.Parameter(w1.detach().clone())
o1 = LowBitAdamW([w1], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
o2 = torch.optim.AdamW([w2], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=False)
for _ in range(50):
    for w, o in ((w1, o1), (w2, o2)):
        o.zero_grad()
        loss_fn(w, tgt).backward()
        o.step()
err = (w1 - w2).abs().max().item()
assert err < 1e-6, err
print(f"1. fp32 path == torch AdamW: max diff {err:.1e}")

# 2. latents stay on their grid: midrise codes are half-integers in [-n+0.5, n-0.5]; midtread integers in [-L, L]
for bits in (4, 5, 6, 8):
    for rnd in ("sr", "eco_sr"):
        w, tgt = problem()
        o = LowBitAdamW([w], lr=1e-3, lat_bits=bits, lat_round=rnd)
        run(o, w, tgt, 20)
        c = w / o.state[w]["s"] - 0.5
        n = 2 ** (bits - 1)
        assert (c - c.round()).abs().max() < 1e-3 and c.min() >= -n - 1e-3 and c.max() <= n - 1 + 1e-3, (bits, rnd)
w, tgt = problem()
o = LowBitAdamW([w], lr=1e-3, lat_bits=4, grid="midtread", regrid_every=7)
run(o, w, tgt, 20)
k = w / o.state[w]["s"]
assert (k - k.round()).abs().max() < 1e-4 and k.abs().max() <= 7 + 1e-4
print("2. latents on grid: midrise at 4/5/6/8 bits (sr, eco_sr), midtread at 4 bits: ok")

# 3. midrise puts the ternary threshold midway between two levels at every width
for bits in (4, 5, 6, 8):
    w, _ = problem(256, 256)
    o = LowBitAdamW([w], lr=0.0, lat_bits=bits)
    w.grad = torch.zeros_like(w)
    o.step()
    st = o.state[w]
    thr = (0.5 * st["g_ref"] / st["s"]).item()          # in steps; levels sit at j + 0.5
    dist = abs(thr - (round(thr - 0.5) + 0.5))
    assert dist > 0.45, (bits, thr)
print("3. threshold midway between levels at 4/5/6/8 bits: ok")

# 4. the threshold 0.5 g is 2 steps at 4 bits on both grids when absmean g = 4 s. Move g from 0.5% below
#    to 0.5% above that point: midtread has a level exactly there and flips it as a block; midrise has
#    levels at 1.5 and 2.5 steps and flips nothing. Absmean is moved by rescaling only the largest 20% of
#    latents, which stay +-1 either way.
for grid in ("midrise", "midtread"):
    torch.manual_seed(2)
    w, _ = problem(256, 256)
    o = LowBitAdamW([w], lr=0.0, lat_bits=4, grid=grid)
    w.grad = torch.zeros_like(w)
    o.step()
    with torch.no_grad():
        a = w.abs()
        big = a >= a.flatten().kthvalue(int(0.8 * w.numel())).values
        codes = []
        for target in (0.995, 1.005):
            T = target * 4 * o.state[w]["s"]
            f = 1 + (T * w.numel() - a.sum()) / a[big].sum()
            codes.append(ternary_quant(torch.where(big, w * f, w))[0])
    changed = (codes[0] != codes[1])[~big].float().mean().item()
    print(f"4. {grid}: absmean 4s -0.5% -> +0.5% changes {changed:.1%} of the other codes")
    if grid == "midrise":
        assert changed == 0, changed
    else:
        assert changed > 0.05, changed

# 5. zero gradient: midrise never rebuilds and codes never move; midtread (rebuilt every step) ratchets
for grid, kw in (("midrise", {}), ("midtread", dict(regrid_every=1, lat_range=1.0))):
    torch.manual_seed(3)
    w, _ = problem(256, 256)
    o = LowBitAdamW([w], lr=0.0, lat_bits=4, grid=grid, **kw)
    w.grad = torch.zeros_like(w)
    o.step()
    e0, q0 = o.latent_stats()["edge"], ternary_quant(w)[0]
    for _ in range(20):
        w.grad = torch.zeros_like(w)
        o.step()
    e1, q1 = o.latent_stats()["edge"], ternary_quant(w)[0]
    moved = (q0 != q1).float().mean().item()
    print(f"5. {grid}: 20 zero-gradient steps, edge {e0:.1%} -> {e1:.1%}, codes moved {moved:.1%}, "
          f"rebuilds {o.regrids}")
    if grid == "midrise":
        # stochastic rounding of a value already on a level is exact, so nothing may move
        assert o.regrids == 0 and moved == 0 and abs(e1 - e0) < 1e-9, (o.regrids, moved)
    else:
        assert e1 > e0 + 0.1

# 6. sub-step updates survive. 300 steps of lr 2e-5 under a constant gradient move every weight by
#    6e-3 in fp32: 1.5 steps of a 4-bit grid (one update is ~1/200 of a step, the late-training ratio).
#    Measured on weights away from the clip edge.
moves = {}
for name, kw in (("fp32", {}), ("sr", dict(lat_bits=4)), ("eco_sr", dict(lat_bits=4, lat_round="eco_sr")),
                 ("eco", dict(lat_bits=4, lat_round="eco"))):
    torch.manual_seed(1)
    w = torch.nn.Parameter(torch.randn(256, 256, device=dev) * 0.02)
    o = LowBitAdamW([w], lr=2e-5, regrid_tol=10.0, **kw)    # no rebuilds: isolate the rounding
    o.zero_grad(); w.grad = torch.zeros_like(w); o.step()  # first step only places w on its grid
    w0 = w.detach().clone()
    inner = (w0.abs() < 0.6 * w0.abs().max()) if not kw else (w0 / o.state[w]["s"]).abs() <= 5
    for _ in range(300):
        o.zero_grad()
        w.grad = torch.ones_like(w)  # Adam turns this into a constant step of lr per iteration
        o.step()
    moves[name] = (w0 - w.detach())[inner].mean().item()
print("6. mean move, 300 steps of lr 2e-5 (fp32 = 6.0e-3):", "  ".join(f"{k} {v:.2e}" for k, v in moves.items()))
assert abs(moves["sr"] / moves["fp32"] - 1) < 0.05, moves
assert abs(moves["eco_sr"] / moves["fp32"] - 1) < 0.05, moves
# round-to-nearest ECO repays its debt through a ~10-step memory, so at this grid it barely moves
print(f"   eco (round to nearest) moves {moves['eco'] / moves['fp32']:.0%} of fp32: recorded, not asserted")

# 7. ECO with stochastic rounding cancels rounding noise: under a noisy gradient the 4-bit latent stays
#    closer to the fp32 trajectory than plain SR does (in-range weights, distance in grid steps)
torch.manual_seed(4)
g_fixed = torch.randn(128, 128, device=dev)
final = {}
for name, kw in (("fp32", {}), ("sr", dict(lat_bits=4)), ("eco_sr", dict(lat_bits=4, lat_round="eco_sr"))):
    torch.manual_seed(5)
    w = torch.nn.Parameter(torch.randn(128, 128, device=dev) * 0.02)
    o = LowBitAdamW([w], lr=2e-5, regrid_tol=10.0, **kw)
    torch.manual_seed(6)                                       # same gradient noise for every arm
    for _ in range(400):
        w.grad = g_fixed + 3 * torch.randn_like(g_fixed)
        o.step()
    final[name] = w.detach().clone()
    if "s" in o.state[w]:
        s = o.state[w]["s"]
inner = (final["fp32"] / s).abs() < 5
dist = {k: ((final[k] - final["fp32"])[inner].pow(2).mean().sqrt() / s).item() for k in ("sr", "eco_sr")}
print(f"7. rms distance from fp32 after 400 noisy steps, in grid steps: sr {dist['sr']:.2f}, "
      f"eco_sr {dist['eco_sr']:.2f}")
assert dist["eco_sr"] < 0.8 * dist["sr"], dist

# 8. 4-bit states: v never quantizes to zero; m keeps sign; stochastic m is unbiased
x = torch.randn(10_000, device=dev) * torch.logspace(-4, 0, 10_000, device=dev)
assert (fake_quant_v(x ** 2) > 0).all()
mq = fake_quant_m(x)
assert ((mq == 0) | (mq.sign() == x.sign())).all()
rel = ((mq - x).norm() / x.norm()).item()
assert rel < 0.2, rel
m = torch.full((128 * 400,), 0.005, device=dev)
m.view(-1, 128)[:, 0] = 1.0                                   # small entries at 0.5% of the block max
ratio = (torch.stack([fake_quant_m(m, mode="sr") for _ in range(50)]).mean(0).view(-1, 128)[:, 1:].mean() / 0.005).item()
assert abs(ratio - 1) < 0.05, ratio
print(f"8. 4-bit m relative error {rel:.3f}; v never 0; stochastic m unbiased (E[q]/m = {ratio:.3f})")

# 9. v per row: one second moment per output row, equal to the row mean of g^2 under the same EMA
w = torch.nn.Parameter(torch.randn(16, 32, device=dev))
o = LowBitAdamW([w], lr=1e-3, v_row=True)
v_ref = torch.zeros(16, 1, device=dev)
for t in range(5):
    w.grad = torch.randn_like(w)
    v_ref = 0.95 * v_ref + 0.05 * w.grad.square().mean(1, keepdim=True)
    o.step()
assert o.state[w]["v"].shape == (16, 1) and torch.allclose(o.state[w]["v"], v_ref, atol=1e-7)
print("9. v_row: shape (rows, 1), matches the row-mean EMA: ok")

# 10. beta1 = 0 stores no first moment; the step is lr * g / sqrt(v_hat)
w = torch.nn.Parameter(torch.zeros(8, 8, device=dev))
o = LowBitAdamW([w], lr=1e-2, betas=(0.0, 0.95))
w.grad = torch.full_like(w, 3.0)
o.step()
assert "m" not in o.state[w] and torch.allclose(w, torch.full_like(w, -1e-2), atol=1e-6)
print("10. beta1 = 0: no m stored, step = lr * sign-normalized gradient: ok")

# 11. bits accounting (training state per ternary weight; gradient excluded)
P = lambda: [torch.nn.Parameter(torch.zeros(512, 512, device=dev))]  # noqa: E731
cases = {"fp32 AdamW": dict(), "lat4 + m4 + v4": dict(lat_bits=4, state_bits=4),
         "lat8 + m4 + v4": dict(lat_bits=8, state_bits=4), "lat8, no m, v per row": dict(lat_bits=8, betas=(0.0, 0.95), v_row=True),
         "lat6 eco_sr + m4": dict(lat_bits=6, lat_round="eco_sr", m_bits=4)}
print("11. bits/weight at in_features 512: " + ", ".join(
    f"{k} {LowBitAdamW(P(), **v).bits_per_weight():.2f}" for k, v in cases.items()))
assert abs(LowBitAdamW(P(), lat_bits=4, state_bits=4).bits_per_weight() - 12.25) < 1e-9

# 12. tracking: rho = grid step / mean update, code_change = share of latent codes moved this step
w, tgt = problem(128, 128)
o = LowBitAdamW([w], lr=1e-3, lat_bits=8)
run(o, w, tgt, 3)
o.track = True
run(o, w, tgt, 1)
lt = o.last_track
assert set(lt) == {"rho", "code_change"} and lt["rho"] > 0 and 0 <= lt["code_change"] <= 1, lt
assert not any(k.startswith("_") for k in o.state[w]), "tracking left temporaries in the state"
print(f"12. tracking: rho {lt['rho']}, code_change {lt['code_change']:.3f}")

# 13. train.py clip modes: global == clip_grad_norm_; none leaves grads alone; lag clips by the
#     previous step's norm and caps a tensor that spikes far above its running average
import types

from train import Clipper

net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)).to(dev)
args = types.SimpleNamespace(grad_clip=1.0, clip_mode="global", clip_cap=3.0)
for p in net.parameters():
    p.grad = torch.full_like(p, 2.0)
ref = [p.grad.clone() for p in net.parameters()]
total = torch.stack([r.norm() for r in ref]).norm()
gn = Clipper()(net, args)
assert torch.allclose(gn, total) and abs(torch.stack([p.grad.norm() for p in net.parameters()]).norm() - 1) < 1e-5
args.clip_mode = "none"
for p, r in zip(net.parameters(), ref):
    p.grad = r.clone()
Clipper()(net, args)
assert all(torch.equal(p.grad, r) for p, r in zip(net.parameters(), ref))
args.clip_mode = "lag"
c = Clipper()
for p, r in zip(net.parameters(), ref):
    p.grad = r.clone()
c(net, args)                                                   # step 1: no previous norm, no EMA: untouched
assert all(torch.equal(p.grad, r) for p, r in zip(net.parameters(), ref))
for p, r in zip(net.parameters(), ref):
    p.grad = r.clone()
c(net, args)                                                   # step 2: scaled by 1 / previous total norm
assert abs(torch.stack([p.grad.norm() for p in net.parameters()]).norm() - 1) < 1e-4
for i, (p, r) in enumerate(zip(net.parameters(), ref)):
    p.grad = r.clone() * (100 if i == 0 else 1)                # one tensor spikes 100x
ema0 = c.ema[0].item()
c(net, args)
assert list(net.parameters())[0].grad.norm().item() <= 3.0 * ema0 * (1.0 / c.prev.item()) * 100 + 1e-4
assert list(net.parameters())[0].grad.norm().item() < 0.05 * 100 * ref[0].norm().item()
print("13. clip modes: global matches clip_grad_norm_, none untouched, lag uses previous norm and caps spikes: ok")
print("ALL OK")
