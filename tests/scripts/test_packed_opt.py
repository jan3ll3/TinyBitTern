"""Checks that the real packed optimizer (tbt/packed_opt.py) equals the fp32 simulation (tbt/lowbit_opt.py).

  python test_packed_opt.py                 # CPU, about half a minute
  python test_packed_opt.py --device cuda   # only when the GPU is free
  python test_packed_opt.py --bench         # also print CPU time per step and transient memory
  python test_packed_opt.py --device cuda --gpu-bench   # also time the reference and the fast step on the GPU

Both sides get the same initial latent, the same gradient sequence, the same learning-rate schedule and
weight decay, and the same random seed. "Equal" below means bit for bit unless a tolerance is stated.
"""
import argparse
import math
import time

import torch

import tbt.lowbit_opt as lowbit_opt
from tbt.lowbit_opt import LowBitAdamW, _blocks, _round, _unblocks
from tbt.packed_opt import (PackedAdamW, PackedFP16State, PackedTernaryState, fused_available, pack4,
                            round_scale, sr_to_fp16, unpack4)
from tbt.quant import ternary_quant

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--bench", action="store_true")
ap.add_argument("--gpu-bench", action="store_true")
args = ap.parse_args()
dev = args.device
F32, BF16, F16 = torch.float32, torch.bfloat16, torch.float16
STEPS = 250


# ----------------------------------------------------------------------------------------------
# Shared inputs
# ----------------------------------------------------------------------------------------------

def make_problem(shape, steps=STEPS, seed=0, gscale=1e-3, peak=2e-3, push=0.0):
    """Initial latent, gradients and LR schedule. Gradients are a fixed direction that fades plus noise,
    with a per-element magnitude spread over two decades so block scales differ and v has to follow a
    gradient that gets quieter. push > 0 adds a steady gradient that grows every |weight| (upward drift).
    Note the default LR makes one update about 8 grid steps: a stress setting, far rougher than training,
    where the simulation's docstring puts one update at 1/8 to 1/600 of a step."""
    gen = torch.Generator().manual_seed(seed)
    w0 = torch.randn(shape, generator=gen) * 0.02
    spread = 10 ** (torch.rand(shape, generator=gen) * 2 - 1.5)
    direction = torch.randn(shape, generator=gen)
    grads = [(gscale * (spread * (direction * 0.5 * 0.99 ** i + torch.randn(shape, generator=gen))
                        - push * torch.sign(w0))).to(dev) for i in range(steps)]
    lrs = [peak * min(1.0, (i + 1) / 20) * (0.55 + 0.45 * math.cos(math.pi * i / steps)) for i in range(steps)]
    return w0.to(dev), grads, lrs


def run_sim(w0, grads, lrs, wd, seed, lat_bits=8, betas=(0.9, 0.95), m_round="sr", pre_step=None):
    """The simulation on one tensor. Returns per-step snapshots."""
    p = torch.nn.Parameter(w0.clone())
    sim_bits = lat_bits if lat_bits in (32, 8, 6, 5, 4) else 8
    sim = LowBitAdamW([p], lr=lrs[0], betas=betas, eps=1e-8, weight_decay=wd, lat_bits=sim_bits,
                      grid="midrise", lat_round="sr", m_bits=4, m_round=m_round, v_bits=4, regrid_tol=0.05)
    if sim_bits != lat_bits:
        # the simulation's constructor rejects 10 bits by an assert only; its arithmetic is generic in n
        sim.lat_bits, sim.n = lat_bits, 2 ** (lat_bits - 1)
    torch.manual_seed(seed)
    out = []
    for g, lr in zip(grads, lrs):
        sim.param_groups[0]["lr"] = lr
        p.grad = g.clone()
        if pre_step is not None:
            pre_step()
        sim.step()
        st = sim.state[p]
        out.append(dict(p=p.detach().clone(), s=st["s"].clone() if "s" in st else None,
                        g_ref=st["g_ref"].clone() if "g_ref" in st else None,
                        m=st["m"].clone() if "m" in st else None, v=st["v"].clone(), regrids=sim.regrids))
    return out


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def compare_ternary(w0, grads, lrs, wd, seed, snaps, **kw):
    """Step a packed state through the same sequence and assert equality with the snapshots each step."""
    torch.manual_seed(seed)
    pk = PackedTernaryState.from_latent(w0, **kw)
    n = pk.numel
    for i, (g, lr) in enumerate(zip(grads, lrs)):
        pk.step(g, lr, wd)
        sn = snaps[i]
        p, s = sn["p"], sn["s"]
        assert torch.equal(pk.s, s), (i, "step size s")
        assert torch.equal(pk.codes.to(F32), torch.round(p / s - 0.5)), (i, "codes")
        assert torch.equal(pk.latent(), p), (i, "latent")
        assert torch.equal(pk.g_ref, sn["g_ref"]) and pk.regrids == sn["regrids"], (i, "g_ref / rebuild count")
        m, v = pk.moments()
        if sn["m"] is not None:
            assert rel_err(m, sn["m"]) <= 1e-6 and torch.equal(m, sn["m"]), (i, "m")
        assert rel_err(v, sn["v"]) <= 1e-6 and torch.equal(v, sn["v"]), (i, "v")
        tq, ts = ternary_quant(p)
        assert torch.equal(pk.ternary(), tq.to(torch.int8)), (i, "ternary()")
        assert torch.equal(pk.scale(), ts), (i, "scale()")
    assert pk.codes.dtype == (torch.int8 if pk.lat_bits <= 8 else torch.int16)
    assert int(pk.codes.min()) >= -pk.n and int(pk.codes.max()) <= pk.n - 1
    assert pk.m_q is None or (pk.m_q.dtype == torch.uint8 and pk.m_q.numel() * 2 == pk.nblocks * pk.block >= n)
    return pk


# ----------------------------------------------------------------------------------------------
# 0. packing primitives
# ----------------------------------------------------------------------------------------------
c = torch.randint(0, 16, (5, 128), dtype=torch.uint8)
assert pack4(c).shape == (5, 64) and torch.equal(unpack4(pack4(c)), c)
a = torch.cat([10 ** (torch.rand(4000) * 16 - 12), torch.tensor([1e-30, 6e-8, 1.0, 65504.0])]).view(-1, 1)
for dt in (BF16, F16):
    ok = (a > 1e-4) & (a < 6e4)                      # the range where fp16 has its full precision
    up, near = round_scale(a, dt, up=True), round_scale(a, dt, up=False)
    assert torch.equal(up.to(dt).float(), up) and torch.equal(near.to(dt).float(), near) and (near > 0).all()
    assert (up >= a.clamp(max=65504.0 if dt == F16 else 3e38)).all()
    ulp = 2 ** -7 if dt == BF16 else 2 ** -10
    assert (up / a - 1)[ok].max() <= ulp + 1e-6 and (near / a - 1)[ok].abs().max() <= ulp / 2 + 1e-6
    assert abs((near / a - 1)[ok].mean().item()) < ulp / 20, "nearest rounding should have no mean bias"
assert torch.equal(round_scale(a, F32, up=True), a)
print("0. 4-bit pack/unpack round-trips; 16-bit block scales: m rounds up (never below the block max), v to nearest")

# ----------------------------------------------------------------------------------------------
# 1. exact equality with the simulation (fp32 block scales, which is what the simulation computes)
# ----------------------------------------------------------------------------------------------
CASES = [
    # name,                                   shape,       lat_bits, wd,  problem kwargs
    ("64x96 (48 full blocks)",                (64, 96),    8, 0.1, {}),
    ("37x53 (size not a multiple of 128)",    (37, 53),    8, 0.1, {}),
    ("256x768 (multi-threaded kernels)",      (256, 768),  8, 0.1, {}),
    ("48x80, 10x LR and wd 0.5 (rebuilds)",   (48, 80),    8, 0.5, dict(peak=2e-2)),
    ("301 (1-D, 45 padding slots)",           (301,),      8, 0.0, {}),
    ("64x96, 6-bit latent",                   (64, 96),    6, 0.1, {}),
    ("64x96, 10-bit latent (int16 codes)",    (64, 96),   10, 0.1, {}),
]
print(f"1. packed state vs LowBitAdamW(lat 8 midrise sr, m4 sr, v4, regrid_tol 0.05), {STEPS} steps, every step:")
for k, (name, shape, bits, wd, pkw) in enumerate(CASES):
    w0, grads, lrs = make_problem(shape, seed=k, **pkw)
    snaps = run_sim(w0, grads, lrs, wd, seed=100 + k, lat_bits=bits)
    pk = compare_ternary(w0, grads, lrs, wd, 100 + k, snaps, lat_bits=bits, scale_dtype=F32)
    if "rebuilds" in name:
        assert pk.regrids >= 5, pk.regrids
    print(f"   {name:38s} codes, s, g_ref, m, v, ternary(), scale() equal; rebuilds {pk.regrids:2d}")

# other moment rules the simulation has: no first moment, round-to-nearest m
w0, grads, lrs = make_problem((64, 96), seed=20)
for label, kw in (("beta1 = 0 (no m stored)", dict(betas=(0.0, 0.95))), ("m round-to-nearest", dict(m_round="rtn"))):
    snaps = run_sim(w0, grads, lrs, 0.1, seed=120, **kw)
    pk = compare_ternary(w0, grads, lrs, 0.1, 120, snaps, scale_dtype=F32, **kw)
    assert (pk.m_q is None) == (kw.get("betas", (0.9,))[0] == 0)
    print(f"   {label:38s} equal")

# ----------------------------------------------------------------------------------------------
# 2. 16-bit block scales: equal to the simulation with exactly one change, the block scale rounded to 16 bits
# ----------------------------------------------------------------------------------------------

def patched_quantizers(dtype):
    """Copies of fake_quant_m / fake_quant_v from tbt/lowbit_opt.py with the block scale passed through
    round_scale(., dtype) (up for m, to nearest for v) and nothing else changed."""
    @torch.no_grad()
    def fq_m(m, block=128, mode="rtn", bits=4):
        b, pad = _blocks(m, block)
        a = round_scale(b.abs().amax(1, keepdim=True).clamp_min(1e-30), dtype, up=True)    # the one change
        n = 2 ** (bits - 1) - 1
        x = (b / a).abs()
        if mode == "sr":
            k = torch.floor(x.sqrt() * n).clamp(0, n - 1)
            lo, hi = (k / n).square(), ((k + 1) / n).square()
            up = torch.rand_like(x) < (x - lo) / (hi - lo)
            mag = torch.where(up, hi, lo)
        else:
            mag = (torch.round(x.sqrt() * n) / n).square()
        return _unblocks(b.sign() * mag * a, pad, m)

    @torch.no_grad()
    def fq_v(v, block=128, mode="rtn", bits=4):
        b, pad = _blocks(v.clamp_min(0).sqrt(), block)
        mx = round_scale(b.amax(1, keepdim=True).clamp_min(1e-30), dtype, up=False)       # the one change
        n = 2 ** bits
        k = (_round(b / mx * n, mode) - 1).clamp(0, n - 1)
        r = (k + 1) / n * mx
        return _unblocks(r.square(), pad, v)
    return fq_m, fq_v


# the copies are faithful: with dtype fp32 they return what the originals return
x = torch.randn(1000, device=dev) * 1e-3
fq_m, fq_v = patched_quantizers(F32)
for mode in ("sr", "rtn"):
    torch.manual_seed(3); r0 = lowbit_opt.fake_quant_m(x, mode=mode)   # noqa: E702
    torch.manual_seed(3); r1 = fq_m(x, mode=mode)                      # noqa: E702
    assert torch.equal(r0, r1)
assert torch.equal(lowbit_opt.fake_quant_v(x.square()), fq_v(x.square()))

orig = lowbit_opt.fake_quant_m, lowbit_opt.fake_quant_v
print("2. packed state with 16-bit block scales vs the simulation with its block scales rounded to 16 bits:")
try:
    for dt in (BF16, F16):
        lowbit_opt.fake_quant_m, lowbit_opt.fake_quant_v = patched_quantizers(dt)
        for k, (shape, wd, pkw) in enumerate((((64, 96), 0.1, {}), ((37, 53), 0.1, {}), ((48, 80), 0.5, dict(peak=2e-2)))):
            w0, grads, lrs = make_problem(shape, seed=30 + k, **pkw)
            snaps = run_sim(w0, grads, lrs, wd, seed=130 + k)
            pk = compare_ternary(w0, grads, lrs, wd, 130 + k, snaps, scale_dtype=dt)
            assert pk.m_scale.dtype == dt and pk.v_scale.dtype == dt
        print(f"   {str(dt):15s} equal on 3 shapes, {STEPS} steps each")
finally:
    lowbit_opt.fake_quant_m, lowbit_opt.fake_quant_v = orig

# ----------------------------------------------------------------------------------------------
# 3. 16-bit block scales against the UNCHANGED simulation. Not bit-equal: the simulation never rounds its
#    scales, a rounded scale changes a few rounding decisions, and the two runs then drift apart. So a
#    statistical check, 250 steps on a 128x256 matrix, at three gradient magnitudes because fp16 is
#    coarse below 1e-5. Stated tolerances, all against the simulation on the same seed:
#      a. mean |latent change| per step, over the steps without a grid rebuild, within 1%
#      b. final absmean within 0.5%
#      c. RMS distance to a plain fp32 AdamW run within 2% of the simulation's own distance
#      d. ternary disagreement and latent RMS distance below 0.75x what a second seed of the simulation shows
#    Seed-to-seed spread of a-c in the simulation itself is about 0.3%.
#    Asserted for bf16 (the default) at all three magnitudes and for fp16 at 1e-3; fp16 below that is
#    printed only, to show where it departs.
# ----------------------------------------------------------------------------------------------

def path_and_final(step_fn, st, n):
    """Mean |latent change| per step over the steps without a grid rebuild (a rebuild re-rounds every
    weight, which would make this a count of rebuilds), and the final latent."""
    tot, cnt, prev = 0.0, 0, st.latent()
    for i in range(n):
        before = st.regrids
        step_fn(i)
        cur = st.latent()
        if st.regrids == before:
            tot, cnt = tot + (cur - prev).abs().mean().item(), cnt + 1
        prev = cur
    return tot / max(cnt, 1), prev


print("3. 16-bit block scales vs the unchanged simulation (statistical):")
print("   grad    block      step     absmean  dist to fp32   ternary disagree   latent RMS dist")
print("   scale   scales     size     ratio    AdamW ratio    (2nd-seed floor)   (2nd-seed floor)")
for gscale in (1e-3, 1e-6, 1e-8):
    w0, grads, lrs = make_problem((128, 256), seed=40, gscale=gscale)
    pf = torch.nn.Parameter(w0.clone())
    adamw = LowBitAdamW([pf], lr=lrs[0], weight_decay=0.1)          # lat_bits=32, state_bits=32: plain AdamW
    for g, lr in zip(grads, lrs):
        adamw.param_groups[0]["lr"], pf.grad = lr, g
        adamw.step()
    pf = pf.detach()
    other = run_sim(w0, grads, lrs, 0.1, seed=141)[-1]["p"]
    res = {}
    for dt in (F32, BF16, F16):                                       # F32 is bit-equal to the simulation (section 1)
        torch.manual_seed(140)
        pk = PackedTernaryState.from_latent(w0, scale_dtype=dt)
        res[dt] = path_and_final(lambda i: pk.step(grads[i], lrs[i], 0.1), pk, STEPS)
    path0, p0 = res[F32]
    t0, sc = ternary_quant(p0)
    rms = lambda x, y: ((x - y).square().mean().sqrt() / sc).item()  # noqa: E731
    floor_t, floor_d = (ternary_quant(other)[0] != t0).float().mean().item(), rms(other, p0)
    for dt in (BF16, F16):
        path, p = res[dt]
        ra, rb, rc = path / path0, (p.abs().mean() / p0.abs().mean()).item(), rms(p, pf) / rms(p0, pf)
        dis, dist = (ternary_quant(p)[0] != t0).float().mean().item(), rms(p, p0)
        checked = dt == BF16 or gscale >= 1e-3
        print(f"   {gscale:.0e}   {str(dt)[6:]:9s}  {ra:.4f}   {rb:.4f}   {rc:.4f}         "
              f"{dis:.4f} ({floor_t:.4f})    {dist:.4f} ({floor_d:.4f})   {'asserted' if checked else 'printed only'}")
        if checked:
            assert abs(ra - 1) <= 0.01 and abs(rb - 1) <= 0.005 and abs(rc - 1) <= 0.02, (gscale, dt, ra, rb, rc)
            assert dis <= 0.75 * floor_t and dist <= 0.75 * floor_d, (gscale, dt, dis, floor_t, dist, floor_d)

# ----------------------------------------------------------------------------------------------
# 4. stored bytes, by summing the real tensors
# ----------------------------------------------------------------------------------------------
w = torch.randn(512, 1536, device=dev) * 0.02
print("4. bytes per weight actually stored (512x1536 matrix; sum of tensor nbytes):")
for label, kw, want in (("lat8, bf16 block scales (default)", {}, 1 + 0.5 + 0.5 + 4 / 128),
                        ("lat8, fp16 block scales", dict(scale_dtype=F16), 1 + 0.5 + 0.5 + 4 / 128),
                        ("lat8, fp32 block scales", dict(scale_dtype=F32), 1 + 0.5 + 0.5 + 8 / 128),
                        ("lat6 (stored in int8)", dict(lat_bits=6), 1 + 0.5 + 0.5 + 4 / 128),
                        ("lat10 (stored in int16)", dict(lat_bits=10), 2 + 0.5 + 0.5 + 4 / 128),
                        ("lat8, no first moment", dict(betas=(0.0, 0.95)), 1 + 0.5 + 2 / 128)):
    st = PackedTernaryState.from_latent(w, **kw)
    st.step(torch.randn_like(w) * 1e-3, 1e-3, 0.1)      # the count is of what is held after a real step
    real = sum(t.numel() * t.element_size() for t in vars(st).values() if torch.is_tensor(t))
    assert real == st.nbytes() and abs(st.bytes_per_weight() - want) < 1e-4, (label, st.bytes_per_weight(), want)
    assert not any(torch.is_tensor(t) and t.is_floating_point() and t.numel() > st.nblocks
                   for t in vars(st).values()), "a float tensor larger than the block scales is kept"
    print(f"   {label:34s} {st.bytes_per_weight():.4f}  (fp32 AdamW: 12)")
emb = PackedFP16State.from_tensor(w)
assert abs(emb.bytes_per_weight() - (2 + 1 + 4 / 128)) < 1e-4
print(f"   {'fp16 weight + m4 + v4 (embedding)':34s} {emb.bytes_per_weight():.4f}")

# ----------------------------------------------------------------------------------------------
# 5. optimizer wrapper and checkpoint round trip
# ----------------------------------------------------------------------------------------------
shapes = [(64, 96), (37, 53), (32, 40)]
probs = [make_problem(s, steps=40, seed=50 + i) for i, s in enumerate(shapes)]
torch.manual_seed(7)
opt = PackedAdamW.from_latents([p[0] for p in probs], lr=1e-3, weight_decay=[0.1, 0.1, 0.0])
torch.manual_seed(7)
solo = [PackedTernaryState.from_latent(p[0]) for p in probs]
torch.manual_seed(8)
for i in range(20):
    opt.lr = probs[0][2][i]
    opt.step([p[1][i] for p in probs])
torch.manual_seed(8)
for i in range(20):
    for st, p, wd in zip(solo, probs, (0.1, 0.1, 0.0)):
        st.step(p[1][i], probs[0][2][i], wd)
assert all(torch.equal(a.codes, b.codes) and torch.equal(a.m_q, b.m_q) for a, b in zip(opt.states, solo))
sd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in opt.states[0].state_dict().items()}
torch.manual_seed(9)
opt.states[0].step(probs[0][1][20], 1e-3, 0.1)
after = opt.states[0].codes.clone()
opt.states[0].load_state_dict(sd)
torch.manual_seed(9)
opt.states[0].step(probs[0][1][20], 1e-3, 0.1)
assert torch.equal(opt.states[0].codes, after)
g = probs[0][1][21].clone()
opt.states[0].step(g, 1e-3, 0.1, consume_grad=True)       # allowed to overwrite g
print(f"5. PackedAdamW over {len(shapes)} tensors == the same states stepped one by one; state_dict round-trips; "
      f"{opt.bytes_per_weight():.3f} bytes/weight")

# ----------------------------------------------------------------------------------------------
# 6. fp16 embedding state
# ----------------------------------------------------------------------------------------------
# 6a. stochastic rounding to fp16 is unbiased and only ever returns one of the two neighbours
gen = torch.Generator().manual_seed(60)
x = torch.cat([torch.randn(1500, generator=gen) * 0.02, torch.randn(300, generator=gen) * 1e-6,
               torch.randn(200, generator=gen) * 30, torch.tensor([0.0, 0.5, -0.25, 1e-9, -1e-9])]).to(dev)
h = x.abs().to(F16)
ulp = (torch.nextafter(h, torch.full_like(h, float("inf"))) - h).float()
ulp = torch.maximum(ulp, (h - torch.nextafter(h, torch.full_like(h, -float("inf")))).float())
trials = 4000
torch.manual_seed(61)
r = sr_to_fp16(x.expand(trials, -1).contiguous())
assert r.dtype == F16 and ((r.float() - x).abs() < ulp * 1.0001).all(), "not a neighbouring fp16 value"
exact = x.to(F16).float() == x
assert exact.sum() >= 3 and (r[:, exact].float() == x[exact]).all(), "representable values must not move"
bias = (r.float().mean(0, dtype=torch.float64) - x.double()) / ulp
z = bias.abs() / (0.5 / math.sqrt(trials))       # per-draw std is at most 0.5 ulp
assert z.max() < 6 and bias.mean().abs() < 6 * 0.5 / math.sqrt(trials * x.numel()), (z.max().item(), bias.mean().item())
print(f"6a. sr_to_fp16 unbiased: {x.numel()} values x {trials} draws, worst mean error {bias.abs().max():.4f} ulp "
      f"(6 sigma = {6 * 0.5 / math.sqrt(trials):.4f}), mean over values {bias.mean():+.5f} ulp")

# 6b. moments equal LowBitAdamW(lat_bits=32, m4 sr, v4); weights stay within the rounding random walk of fp32
# (the weight rounding draws from its own generator here, so the moments see the simulation's random stream;
#  chunk=512 processes the tensor in pieces, which on CPU draws the same stream piecewise)
for shape, chunk in (((96, 64), None), ((37, 53), None)) + ((((96, 64), 512), ((37, 53), 512)) if dev == "cpu" else ()):
    w0, grads, lrs = make_problem(shape, seed=62)
    snaps = run_sim(w0, grads, lrs, 0.0, seed=162, lat_bits=32)
    torch.manual_seed(162)
    st = PackedFP16State.from_tensor(w0, scale_dtype=F32, chunk=chunk,
                                     w_generator=torch.Generator(device=dev).manual_seed(1))
    for i, (g, lr) in enumerate(zip(grads, lrs)):
        st.step(g, lr, 0.0)
        m, v = st.moments()
        assert torch.equal(m, snaps[i]["m"]) and torch.equal(v, snaps[i]["v"]), (i, "embedding moments")
    d = st.weight().float() - snaps[-1]["p"]
    # fp16 ulp at the largest magnitude each weight had along the way (an upper bound on its ulp at any step)
    big = torch.stack([w0.abs()] + [sn["p"].abs() for sn in snaps]).amax(0)
    u = 2.0 ** (torch.floor(torch.log2(big.clamp_min(2.0 ** -14))) - 10)
    rms_ulp = (d / u).square().mean().sqrt().item()
    mean_ulp = (d / u).mean().item()
    # each step adds at most 0.5 ulp std of rounding error; they add in quadrature over STEPS steps
    assert st.w.dtype == F16 and rms_ulp < 0.5 * math.sqrt(STEPS + 1), rms_ulp
    assert abs(mean_ulp) < 5 * rms_ulp / math.sqrt(d.numel()), (mean_ulp, rms_ulp)
    print(f"6b. fp16 weight state {shape}, chunk {chunk}: m and v equal the simulation (lat_bits=32) every step; after {STEPS} steps the "
          f"fp16 weights are {rms_ulp:.1f} ulp RMS from fp32 (bound {0.5 * math.sqrt(STEPS + 1):.1f}), mean {mean_ulp:+.2f} ulp")

# ----------------------------------------------------------------------------------------------
# 7. chunked ternary step (bounded transient memory). It draws random numbers in a different order, so it
#    is to the simulation what a second seed is: v must still be bit-equal (no randomness in v), and the
#    run must sit inside the simulation's own seed-to-seed spread. Tolerances as in section 3 (a-c), plus:
#    no further from the simulation than 1.15x a second seed of the simulation, and the rebuild count
#    within 1 of the simulation's.
#    The chunked step rebuilds one step after the simulation would, from the codes before that step's
#    update. Asserted where one update is a fraction of a grid step, as in training (no rebuild; rebuilds
#    from upward drift; rebuilds from downward drift). The two stress settings, where one update is 8 and
#    80 grid steps and the absmean moves several percent per step, are printed only.
# ----------------------------------------------------------------------------------------------
def deferred_vs_sim(title, col, **state_kw):
    print(title)
    print("   case                              step     absmean  dist to fp32   ternary disagree   rebuilds")
    print(f"                                     size     ratio    AdamW ratio    (2nd-seed floor)   {col} / simulation")
    for label, pkw, wd, checked in (
            ("LR 2e-4, no rebuild", dict(peak=2e-4), 0.1, True),
            ("LR 3e-5, weights pushed outward", dict(peak=3e-5, push=3.0), 0.1, True),
            ("LR 3e-5, wd 30 (weights shrink)", dict(peak=3e-5), 30.0, True),
            ("stress: LR 2e-3", {}, 0.1, False),
            ("stress: LR 2e-2, wd 0.5", dict(peak=2e-2), 0.5, False)):
        w0, grads, lrs = make_problem((128, 256), seed=70, **pkw)
        pf = torch.nn.Parameter(w0.clone())
        adamw = LowBitAdamW([pf], lr=lrs[0], weight_decay=wd)
        for g, lr in zip(grads, lrs):
            adamw.param_groups[0]["lr"], pf.grad = lr, g
            adamw.step()
        pf = pf.detach()
        snaps = run_sim(w0, grads, lrs, wd, seed=170)
        other = run_sim(w0, grads, lrs, wd, seed=171)[-1]["p"]
        torch.manual_seed(170)
        whole = PackedTernaryState.from_latent(w0, scale_dtype=F32)
        path0, p0 = path_and_final(lambda i: whole.step(grads[i], lrs[i], wd), whole, STEPS)
        assert torch.equal(p0, snaps[-1]["p"])
        torch.manual_seed(170)
        pk = PackedTernaryState.from_latent(w0, scale_dtype=F32, **state_kw)

        def one_step(i):
            pk.step(grads[i], lrs[i], wd)
            assert torch.equal(pk.moments()[1], snaps[i]["v"]), (label, i, "v")
            assert int(pk.codes.min()) >= -pk.n and int(pk.codes.max()) <= pk.n - 1

        path, p = path_and_final(one_step, pk, STEPS)
        t0, sc = ternary_quant(p0)
        rms = lambda x, y: ((x - y).square().mean().sqrt() / sc).item()  # noqa: E731
        floor_t = (ternary_quant(other)[0] != t0).float().mean().item()
        ra, rb, rc = path / path0, (p.abs().mean() / p0.abs().mean()).item(), rms(p, pf) / rms(p0, pf)
        dis = (ternary_quant(p)[0] != t0).float().mean().item()
        print(f"   {label:32s}  {ra:.4f}   {rb:.4f}   {rc:.4f}         {dis:.4f} ({floor_t:.4f})    "
              f"{pk.regrids} / {snaps[-1]['regrids']}   {'asserted' if checked else 'printed only'}")
        if checked:
            assert abs(ra - 1) <= 0.01 and abs(rb - 1) <= 0.005 and abs(rc - 1) <= 0.02, (label, ra, rb, rc)
            assert dis <= 1.15 * floor_t and abs(pk.regrids - snaps[-1]["regrids"]) <= 1, (label, dis, floor_t, pk.regrids)
        tq, ts = ternary_quant(pk.latent())
        assert torch.equal(pk.ternary(), tq.to(torch.int8)) and abs(pk.scale().item() / ts.item() - 1) <= 1e-6


deferred_vs_sim("7. chunked step (chunk 4096 on 128x256 = 8 chunks) vs the simulation (statistical; v bit-equal):",
                "chunked", chunk=4096)

# ----------------------------------------------------------------------------------------------
# 8. optional: CPU time per step and transient memory
# ----------------------------------------------------------------------------------------------
if args.bench:
    from torch.profiler import ProfilerActivity, profile

    def peak_alloc(fn):
        """Peak of live bytes allocated inside fn, from the profiler's allocation events (CPU allocator)."""
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            fn()
        ev = sorted((e.start_ns(), e.nbytes()) for e in prof.profiler.kineto_results.events() if e.name() == "[memory]")
        cur = peak = 0
        for _, nbytes in ev:
            cur += nbytes
            peak = max(peak, cur)
        return peak

    def median_ms(fn, reps=30, warm=5):
        ts = []
        for i in range(reps + warm):
            t0 = time.perf_counter()
            fn(i)
            ts.append(time.perf_counter() - t0)
        return sorted(ts[warm:])[reps // 2] * 1e3

    print(f"8. CPU ({torch.get_num_threads()} threads), one step on one matrix, median of 30 after 5 warm-up, "
          "bf16 block scales.")
    print("   Transient = peak of bytes allocated during the step, in fp32 copies of the tensor (4 bytes x weights).")
    for shape in ((512, 1536), (2048, 2048), (50257, 512)):
        n = shape[0] * shape[1]
        gen = torch.Generator().manual_seed(80)
        w0 = torch.randn(shape, generator=gen) * 0.02
        gs = [torch.randn(shape, generator=gen) * 1e-3 for _ in range(3)]
        p = torch.nn.Parameter(w0.clone())
        sim = LowBitAdamW([p], lr=1e-3, weight_decay=0.1, lat_bits=8, m_bits=4, m_round="sr", v_bits=4)

        def sim_step(i):
            p.grad = gs[i % 3]
            sim.step()

        rows = [("simulation (keeps 3 fp32 copies)", sim_step, 12.0)]
        arms = [("packed, whole tensor", PackedTernaryState.from_latent(w0)),
                ("packed, chunk 2^20", PackedTernaryState.from_latent(w0, chunk=1 << 20)),
                ("packed, chunk 2^16", PackedTernaryState.from_latent(w0, chunk=1 << 16)),
                ("fp16 weight, chunk 2^20", PackedFP16State.from_tensor(w0)),
                ("fp16 weight, whole tensor", PackedFP16State.from_tensor(w0, chunk=None))]
        for name, st in arms:
            rows.append((name, lambda i, st=st: st.step(gs[i % 3], 1e-3, 0.1), st.bytes_per_weight()))
        print(f"   {shape} = {n / 1e6:.2f}M weights")
        base = None
        for name, fn, stored in rows:
            ms = median_ms(fn, reps=30 if n < 1e7 else 7, warm=5 if n < 1e7 else 2)
            base = base or ms
            peak = peak_alloc(lambda: fn(0)) / (4 * n)
            print(f"      {name:34s} {ms:8.1f} ms  ({ms / base:4.2f}x sim)  {n / ms / 1e3:5.0f}M weights/s   "
                  f"stored {stored:5.2f} B/w   transient {peak:5.2f} copies = {peak * 4 * n / 2 ** 20:7.1f} MiB")
        del rows, arms, sim, p, gs

# ----------------------------------------------------------------------------------------------
# 9. fast step (fast=True). Three statements, each tested separately:
#    a. Its rules are the chunked step's (rebuild one step after the drift is seen), so against the
#       simulation it is tested like section 7, with the same tolerances. On CPU this runs the plain
#       deferred step; on CUDA the fused kernel with its own (Philox) random numbers.
#    b. On CUDA the fused kernel, given torch's random numbers in the plain path's order, equals the plain
#       deferred step bit for bit in everything stored, every step (`am` to 1e-6: it is summed differently).
#    c. The kernel's own random numbers round without bias, with the variance stochastic rounding should
#       have, uncorrelated between the latent and m and between steps; runs are reproducible from the
#       state_dict.
# ----------------------------------------------------------------------------------------------
on_kernel = fused_available(dev)
deferred_vs_sim(f"9a. fast step ({'fused kernel, Philox numbers' if on_kernel else 'plain deferred step; the fused kernel needs CUDA'}) "
                "vs the simulation (statistical; v bit-equal):", "fast", fast=True)


def twin_gens(seed):
    return [torch.Generator(device=dev).manual_seed(seed) for _ in range(2)]


if not on_kernel:
    print("9b-9e. fused kernel: skipped (run with --device cuda)")
else:
    STORED = ("codes", "s", "g_ref", "m_q", "m_scale", "v_q", "v_scale")

    def same(a, b, keys):
        for k in keys:
            x, y = getattr(a, k), getattr(b, k)
            if not ((x is None and y is None) or torch.equal(x, y)):
                return k
        return None

    print("9b. fused kernel with torch's random numbers vs the plain deferred step, every step, everything stored:")
    FCASES = CASES + [
        ("64x96, no first moment",            (64, 96), 8, 0.1, {}, dict(betas=(0.0, 0.95))),
        ("64x96, m rounded to nearest",       (64, 96), 8, 0.1, {}, dict(m_round="rtn")),
        ("64x96, fp32 block scales",          (64, 96), 8, 0.1, {}, dict(scale_dtype=F32)),
        ("1536x512, LR 2e-4 (training-like)", (1536, 512), 8, 0.1, dict(peak=2e-4, steps=60), {}),
    ]
    for k, case in enumerate(FCASES):
        name, shape, bits, wd, pkw = case[:5]
        kw = case[5] if len(case) > 5 else {}
        w0, grads, lrs = make_problem(shape, seed=90 + k, **pkw)
        ga, gb = twin_gens(190 + k)
        A = PackedTernaryState.from_latent(w0, lat_bits=bits, generator=ga, fast=True, fast_rng="torch", **kw)
        B = PackedTernaryState.from_latent(w0, lat_bits=bits, generator=gb, fast=True, fused=False, **kw)
        kernel_steps = 0
        for i, (g, lr) in enumerate(zip(grads, lrs)):
            kernel_steps += not A.pending_rebuild        # (the flag is current: _read_drift() ran after the last step)
            A.step(g, lr, wd)
            B.step(g, lr, wd)
            A._read_drift()
            assert same(A, B, STORED) is None, (name, i, same(A, B, STORED))
            assert A.regrids == B.regrids and A.pending_rebuild == B.pending_rebuild, (name, i, "rebuild")
            assert abs(A.am.item() / B.am.item() - 1) <= 1e-6, (name, i, "am")
            tern = A.ternary()                        # fused: ternary_quant's formula per weight
            assert torch.equal(tern, (A.latent() / A.scale()).round().clamp(-1, 1).to(torch.int8)), (name, i, "ternary()")
            A.fused = False                           # the integer-threshold version, on the same state
            assert torch.equal(tern, A.ternary()), (name, i, "ternary(), fused vs plain")
            A.fused = None
            assert torch.equal(tern, B.ternary()), (name, i, "ternary()")
        assert kernel_steps + A.regrids == len(grads) and kernel_steps > 0
        print(f"   {name:38s} equal; {kernel_steps} steps in the kernel, {A.regrids} rebuilds in plain PyTorch")

    print("9c. fused fp16-weight kernel with torch's random numbers vs the plain step (chunk=None), every step:")
    for name, shape, wd, kw in (("96x64", (96, 64), 0.0, {}), ("37x53, wd 0.1", (37, 53), 0.1, {}),
                                ("512x256", (512, 256), 0.0, {}), ("96x64, no first moment", (96, 64), 0.0, dict(betas=(0.0, 0.95))),
                                ("96x64, m rounded to nearest", (96, 64), 0.0, dict(m_round="rtn")),
                                ("96x64, fp32 block scales", (96, 64), 0.0, dict(scale_dtype=F32))):
        w0, grads, lrs = make_problem(shape, seed=95)
        (ga, gb), (wa, wb) = twin_gens(195), twin_gens(196)
        A = PackedFP16State.from_tensor(w0, generator=ga, w_generator=wa, fast=True, fast_rng="torch", **kw)
        B = PackedFP16State.from_tensor(w0, generator=gb, w_generator=wb, chunk=None, **kw)
        for i, (g, lr) in enumerate(zip(grads, lrs)):
            A.step(g, lr, wd)
            B.step(g, lr, wd)
            assert same(A, B, ("w",) + STORED[3:]) is None, (name, i, same(A, B, ("w",) + STORED[3:]))
        print(f"   {name:38s} equal ({len(grads)} steps)")

    # 9d. the kernel's own random numbers. A float64 re-computation of the update gives, for every weight, the
    # position x its code is rounded around and the first moment before re-quantization. Stochastic rounding
    # to floor(x) + Bernoulli(frac(x)) leaves a residual of mean 0 and variance frac (1 - frac).
    def zstat(res, var, ok):
        res, var = res[ok], var[ok]
        return (res.sum() / var.sum().sqrt()).item(), (res.square().sum() / var.sum()).item()

    torch.manual_seed(97)
    shape = (512, 1024)
    N = shape[0] * shape[1]
    w0 = torch.randn(shape, device=dev) * 0.02
    st = PackedTernaryState.from_latent(w0, fast=True)
    lr, wd, (b1, b2), nlev = 2e-4, 0.1, st.betas, st.n
    zs, vr, cross, lag, prev = [], [], [], [], None
    for t in range(1, 7):
        g = torch.randn(shape, device=dev) * 1e-3 * 10 ** (torch.rand(shape, device=dev) * 2 - 1.5)
        m, v = st.moments()
        j, sv = st.codes.double(), float(st.s)
        m2 = b1 * m.double() + (1 - b1) * g.double()
        v2 = b2 * v.double() + (1 - b2) * g.double().square()
        upd = -lr * (m2 / (1 - b1 ** t)) / ((v2 / (1 - b2 ** t)).sqrt() + st.eps)
        x = ((j + 0.5) * sv * (1 - lr * wd) + upd) / sv - 0.5
        st.step(g, lr, wd)
        fl = x.floor()
        f = x - fl
        r_lat = st.codes.double() - x
        ok = (fl >= -nlev) & (fl + 1 <= nlev - 1)
        z, q = zstat(r_lat, f * (1 - f), ok)
        zs.append(z), vr.append(q)
        sc = st.m_scale.double().repeat_interleave(st.block).view(shape)
        xm = m2.abs() / sc
        kk = (xm.sqrt() * 7).floor().clamp(0, 6)
        lo, hi = (kk / 7).square(), ((kk + 1) / 7).square()
        fm = (xm - lo) / (hi - lo)
        r_m = (st.moments()[0].double().abs() / sc - xm) / (hi - lo)
        z, q = zstat(r_m, fm * (1 - fm), torch.ones_like(ok))
        zs.append(z), vr.append(q)
        cross.append(torch.corrcoef(torch.stack((r_lat[ok], r_m[ok])))[0, 1].item())
        if prev is not None:
            both = ok & prev[1]
            lag.append(torch.corrcoef(torch.stack((r_lat[both], prev[0][both])))[0, 1].item())
        prev = (r_lat, ok)
    assert st.regrids == 0
    lim = 6 / math.sqrt(N)
    assert max(abs(z) for z in zs) < 5, zs
    assert max(abs(q - 1) for q in vr) < 0.02, vr
    assert max(abs(c) for c in cross + lag) < lim, (cross, lag)
    print(f"9d. in-kernel random numbers, {N} weights x 6 steps: mean rounding error of latent and m within "
          f"{max(abs(z) for z in zs):.1f} sigma of 0 (limit 5); variance {min(vr):.3f} to {max(vr):.3f} of the expected; "
          f"correlation latent-m and step-to-step at most {max(abs(c) for c in cross + lag):.4f} (limit {lim:.4f})")

    #     fp16 weights: a pure decay step moves every weight off the fp16 grid; the mean must not move
    torch.manual_seed(98)
    we = torch.randn(shape, device=dev) * 0.02
    em = PackedFP16State.from_tensor(we, fast=True)
    w_before = em.w.double()
    em.step(torch.zeros(shape, device=dev), 1e-3, 3.7)
    target = (w_before.float() * (1 - 1e-3 * 3.7)).double()      # the fp32 value that was rounded
    h = target.abs().float().to(F16)             # spacing just above the magnitude: the larger one at a power of two
    ulp = (torch.nextafter(h, torch.full_like(h, float("inf"))) - h).double()
    res = (em.w.double() - target) / ulp
    assert res.abs().max() <= 1.0001 and abs(res.mean().item()) < 6 * 0.5 / math.sqrt(N), (res.abs().max(), res.mean())
    print(f"     fp16 weights after a pure decay step: every weight on a neighbouring fp16 value, mean error "
          f"{res.mean().item():+.5f} ulp (6 sigma = {6 * 0.5 / math.sqrt(N):.5f})")

    #     reproducible: the Philox key and the pending-rebuild flag travel in the state_dict
    w0, grads, lrs = make_problem((64, 96), seed=99, steps=80)
    ga, gb = twin_gens(199)
    A = PackedTernaryState.from_latent(w0, generator=ga, fast=True)
    for g, lr in zip(grads[:40], lrs[:40]):
        A.step(g, lr, 0.1)
    sd = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in A.state_dict().items()}
    B = PackedTernaryState.from_latent(w0, generator=gb, fast=True)
    B.load_state_dict(sd)
    gb.set_state(ga.get_state())
    C = PackedTernaryState.from_latent(w0, generator=torch.Generator(device=dev).manual_seed(5), fast=True)
    for i, (g, lr) in enumerate(zip(grads, lrs)):
        if i >= 40:
            A.step(g, lr, 0.1)
            B.step(g, lr, 0.1)
        C.step(g, lr, 0.1)
    A._read_drift(), B._read_drift()
    assert same(A, B, STORED) is None and A.seed == B.seed and A.regrids == B.regrids > 0
    assert C.seed != A.seed and not torch.equal(C.codes, A.codes)
    print(f"     a run resumed from its state_dict continues identically (40 + 40 steps, {A.regrids} rebuilds); "
          "another seed gives another run")

    # 9e. stored bytes are unchanged and a fused step allocates nothing weight-sized
    from tbt.packed_opt import _SCRATCH
    w0 = torch.randn(1536, 512, device=dev) * 0.02
    g = torch.randn(1536, 512, device=dev) * 1e-3
    for name, st in (("ternary", PackedTernaryState.from_latent(w0, fast=True)), ("fp16 weight", PackedFP16State.from_tensor(w0, fast=True))):
        for _ in range(3):
            st.step(g, 2e-5, 0.1)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        st.step(g, 2e-5, 0.1)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        assert peak <= 4096 and torch.cuda.memory_allocated() == base, peak
        assert abs(st.bytes_per_weight() - (2.03125 if name == "ternary" else 3.03125)) < 1e-4
        print(f"9e. {name}: {st.bytes_per_weight():.5f} bytes per weight stored; a fused step on {st.numel / 1e6:.2f}M weights "
              f"allocates {peak} bytes")
    print(f"     shared scratch for the kernels' partial sums: {sum(b.numel() * 4 for b in _SCRATCH.values())} bytes in all")

# ----------------------------------------------------------------------------------------------
# 9f. the gradient as the trainer hands it over (G1/G2 of the low-bit plan): bf16 straight from the weight-gradient
#     matmul, the clip factor as `coef`, a `prescale` (the head's 1/n, K5), the norm asked for with `norm=True`.
#     Asserted, every step, everything stored: the step equals the old sequence g32 = g.float(); g32.mul_(prescale);
#     n = vector_norm(g32); g32.mul_(coef); step(g32) bit for bit,
#     on the plain paths (any device) and in the fused kernels (CUDA, torch's random numbers in the plain order); the
#     returned norm equals vector_norm(g32) exactly on the plain paths and to 2e-6 from the kernels' per-program sums.
#     With a DriftBank (one host copy per step for many states) the fused steps are unchanged.
# ----------------------------------------------------------------------------------------------
from tbt.packed_opt import DriftBank  # noqa: E402

STORED_ALL = ("codes", "s", "g_ref", "m_q", "m_scale", "v_q", "v_scale")


def old_sequence(g, coef, pre):
    g32 = g.float()
    if pre is not None:
        g32.mul_(pre)
    n = torch.linalg.vector_norm(g32)
    if coef is not None:
        g32.mul_(coef)
    return g32, n


def check_given(make, keys, steps, label, kernel_vs_plain):
    worst = 0.0
    for shape in ((64, 96), (37, 53)):
        torch.manual_seed(31)
        w0 = torch.randn(shape, device=dev) * 0.02
        A, B = make(w0, kernel_vs_plain)
        for i in range(steps):
            g = (torch.randn(shape, device=dev) * 1e-3 * (10 ** (i % 3))).to(BF16)
            coef = None if i % 4 == 0 else torch.tensor(0.3 + 0.1 * (i % 5), device=dev)
            pre = torch.tensor(1 / 4093, device=dev) if i % 3 == 1 else None    # the head's 1/n (K5)
            n = A.step(g, 2e-3, 0.1, consume_grad=True, coef=coef, norm=True, prescale=pre)
            g32, nref = old_sequence(g, coef, pre)
            B.step(g32, 2e-3, 0.1, consume_grad=True)
            for st in (A, B):
                if hasattr(st, "_read_drift"):
                    st._read_drift()
            for k in keys:
                assert torch.equal(getattr(A, k), getattr(B, k)), (label, shape, i, k)
            if kernel_vs_plain:
                worst = max(worst, abs(n.item() / nref.item() - 1))
            else:
                assert torch.equal(n, nref), (label, shape, i, "norm")
    assert worst <= 2e-6, (label, worst)
    print(f"   {label:58s} equal ({steps} steps x 2 shapes); norm {'within %.1e' % worst if kernel_vs_plain else 'bit-equal'}")


def tern_pair(w0, kernel):
    ga, gb = twin_gens(301)
    if kernel:
        return (PackedTernaryState.from_latent(w0, generator=ga, fast=True, fast_rng="torch"),
                PackedTernaryState.from_latent(w0, generator=gb, fast=True, fused=False))
    return (PackedTernaryState.from_latent(w0, generator=ga), PackedTernaryState.from_latent(w0, generator=gb))


def fp16_pair(w0, kernel):
    (ga, gb), (wa, wb) = twin_gens(302), twin_gens(303)
    kw = dict(fast=True, fast_rng="torch") if kernel else {}
    return (PackedFP16State.from_tensor(w0, generator=ga, w_generator=wa, chunk=None, **kw),
            PackedFP16State.from_tensor(w0, generator=gb, w_generator=wb, chunk=None))


print("9f. bf16 gradient + clip factor + norm, against widening, measuring and scaling first:")
check_given(tern_pair, STORED_ALL, 12, "ternary, plain step", False)
check_given(fp16_pair, ("w",) + STORED_ALL[3:], 8, "fp16 weight, plain step", False)
if on_kernel:
    check_given(tern_pair, STORED_ALL, 12, "ternary, fused kernel (reads bf16, takes coef and the norm)", True)
    check_given(fp16_pair, ("w",) + STORED_ALL[3:], 8, "fp16 weight, fused kernel", True)
    # a bank for the drift sums changes nothing: same states, same rebuild decisions, one host copy per step
    w0, grads, lrs = make_problem((64, 96), seed=304, steps=80)
    ga, gb = twin_gens(305)
    A = PackedTernaryState.from_latent(w0, generator=ga, fast=True)
    B = PackedTernaryState.from_latent(w0, generator=gb, fast=True)
    bank = DriftBank(3, dev)
    B.attach_drift_bank(bank, 2)
    for i, (g, lr) in enumerate(zip(grads, lrs)):
        A.step(g, lr, 0.1)
        B.step(g, lr, 0.1)
        if i % 3:                                     # a step without publish(): the next read publishes itself
            bank.publish()
    A._read_drift(), B._read_drift()
    assert same(A, B, STORED_ALL) is None and A.regrids == B.regrids > 0 and torch.equal(A.am, B.am)
    print(f"   drift sums through a DriftBank: equal over 80 steps ({A.regrids} rebuilds), with and without publish()")

# ----------------------------------------------------------------------------------------------
# 10. optional: GPU time of the update at the real shapes, reference step and fast step.
#     Random gradients, 20 warm-up steps, median of 50, a synchronize on both sides of each.
#     Run it only when the GPU is otherwise idle.
# ----------------------------------------------------------------------------------------------
if args.gpu_bench:
    assert dev.startswith("cuda"), "--gpu-bench needs --device cuda"
    SETS = {"full scale (d512 x 8)": ([((1536, 512), 8), ((512, 512), 8), ((3072, 512), 8), ((512, 1536), 8)], (50304, 512)),
            "d1024 x 16": ([((3072, 1024), 16), ((1024, 1024), 16), ((6144, 1024), 16), ((1024, 3072), 16)], (50304, 1024)),
            "d576 x 30": ([((1728, 576), 30), ((576, 576), 30), ((3072, 576), 30), ((576, 1536), 30)], (49152, 576))}

    def gpu_ms(fn, warm=20, n=50):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        first = (time.perf_counter() - t0) * 1e3
        for _ in range(warm - 1):
            fn()
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return ts[n // 2], ts[0], first

    def transient(fn):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / 2 ** 20

    print("10. GPU time of one update (median of 50, min in brackets; first call includes any kernel compile)")
    LR, WD = 2e-5, 0.1                        # an update of a fraction of a grid step: no rebuild during the timing
    for sname, (mats, emb_shape) in SETS.items():
        res = {}
        for fast in (False, True):
            torch.manual_seed(0)
            gen = torch.Generator(device=dev).manual_seed(1)
            pool = {sh: [torch.randn(sh, device=dev) * 1e-3 for _ in range(2)] for sh, _ in mats}
            states, gs = [], []
            for sh, cnt in mats:
                for i in range(cnt):
                    states.append(PackedTernaryState.from_latent(torch.randn(sh, device=dev) * 0.02, generator=gen, fast=fast))
                    gs.append(pool[sh][i % 2])

            def tern_step():
                for st, g in zip(states, gs):
                    st.step(g, LR, WD)

            med, lo, first = gpu_ms(tern_step)
            big = max(range(len(states)), key=lambda i: states[i].numel)
            tr = transient(lambda: states[big].step(gs[big], LR, WD))
            assert sum(st.regrids for st in states) == 0
            res["tern", fast] = (med, lo, first, tr, len(states), sum(st.numel for st in states), states[big].numel)
            del states, gs, pool
            if emb_shape is not None:
                emb = PackedFP16State.from_tensor(torch.randn(emb_shape, device=dev) * 0.02, generator=gen, fast=fast)
                ge = torch.randn(emb_shape, device=dev) * 1e-3
                med, lo, first = gpu_ms(lambda: emb.step(ge, LR, 0.0))
                res["emb", fast] = (med, lo, first, transient(lambda: emb.step(ge, LR, 0.0)), 1, emb.numel, emb.numel)
                del emb, ge
            torch.cuda.empty_cache()
        for kind in ("tern", "emb"):
            if (kind, False) not in res:
                continue
            (m0, l0, f0, t0_, cnt, nw, nbig), (m1, l1, f1, t1_, *_) = res[kind, False], res[kind, True]
            what = f"{cnt} ternary matrices, {nw / 1e6:.1f}M weights" if kind == "tern" else f"embedding, {nw / 1e6:.1f}M weights"
            print(f"   {sname:22s} {what:40s} reference {m0:7.2f} ms [{l0:7.2f}]   fast {m1:6.2f} ms [{l1:6.2f}]   "
                  f"{m0 / m1:5.1f}x   first call {f0:.0f} / {f1:.0f} ms   transient of the largest tensor "
                  f"({nbig / 1e6:.2f}M) {t0_:.1f} / {t1_:.2f} MiB")

print("all packed-optimizer checks passed")
