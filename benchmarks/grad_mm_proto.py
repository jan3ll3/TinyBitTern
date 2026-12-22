"""Integer backward matmuls, prototyped on real gradients: error against an fp64 reference and speed at step shapes.

    python benchmarks/grad_mm_proto.py --ckpt runs/bench20/m490/last.pt --data data_ts --json out.json

One training step of a trained checkpoint (lr 0: nothing changes) records the backward inputs of every layer kind
in three blocks: the output gradient dY [T, O], the kept activation codes q [T, I] and scales s [T], the weight
codes. For each, dX = dY W and dW = dY^T (q s) are formed:
  fp64        the reference (dY as recorded, W ternary * wscale, q * s), in fp64
  bf16        as the trainer runs them now (bf16 operands, fp32 accumulation, bf16 dX)
  int8 dX     dY quantized to int8 with a scale per token (constant along the reduction over O, so it factors out
              of the sum), rounded to nearest or stochastically; or a scale per token and block of O (it varies
              along the reduction: each block's exact int32 partial sum is scaled and added in fp32)
  int8 dW     the reduction runs over tokens, along which both dY's and the activations' scales vary. The
              activation scale s[t] is folded into dY (Z = dY * s, fp32), Z is quantized per output row o and block
              of tokens, and each block's exact int32 partial sum Zq^T q (q: the forward's integer codes, no new
              rounding) is scaled by that block's scale and added in fp32. One scale per o over all tokens is the
              coarse end of the same scheme.
Integer products: torch._int_mm (exact int32 accumulation). Metrics: relative error ||A - R|| / ||R||, cosine,
norm ratio ||A|| / ||R|| - 1 (bias), the fraction of nonzero values that quantized to 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tbt import lean as L                       # noqa: E402
from tbt import int_backward as IB              # noqa: E402
from tbt import real as R                       # noqa: E402

KINDS = {0: "down", 1: "gate_up", 2: "o", 3: "qkv"}     # backward order within a block


def quant(x, bits=8, stochastic=False, block=None, gen=None):
    """x [R, C] fp32 -> (int8 codes, scale [R, nblocks]) with a scale per row and block of `block` columns."""
    r, c = x.shape
    blk = c if block is None else block
    assert c % blk == 0
    xb = x.reshape(r, c // blk, blk)
    qmax = 2 ** (bits - 1) - 1
    sc = xb.abs().amax(-1).clamp(min=1e-30) / qmax
    v = xb / sc.unsqueeze(-1)
    if stochastic:
        v = torch.floor(v + torch.rand(v.shape, device=x.device, generator=gen))
    else:
        v = torch.round(v)
    return v.clamp(-qmax, qmax).to(torch.int8).reshape(r, c), sc


def int_mm_blocked(aq, asc, b, blk):
    """sum over blocks k of (aq[:, k] @ b[k, :]) * asc[:, k]: aq int8 [M, K], asc [M, K / blk], b int8 [K, N]."""
    m, k = aq.shape
    out = torch.zeros(m, b.shape[1], dtype=torch.float32, device=aq.device)
    for i in range(k // blk):
        p = torch._int_mm(aq[:, i * blk:(i + 1) * blk].contiguous(), b[i * blk:(i + 1) * blk].contiguous())
        out += p.float() * asc[:, i:i + 1]
    return out


def metrics(a, ref):
    a, ref = a.double().flatten(), ref.double().flatten()
    return dict(rel=((a - ref).norm() / ref.norm()).item(), cos=(a @ ref / (a.norm() * ref.norm())).item(),
                bias=(a.norm() / ref.norm() - 1).item())


def tm(fn, reps=10):
    for _ in range(3):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bench20/m490/last.pt")
    ap.add_argument("--data", default="data_ts")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--blocks", default="19,10,0")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    L.configure(fast=True)
    tr = R.RealTrainer.load(a.ckpt, device="cuda")
    seq = tr.model.cfg.seq_len
    data = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(data) - seq - 1, a.batch)
    x = torch.from_numpy(np.stack([data[i:i + seq] for i in ix]).astype(np.int64)).cuda()
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + seq] for i in ix]).astype(np.int64)).cuda()

    want = {int(b) for b in a.blocks.split(",")}
    nblk = tr.model.cfg.n_layers
    got, count = {}, [0]
    orig = L._fast_layer_backward

    def grab(dy, aa, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack, flags, zm1=None):
        i = count[0]
        count[0] += 1
        blk, kind = nblk - 1 - i // 4, KINDS[i % 4]
        if blk in want and codes is not None:
            got[(blk, kind)] = dict(dy=dy.detach().clone(), codes=codes.clone(), s=s.clone(), pack=pack,
                                    nin=gain.shape[0], tern=tern.clone(), zm1=None if zm1 is None else zm1.clone(),
                                    wscale=wscale.clone())
        return orig(dy, aa, b, gain, tern, wscale, arith, had, codes, s, r, pre, pack, flags, zm1)
    L._fast_layer_backward = grab
    tr.clip.state = "one"
    tr.step(x, y, 0.0, 0.0)
    L._fast_layer_backward = orig
    torch.cuda.synchronize()
    print(f"captured {len(got)} layers from {a.ckpt} (step {tr.steps_done}), batch {a.batch} x {seq}")

    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    for (blk, kind), d in sorted(got.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        dy = d["dy"].reshape(-1, d["dy"].shape[-1])
        t_, o = dy.shape
        q = (L.unpack_nibbles(d["codes"], d["nin"]) if d["pack"] else d["codes"]).reshape(t_, -1)
        s = d["s"].reshape(-1, 1).float()
        T = (L.ternary_from_codes(d["tern"], d["zm1"]) if d["zm1"] is not None else d["tern"].float())
        T8 = T.to(torch.int8)                                   # [O, I]
        ws = d["wscale"].float()
        # references
        dx_ref = (dy.double() @ T.double()) * ws.double()
        dw_ref = dy.double().t() @ (q.double() * s.double())
        res = dict(block=blk, kind=kind, T=t_, O=o, I=q.shape[1])
        # bf16, as the trainer does
        dx_bf = dy.mm((T * ws).to(torch.bfloat16))
        dw_bf = dy.t().mm((q.float() * s).to(torch.bfloat16))
        res["dx_bf16"], res["dw_bf16"] = metrics(dx_bf, dx_ref), metrics(dw_bf, dw_ref)
        dyf = dy.float()
        nz = dyf != 0
        # dX, int8
        for name, kw in (("dx_int8_tok", {}), ("dx_int8_tok_sr", dict(stochastic=True)),
                         ("dx_int8_blk128", dict(block=128)), ("dx_int8_blk128_sr", dict(block=128, stochastic=True))):
            dq, sc = quant(dyf, gen=gen, **kw)
            if "block" in kw:
                dx = int_mm_blocked(dq, sc, T8, kw["block"]) * ws
            else:
                dx = torch._int_mm(dq, T8).float() * sc * ws
            res[name] = metrics(dx, dx_ref)
            res[name]["zeroed"] = ((dq == 0) & nz).float().sum().item() / max(1, nz.sum().item())
        # dW, int8: Z = dY * s, quantized per output row o (over tokens), in blocks of tokens
        zt = (dyf * s).t().contiguous()                          # [O, T]
        q8 = q.to(torch.int8).contiguous()                       # [T, I]
        for name, kw in (("dw_int8_whole", dict(block=None)), ("dw_int8_blk256", dict(block=256)),
                         ("dw_int8_blk256_sr", dict(block=256, stochastic=True)), ("dw_int8_blk64", dict(block=64))):
            zq, sc = quant(zt, gen=gen, **kw)
            dw = int_mm_blocked(zq, sc, q8, kw["block"] or t_)
            res[name] = metrics(dw, dw_ref)
            nzz = zt != 0
            res[name]["zeroed"] = ((zq == 0) & nzz).float().sum().item() / max(1, nzz.sum().item())
        rows.append(res)
        print(f"block {blk:2d} {kind:8s} T{t_} O{o} I{q.shape[1]}")
        for k, v in res.items():
            if isinstance(v, dict):
                print(f"    {k:20s} rel {v['rel']:.2e}  1-cos {1 - v['cos']:.1e}  norm bias {v['bias']:+.1e}"
                      + (f"  zeroed {v['zeroed']:.1%}" if "zeroed" in v else ""))

    # speed at the step's shapes (one layer of each kind, the shapes of the captured layers)
    print("\nspeed at step shapes (ms per layer):")
    speed = []
    for (blk, kind), d in got.items():
        if blk != max(want):
            continue
        dy = d["dy"].reshape(-1, d["dy"].shape[-1])
        t_, o = dy.shape
        i_ = d["nin"]
        T8 = (L.ternary_from_codes(d["tern"], d["zm1"]) if d["zm1"] is not None else d["tern"].float()).to(torch.int8)
        Wb = T8.to(torch.bfloat16)
        xb = torch.randn(t_, i_, device="cuda", dtype=torch.bfloat16)
        dq = torch.randint(-127, 128, (t_, o), device="cuda", dtype=torch.int8)
        zq = torch.randint(-127, 128, (o, t_), device="cuda", dtype=torch.int8)
        q8t = torch.randint(-8, 8, (i_, t_), device="cuda", dtype=torch.int8)
        T8t = T8.t().contiguous()
        ws = d["wscale"].float()
        # _int_mm with both operands contiguous along the reduction (B given as a transposed view): the layout
        # int8 tensor cores take; a row-major B runs at about a third of the rate. Unblocked: the ceiling.
        r = dict(kind=kind, T=t_, O=o, I=i_,
                 dx_bf16=tm(lambda: dy.mm(Wb)), dw_bf16=tm(lambda: dy.t().mm(xb)),
                 dx_int8=tm(lambda: torch._int_mm(dq, T8t.t())), dw_int8=tm(lambda: torch._int_mm(zq, q8t.t())),
                 quant_dy_eager=tm(lambda: quant(dy.float())),
                 kernel_both=tm(lambda: IB.layer_grads(d["dy"], d["codes"], d["s"], d["pack"], i_, T8t, ws, True,
                                                       True, torch.float32)),
                 kernel_quant=tm(lambda: IB.quant_grad(dy, d["s"], True, True)))
        flops = 2 * t_ * o * i_
        print(f"  {kind:8s} dX bf16 {r['dx_bf16']:.3f} ({flops / r['dx_bf16'] / 1e9:.0f} TF)  int8 {r['dx_int8']:.3f} "
              f"({flops / r['dx_int8'] / 1e9:.0f} TOPS) | dW bf16 {r['dw_bf16']:.3f}  int8 {r['dw_int8']:.3f} "
              f"({flops / r['dw_int8'] / 1e9:.0f} TOPS) | quantize dY (eager, unfused) {r['quant_dy_eager']:.3f}")
        print(f"           tbt/int_backward.py, dX and dW with blocks of {IB.BLOCK}: {r['kernel_both']:.3f} ms "
              f"(quantization {r['kernel_quant']:.3f}) against bf16 {r['dx_bf16'] + r['dw_bf16']:.3f}")
        speed.append(r)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"args": vars(a), "layers": rows, "speed": speed}, f, indent=1)


if __name__ == "__main__":
    main()
