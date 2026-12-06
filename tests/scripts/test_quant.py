"""Self-checks for packing and the packed inference path.  python test_quant.py [--device cuda]"""
import torch

from tbt import BitLinear, Config, PackedBitLinear, TernaryLM, pack_ternary, unpack_ternary

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", help="cpu by default; pass cuda only when the GPU is free")
dev = ap.parse_args().device
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)

# 1. pack/unpack round trip, including K not divisible by 4
for k in (4, 7, 512, 1537):
    q = torch.randint(-1, 2, (33, k), device=dev)
    p = pack_ternary(q)
    assert p.dtype == torch.uint8 and p.shape == (33, (k + 3) // 4)
    assert torch.equal(unpack_ternary(p, k).long(), q.long()), k
print("pack/unpack round trip: ok")

# 2. bit layout is what we document: value+1 codes, LSB first
p = pack_ternary(torch.tensor([[-1, 0, 1, 0]]))
assert p.item() == (0 | 1 << 2 | 2 << 4 | 1 << 6), p
print("bit layout: ok")

# 3. PackedBitLinear == BitLinear forward, for A8, A4, A4+hadamard
for bits, had in ((8, False), (4, False), (4, True), (16, False)):
    m = BitLinear(1536, 384, act_bits=bits, hadamard=had).to(dev)
    with torch.no_grad():
        m.weight.normal_(0, 0.02)
        m.norm.weight.uniform_(0.5, 1.5)
    pm = PackedBitLinear.from_bitlinear(m)
    x = torch.randn(4, 16, 1536, device=dev) * 3
    with torch.no_grad():
        a, b = m(x), pm(x)
    err = ((a - b).abs().max() / a.abs().max()).item()
    assert err < 1e-5, (bits, had, err)
    print(f"PackedBitLinear matches BitLinear  A{bits:<2} hadamard={had!s:5}  rel err {err:.1e}")

# 4. whole model: to_packed() removes latent weights and keeps outputs
cfg = Config(vocab_size=320, seq_len=64, d_model=128, n_layers=2, n_heads=4, ffn_dim=384, act_bits=4, hadamard=True)
model = TernaryLM(cfg).to(dev).eval()
x = torch.randint(0, 320, (2, 64), device=dev)
with torch.no_grad():
    a, _ = model(x)
    model.to_packed()
    b, _ = model(x)
assert not any(isinstance(m, BitLinear) for m in model.modules())
assert (a.argmax(-1) == b.argmax(-1)).all()
print(f"full model packed: top-1 identical, max logit diff {(a - b).abs().max().item():.1e}")

# 5. STE: gradients reach latent weights
m = BitLinear(64, 32, act_bits=4).to(dev)
m(torch.randn(8, 64, device=dev)).sum().backward()
assert m.weight.grad is not None and m.weight.grad.abs().sum() > 0
print("STE gradient flow: ok")

# 6. bias: packed layer matches, and the bias receives gradient
m = BitLinear(512, 256, act_bits=4, hadamard=True, bias=True).to(dev)
with torch.no_grad():
    m.bias.normal_(0, 0.5)
x = torch.randn(4, 16, 512, device=dev)
with torch.no_grad():
    a, b = m(x), PackedBitLinear.from_bitlinear(m)(x)
assert torch.equal(a, b), (a - b).abs().max()
m(x).sum().backward()
assert m.bias.grad is not None and m.bias.grad.abs().sum() > 0
print("bias: packed exact, gradient ok")

# 7. hadamard_layers picks the right sites; bias + 'd' model round-trips through build_packed
from tbt import build_packed
for layers, want in (("all", 4), ("od", 2), ("d", 1)):
    c = Config(vocab_size=320, seq_len=64, d_model=128, n_layers=1, n_heads=4, ffn_dim=384,
               act_bits=4, hadamard=True, hadamard_layers=layers, bias=True)
    mm = TernaryLM(c).to(dev).eval()
    assert sum(l.use_hadamard for l in mm.bitlinears()) == want, layers
    x = torch.randint(0, 320, (2, 64), device=dev)
    with torch.no_grad():
        for l in mm.bitlinears():
            l.bias.normal_(0, 0.1)
        a, _ = mm(x)
        sd = mm.to_packed().state_dict()
        r = build_packed(c, sd).to(dev).eval()
        b, _ = r(x)
    assert torch.equal(a, b), (layers, (a - b).abs().max())
print("hadamard sites (all=4, od=2, d=1) and bias round-trip: ok")
print("ALL OK")
