"""Checks for tbt/lean.py: same loss and gradients as autograd, far less kept for backward.

  python test_lean.py                  # CPU, fp32 equality tests + bf16 check + full-scale saved-bytes count
  python test_lean.py --compile        # also try the functions under torch.compile (observation only)
  python test_lean.py --device cuda    # smoke run of the equality tests on the GPU (only when it is free)
  python test_lean.py --peak           # process peak of one full-scale step per path, a fresh process each
  python test_lean.py --peak_trace     # live tensor bytes through one full-scale step per path, and where the peak is

The default run also checks block recomputation (lean_forward(recompute=True)) against no recomputation,
counts what each path keeps for backward, and times one CPU step with and without recomputation.

Error metric everywhere: max |lean - autograd| over a tensor, divided by that tensor's max |autograd|.
TOL is the fp32 bound every gradient must meet; the worst value found is printed at the end.
"""
import argparse
import copy
import time
import warnings

import torch
import torch.nn.functional as F

from tbt.lean import (chunked_ce, lean_bitlinear, lean_forward, lean_layer, lean_rmsnorm, pack_nibbles,
                      relu2_gate, saved_for_backward, ternary_codes, unpack_nibbles)
import tbt.lean as lean_mod
from tbt.model import Config, TernaryLM
from tbt.quant import BitLinear, RMSNorm, act_quant, apply_hadamard, ternary_quant

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", help="cpu by default; pass cuda only when the GPU is free")
ap.add_argument("--compile", action="store_true", help="also run the torch.compile observation")
ap.add_argument("--skip_memory", action="store_true", help="skip the full-scale saved-bytes count")
ap.add_argument("--skip_time", action="store_true", help="skip the CPU time per step with and without recomputation")
ap.add_argument("--skip_fast", action="store_true", help="skip the fast-path (torch.compile) checks")
ap.add_argument("--fast_models", default=None, choices=["odd", "proxy"],
                help="the fast-path model checks on this model only (CUDA runs both, in turn: more than 2 minutes)")
ap.add_argument("--fast_amp", default=None, choices=["fp32", "bf16"],
                help="the fast-path whole-model 4-bit checks in this precision only (default both)")
ap.add_argument("--fast_backend", default=None, help="torch.compile backend for the fast-path checks "
                "(default: inductor on cuda, aot_eager on cpu)")
ap.add_argument("--layer_time", default=None, metavar="D_MODELxBATCHxSEQ",
                help="only time one lean layer of each kind and the head, default against fast, e.g. 512x32x512 "
                "(GPU; hold the GPU lock around it)")
ap.add_argument("--peak", action="store_true",
                help="only measure the process peak memory of one full-scale step per path (CPU, fresh process each)")
ap.add_argument("--peak_trace", action="store_true",
                help="only trace live tensor bytes through one full-scale step per path (CPU profiler, one process)")
ap.add_argument("--known_failure", action="store_true",
                help="accepted for older commands; does nothing (the former known failure is explained and its check "
                "now bounds the fast path by bf16's own effect, docs/limitations.md)")
ap.add_argument("--peak_worker", default=None, help=argparse.SUPPRESS)
ap.add_argument("--peak_tokens", default="8x256,32x256", help="batch x sequence length, two or more, for --peak")
args = ap.parse_args()
dev = args.device


def _commit_bytes():
    """(current, peak) private bytes of this process; elsewhere than Windows resident bytes, the current level from
    /proc where there is one (else None) and the peak from ru_maxrss (bytes on macOS, KiB elsewhere)."""
    import ctypes
    import sys
    if sys.platform != "win32":
        import os
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        try:
            with open("/proc/self/statm") as f:
                current = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            current = None
        return current, peak
    from ctypes import wintypes as w

    class PMC(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = w.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(PMC), w.DWORD]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PagefileUsage, pmc.PeakPagefileUsage


PEAK_PATHS = {"autograd, model(x, y)": None, "lean, int8 codes": dict(), "lean, packed codes + fused inputs": dict(pack=True, fuse=True),
              "lean, packed + fused + recompute": dict(pack=True, fuse=True, recompute=True)}

if args.peak_worker is not None:
    # One forward + backward at the full-scale shape under bf16 autocast, in a process of its own.
    # Reported: peak private bytes during the step, minus what the process held just before it.
    bsz, seq = (int(v) for v in args.peak_tokens.split("x"))
    kw = PEAK_PATHS[args.peak_worker]
    torch.manual_seed(0)
    cfg = Config(vocab_size=50304, seq_len=max(seq, 256), d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, act_bits=4)
    model = TernaryLM(cfg).train()

    def step(x, y):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(x, y)[1] if kw is None else lean_forward(model, x, y, chunk=256, **kw)
        loss.backward()
        return loss.item()

    step(torch.randint(0, cfg.vocab_size, (1, 8)), torch.randint(0, cfg.vocab_size, (1, 8)))   # warm-up; leaves .grad allocated
    x, y = torch.randint(0, cfg.vocab_size, (bsz, seq)), torch.randint(0, cfg.vocab_size, (bsz, seq))
    base, peak_before = _commit_bytes()
    assert base is not None, "--peak needs the current private or resident bytes (Windows, or Linux /proc)"
    t0 = time.time()
    loss = step(x, y)
    _, peak = _commit_bytes()
    assert peak > peak_before, "the step did not set the process peak; use a larger --peak_tokens"
    print(f"PEAK {base} {peak} {time.time() - t0:.1f} {loss:.6f}")
    raise SystemExit(0)

if args.peak:
    import subprocess
    import sys
    sizes = [tuple(int(v) for v in part.split("x")) for part in args.peak_tokens.split(",")]
    print("process peak memory of one training step on CPU (forward + backward, full-scale shape, bf16 autocast);")
    print("private bytes above the level just before the step, a fresh process per measurement")
    print(f"  {'':36s}" + "".join(f"{f'{b} x {q} = {b * q} tokens':>26}" for b, q in sizes) + f"{'per extra token':>18}"
          + "   seconds per step")
    res = {}
    for name in PEAK_PATHS:
        res[name], secs = [], []
        for b, q in sizes:
            out = subprocess.run([sys.executable, __file__, "--peak_worker", name, "--peak_tokens", f"{b}x{q}"],
                                 capture_output=True, text=True, check=True).stdout
            base, peak, sec = [ln for ln in out.splitlines() if ln.startswith("PEAK")][0].split()[1:4]
            res[name].append(int(peak) - int(base))
            secs.append(sec)
        slope = (res[name][-1] - res[name][0]) / (sizes[-1][0] * sizes[-1][1] - sizes[0][0] * sizes[0][1])
        res[name].append(slope)
        print(f"  {name:36s}" + "".join(f"{v / 2 ** 30:>22.2f} GiB" for v in res[name][:-1]) + f"{slope:>12,.0f} bytes"
              + "   " + ", ".join(secs))
    first = res["autograd, model(x, y)"]
    for name, v in list(res.items())[1:]:
        print(f"  autograd / {name}: " + ", ".join(f"{a / b:.2f}x" for a, b in zip(first, v)))
    raise SystemExit(0)

if args.peak_trace:
    # Where the peak of one step is, from the CPU profiler's allocation events: every tensor allocation and
    # release with its time, so the running sum is the bytes of live tensors. Unlike the process peak this
    # leaves out memory the allocator keeps after a release and scratch memory of the math libraries.
    from torch.profiler import ProfilerActivity, profile, record_function
    sizes = [tuple(int(v) for v in part.split("x")) for part in args.peak_tokens.split(",")]
    torch.manual_seed(0)
    cfg = Config(vocab_size=50304, seq_len=max(q for _, q in sizes), d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, act_bits=4)
    model = TernaryLM(cfg).train()
    cb = dict(ternary_source=lambda m: ternary_codes(m.weight), on_weight_grad=lambda m, g: None)
    paths = {"autograd, model(x, y)": None,
             "lean, packed + fused": dict(pack=True, fuse=True),
             "lean, packed + fused + recompute": dict(pack=True, fuse=True, recompute=True),
             "codes + callbacks, packed + fused": dict(pack=True, fuse=True, **cb),
             "codes + callbacks, packed + fused + recompute": dict(pack=True, fuse=True, recompute=True, **cb)}

    def traced(kw, bsz, seq):
        x, y = torch.randint(0, cfg.vocab_size, (bsz, seq)), torch.randint(0, cfg.vocab_size, (bsz, seq))
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            with record_function("FORWARD"), torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model(x, y)[1] if kw is None else lean_forward(model, x, y, chunk=256, **kw)
            with record_function("BACKWARD"):
                loss.backward()
        evs = list(prof.profiler.kineto_results.events())
        mem = sorted((e.start_ns(), e.nbytes()) for e in evs if e.name() == "[memory]")
        spans = sorted((e.start_ns(), e.end_ns(), e.name()) for e in evs if e.name() != "[memory]")
        fwd_end = [s for s in spans if s[2] == "FORWARD"][0][1]
        blocks = [s for s in spans if s[2] == "_RecomputeBlockFnBackward"]
        live = peak = t_peak = entry = rebuilt = 0
        kept = None
        for t, b in mem:
            if kept is None and t > fwd_end:
                kept = live                               # live when the forward call has returned
            if blocks and t < blocks[0][0]:
                entry = live                              # live when the first rebuilt block starts
            live += b
            if live > peak:
                peak, t_peak = live, t
            if blocks and t >= blocks[0][0]:
                rebuilt = max(rebuilt, live)              # the largest value while blocks are being rebuilt
        stack = [n for s0, s1, n in spans if s0 <= t_peak <= s1]
        own = [n for n in stack if not n.startswith(("aten::", "autograd::"))]
        inner = [s for s in spans if s[2] == "_LeanLayerFn" and blocks and blocks[0][0] <= s[0] and s[1] < t_peak]
        where = " > ".join(own[-3:] + [n for n in stack if n.startswith("aten::")][-1:])
        if blocks and t_peak > blocks[0][0]:
            where += f" (block {cfg.n_layers - sum(s[1] < t_peak for s in blocks)} of {cfg.n_layers}, layer forwards done in it: {len(inner)})"
        return kept, peak, entry, where, rebuilt

    print("live tensor bytes during one step on CPU, from allocation events (full-scale shape, bf16 autocast), above the level before the step")
    for name, kw in paths.items():
        traced(kw, 1, 8)                                  # the .grad tensors exist from here on
        res = [traced(kw, b, q) for b, q in sizes]
        dt = sizes[-1][0] * sizes[-1][1] - sizes[0][0] * sizes[0][1]
        print(f"  {name}")
        for (b, q), (kept, peak, entry, where, rebuilt) in zip(sizes, res):
            print(f"    {b * q:>6} tokens: after the forward call {kept / 2 ** 20:>8.1f} MiB, peak {peak / 2 ** 20:>8.1f} MiB at {where}"
                  + (f"; in backward: {entry / 2 ** 20:.1f} MiB when the first block is rebuilt, at most {rebuilt / 2 ** 20:.1f} MiB after" if entry else ""))
        same_place = len({r[3].split(" (")[0] for r in res}) == 1
        print(f"    per extra token: after the forward call {(res[-1][0] - res[0][0]) / dt:,.0f} bytes, peak "
              + (f"{(res[-1][1] - res[0][1]) / dt:,.0f}" if same_place else "not one slope (the peak moves)")
              + (f"; in backward: {(res[-1][2] - res[0][2]) / dt:,.0f} when the first block is rebuilt, at most "
                 f"{(res[-1][4] - res[0][4]) / dt:,.0f} after" if res[0][2] else ""))
    raise SystemExit(0)

if args.layer_time:
    # Time of one lean layer per kind (forward, and backward with the weight gradient going to a callback) and of
    # the head, default path against fast path, with the bare bf16 matmuls of each as the floor.
    d, bsz, seq = (int(v) for v in args.layer_time.split("x"))
    heads, ffn, vocab = d // 64, 3 * d, 50304
    cuda = dev == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    if args.fast_backend or not cuda:
        lean_mod.configure(backend=args.fast_backend or "aot_eager")

    def med(f, n=30, warm=8):
        for _ in range(warm):
            f()
        ts = []
        for _ in range(n):
            sync()
            t = time.perf_counter()
            f()
            sync()
            ts.append(time.perf_counter() - t)
        return sorted(ts)[len(ts) // 2] * 1e3

    torch.manual_seed(0)
    bf = lambda *shape: torch.randn(*shape, device=dev).bfloat16()  # noqa: E731
    kinds = {"qkv": (None, lambda: (torch.randn(bsz, seq, d, device=dev),), d, 3 * d),
             "o": ("merge_heads", lambda: (bf(bsz, heads, seq, 64),), d, d),
             "gate_up": (None, lambda: (torch.randn(bsz, seq, d, device=dev),), d, 2 * ffn),
             "down": ("relu2_gate", lambda: (bf(bsz, seq, ffn), bf(bsz, seq, ffn)), ffn, d)}
    tot = {False: [0.0, 0.0], True: [0.0, 0.0], "floor": [0.0, 0.0]}
    print(f"one lean layer, d_model {d}, {bsz} x {seq} = {bsz * seq} tokens, bf16 autocast, packed codes, weight gradient "
          f"to a callback; ms, median of 30, {dev}")
    for name, (pre, mk, nin, nout) in kinds.items():
        tern = torch.randint(-1, 2, (nout, nin), device=dev, dtype=torch.int8)
        scale = torch.tensor(0.02, device=dev)
        gain = torch.ones(nin, device=dev, requires_grad=True)
        xs = tuple(t.requires_grad_() for t in mk())
        row = {}
        for fast in (False, True):
            def fwd():
                with torch.autocast(device_type=dev, dtype=torch.bfloat16):
                    return lean_bitlinear(xs if pre == "relu2_gate" else xs[0], tern, scale, gain, pack=True, pre=pre,
                                          on_weight_grad=lambda g: None, fast=fast)

            dy = torch.randn_like(fwd())
            t_f = med(fwd)
            t_fb = med(lambda: fwd().backward(dy))
            row[fast] = (t_f, t_fb - t_f)
            tot[fast][0] += t_f
            tot[fast][1] += t_fb - t_f
        xin, w, dy2 = bf(bsz * seq, nin), bf(nout, nin), bf(bsz * seq, nout)
        f_f = med(lambda: F.linear(xin, w))
        f_b = med(lambda: dy2.mm(w)) + med(lambda: dy2.t().mm(xin))
        tot["floor"][0] += f_f
        tot["floor"][1] += f_b
        print(f"  {name:8s} {nin:>5} -> {nout:<5}  forward: default {row[False][0]:6.2f}  fast {row[True][0]:6.2f}  matmul alone "
              f"{f_f:6.2f}   |   backward: default {row[False][1]:6.2f}  fast {row[True][1]:6.2f}  matmuls alone {f_b:6.2f}")
        del xs, xin, w, dy2
    print(f"  one block's four layers   forward: default {tot[False][0]:6.2f}  fast {tot[True][0]:6.2f}  matmuls alone "
          f"{tot['floor'][0]:6.2f}   |   backward: default {tot[False][1]:6.2f}  fast {tot[True][1]:6.2f}  matmuls alone {tot['floor'][1]:6.2f}")
    # the head: chunked_ce builds both gradients inside its forward call
    h = torch.randn(bsz, seq, d, device=dev, requires_grad=True)
    emb = (torch.randn(vocab, d, device=dev) * 0.02).requires_grad_()
    tg = torch.randint(0, vocab, (bsz, seq), device=dev)
    row = {}
    for fast in (False, True):
        def head():
            with torch.autocast(device_type=dev, dtype=torch.bfloat16):
                return chunked_ce(h, emb, tg, 1024, fast=fast)

        row[fast] = med(head, n=15, warm=4)
    hc, e, dl = bf(1024, d), bf(vocab, d), bf(1024, vocab)
    n_chunks = -(-bsz * seq // 1024)
    floor = n_chunks * (med(lambda: F.linear(hc, e)) + med(lambda: dl.mm(e)) + med(lambda: dl.t().mm(hc)))
    print(f"  head and loss with both gradients, vocabulary {vocab}, chunk 1024: default {row[False]:7.2f}  fast {row[True]:7.2f}  "
          f"its three matmuls alone {floor:7.2f}")
    print("  functions that fell back to the uncompiled path:", lean_mod.fast_info()["failed"] or "none")
    raise SystemExit(0)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

TOL = 2e-5         # fp32, no autocast: every gradient, relative to the tensor's largest entry
TOL_BF16 = 5e-2     # bf16 autocast, whole model: the two paths differ by bf16 rounding noise (see the report)
FAST_TOL = 1e-4          # fast path against default where nothing discrete separates them, fp32
FAST_TOL_BF16 = 2e-2     # the same through bf16 matmuls
BF16_STEP = 2.0 ** -7    # one bf16 rounding step, relative to the largest entry, at most
FAST_LOSS_4BIT = 1e-2    # fast path against default, whole 4-bit model under bf16: relative loss difference
FAST_COS_4BIT = 5e-2     # ... and 1 - cosine between the two whole gradients
FAST_LOSS_4BIT_FP32 = 1e-4   # the same in fp32
FAST_COS_4BIT_FP32 = 1e-3
worst = {"fp32": (0.0, ""), "bf16": (0.0, ""), "recompute": (0.0, "")}


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-30)).item()


def check(what, got, ref, tol=TOL, key="fp32"):
    assert got is not None, f"{what}: no gradient"
    assert got.shape == ref.shape and got.dtype == ref.dtype, (what, got.shape, ref.shape, got.dtype, ref.dtype)
    e = rel(got, ref)
    if e > worst[key][0]:
        worst[key] = (e, what)
    assert e <= tol, f"{what}: error {e:.2e} > {tol:.0e}"
    return e


def randomize(module):
    """Non-trivial gains and biases, so their gradients are exercised."""
    with torch.no_grad():
        for n, p in module.named_parameters():
            if n.endswith("norm.weight"):
                p.uniform_(0.5, 1.5)
            elif n.endswith("bias"):
                p.normal_(0, 0.5)


def grads(module):
    return {n: p.grad.clone() for n, p in module.named_parameters() if p.grad is not None}


class CleanBitLinear(BitLinear):
    """Reference in plain autograd whose matmul operands are exactly codes * scale.

    BitLinear writes the straight-through estimator as w + (q*s - w).detach(), which is q*s only up to one ulp.
    Here it is (q*s).detach() + (w - w.detach()): the same gradient, and exactly q*s in the forward pass.
    This is the arithmetic of lean_bitlinear(ste_arith=False), the mode used once there is no float latent.
    """

    def forward(self, x):
        x = self.norm(x)
        if self.use_hadamard:
            x = apply_hadamard(x, self.h)
        dtype = x.dtype
        xf = x.float()
        if self.act_bits < 16:
            xq, xs = act_quant(xf, self.act_bits)
            xf = (xq * xs).detach() + (xf - xf.detach())
        wf = self.weight.float()
        wq, ws = ternary_quant(wf)
        wf = (wq * ws).detach() + (wf - wf.detach())
        b = None if self.bias is None else self.bias.to(dtype)
        y = F.linear(xf.to(dtype), wf.to(dtype), b)
        if self.act_bits <= 8 and xq.is_cuda and lean_mod._CFG["int_mm"] and lean_mod._TK.available(xq.device):
            # lean's integer matmul (tbt/tern_kernels.py): the exact integer sum, one fp32 scaling, + bias, rounded once
            exact = (xq.double() @ wq.double().t()).float() * (xs * ws)
            if self.bias is not None:
                exact = exact + self.bias.float()
            y = exact.to(y.dtype).detach() + (y - y.detach())
        return y


def as_clean(model):
    m = copy.deepcopy(model)
    for layer in m.bitlinears():
        layer.__class__ = CleanBitLinear
    return m


# ----------------------------------------------------------------------------
# 1. nibble packing
# ----------------------------------------------------------------------------
torch.manual_seed(0)
for k in (1, 2, 7, 512, 1537):
    q = torch.randint(-8, 8, (5, 3, k), dtype=torch.int8, device=dev)
    p = pack_nibbles(q)
    assert p.dtype == torch.uint8 and p.shape == (5, 3, (k + 1) // 2)
    assert torch.equal(unpack_nibbles(p, k), q), k
print("4-bit code packing round trip: ok")


# ----------------------------------------------------------------------------
# 2. the layer function alone, against BitLinear
# ----------------------------------------------------------------------------
def layer_case(i, o, bits, had, bias, pack, lead=(3, 7)):
    m = BitLinear(i, o, act_bits=bits, hadamard=had, bias=bias).to(dev)
    randomize(m)
    x = (torch.randn(*lead, i, device=dev) * 2).requires_grad_()
    y = m(x)
    co = torch.randn_like(y)            # a random upstream gradient
    (y * co).sum().backward()
    ref_x, ref = x.grad.clone(), grads(m)
    out = []
    # (a) float latent passed: forward must be bit-identical, gradients equal to tolerance
    # (b) codes and scale only, weight gradient through the callback: operands differ from BitLinear's by <= 1 ulp
    for mode in ("latent", "codes"):
        x.grad = None
        m.zero_grad()
        got_w = []
        if mode == "latent":
            y2 = lean_layer(m, x, pack=pack)
            assert torch.equal(y2, y), ("forward not bit-identical", i, o, bits, had, bias)
        else:
            tern, scale = ternary_codes(m.weight)
            y2 = lean_bitlinear(x, tern, scale, m.norm.weight, m.bias, hadamard=m.h if had else None,
                                act_bits=bits, eps=m.norm.eps, pack=pack, on_weight_grad=got_w.append)
            assert rel(y2, y) < 1e-5
        (y2 * co).sum().backward()
        tag = f"layer {i}->{o} A{bits} had={had} bias={bias} pack={pack} [{mode}]"
        e = [check(tag + " d/dx", x.grad, ref_x), check(tag + " d/dgain", m.norm.weight.grad, ref["norm.weight"])]
        if bias:
            e.append(check(tag + " d/dbias", m.bias.grad, ref["bias"]))
        if mode == "latent":
            e.append(check(tag + " d/dW", m.weight.grad, ref["weight"]))
        else:
            assert m.weight.grad is None and len(got_w) == 1, "callback must replace the autograd gradient"
            e.append(check(tag + " d/dW (callback)", got_w[0], ref["weight"]))
        out.append(max(e))
    return out


t0 = time.time()
n_cases, e_lat, e_codes = 0, 0.0, 0.0
for (i, o) in ((256, 768), (768, 256), (60, 180), (75, 60), (24, 13)):
    for had in (False, True):
        for bias in (False, True):
            for bits, pack in ((4, False), (4, True), (8, False), (16, False)):
                a, b = layer_case(i, o, bits, had, bias, pack)
                e_lat, e_codes, n_cases = max(e_lat, a), max(e_codes, b), n_cases + 1
layer_case(64, 32, 4, True, True, True, lead=(11,))          # 2-D input
layer_case(64, 32, 4, True, True, True, lead=(2, 3, 5))      # 4-D input
print(f"layer alone vs BitLinear, {n_cases} cases (sizes, Hadamard, bias, A4/A4-packed/A8/A16): forward bit-identical; "
      f"worst gradient error {e_lat:.1e} with the latent, {e_codes:.1e} from codes + callback   ({time.time() - t0:.1f}s)")

# the two fused inputs: attention output merged inside, and relu(gate)^2 * up formed inside
m = BitLinear(48, 20, act_bits=4, hadamard=True, bias=True).to(dev)
randomize(m)
yh = torch.randn(3, 4, 9, 12, device=dev, requires_grad=True)
ref_out = m(yh.transpose(1, 2).reshape(3, 9, 48))
co = torch.randn_like(ref_out)
(ref_out * co).sum().backward()
ref_x, ref = yh.grad.clone(), grads(m)
yh.grad = None
m.zero_grad()
out = lean_layer(m, yh, pre="merge_heads", pack=True)
assert torch.equal(out, ref_out)
(out * co).sum().backward()
check("merge_heads d/dx", yh.grad, ref_x)
for n, g in grads(m).items():
    check("merge_heads d/d" + n, g, ref[n])
g_, u_ = (torch.randn(3, 9, 48, device=dev, requires_grad=True) for _ in range(2))
m.zero_grad()
ref_out = m(F.relu(g_).square() * u_)
(ref_out * co).sum().backward()
ref_g, ref_u, ref = g_.grad.clone(), u_.grad.clone(), grads(m)
g_.grad = u_.grad = None
m.zero_grad()
out = lean_layer(m, (g_, u_), pre="relu2_gate", pack=True)
assert torch.equal(out, ref_out)
(out * co).sum().backward()
check("fused relu2_gate d/dgate", g_.grad, ref_g)
check("fused relu2_gate d/dup", u_.grad, ref_u)
for n, g in grads(m).items():
    check("fused relu2_gate d/d" + n, g, ref[n])
print("layer with fused inputs (merge_heads, relu2_gate): ok")

# ----------------------------------------------------------------------------
# 3. FFN nonlinearity, final norm, head
# ----------------------------------------------------------------------------
g_, u_ = (torch.randn(4, 9, 75, device=dev, requires_grad=True) for _ in range(2))
co = torch.randn(4, 9, 75, device=dev)
((F.relu(g_).square() * u_) * co).sum().backward()
ref_g, ref_u = g_.grad.clone(), u_.grad.clone()
g_.grad = u_.grad = None
out = relu2_gate(g_, u_)
assert torch.equal(out, F.relu(g_).square() * u_)
assert len(out.grad_fn.saved_tensors) == 2 and all(a is b for a, b in zip(out.grad_fn.saved_tensors, (g_, u_))) \
    or {t.data_ptr() for t in out.grad_fn.saved_tensors} == {g_.data_ptr(), u_.data_ptr()}
(out * co).sum().backward()
print(f"relu2_gate: saves gate and up only; gradient error {max(check('relu2 d/dgate', g_.grad, ref_g), check('relu2 d/dup', u_.grad, ref_u)):.1e}")

norm = RMSNorm(75).to(dev)
randomize(torch.nn.ModuleDict({"norm": norm}))
x = (torch.randn(4, 9, 75, device=dev) * 3).requires_grad_()
(norm(x) * co).sum().backward()
ref_x, ref_gain = x.grad.clone(), norm.weight.grad.clone()
x.grad = norm.weight.grad = None
out = lean_rmsnorm(x, norm.weight, norm.eps)
assert torch.equal(out, norm(x))
(out * co).sum().backward()
print(f"lean_rmsnorm: gradient error {max(check('norm d/dx', x.grad, ref_x), check('norm d/dgain', norm.weight.grad, ref_gain)):.1e}")

e_head = 0.0
for (n, d, v) in ((99, 60, 1003), (130, 256, 8192)):
    h = torch.randn(3, n // 3, d, device=dev, requires_grad=True)
    emb = (torch.randn(v, d, device=dev) * 0.05).requires_grad_()
    tg = torch.randint(0, v, (3, n // 3), device=dev)
    for ignore in (False, True):
        if ignore:
            tg = tg.clone()
            tg[0, :5] = -100
        for scale in (1.0, 0.25):                              # 0.25: as with gradient accumulation
            loss = F.cross_entropy(F.linear(h, emb).float().view(-1, v), tg.view(-1))
            (loss * scale).backward()
            ref_h, ref_e = h.grad.clone(), emb.grad.clone()
            for chunk in (1, 7, 64, n // 3 * 3, 10_000):
                h.grad = emb.grad = None
                l2 = chunked_ce(h, emb, tg, chunk)
                assert abs(l2.item() - loss.item()) <= 2e-6 * abs(loss.item()), (l2.item(), loss.item())
                (l2 * scale).backward()
                e_head = max(e_head, check(f"chunked_ce chunk={chunk} d/dh", h.grad, ref_h),
                             check(f"chunked_ce chunk={chunk} d/dE", emb.grad, ref_e))
            h.grad = emb.grad = None
print(f"chunked_ce vs F.cross_entropy(F.linear): chunks 1..all, ignore_index, scaled backward; gradient error {e_head:.1e}")

# on_embed_grad: the head's embedding gradient is handed over during the forward call and not stashed
h = torch.randn(3, 33, 60, device=dev, requires_grad=True)
emb = (torch.randn(1003, 60, device=dev) * 0.05).requires_grad_()
tg = torch.randint(0, 1003, (3, 33), device=dev)
loss = chunked_ce(h, emb, tg, 7)
assert loss.grad_fn.saved_tensors[1] is not None, "without a callback the embedding gradient stays stashed in the loss node"
loss.backward()
ref_h, ref_e = h.grad.clone(), emb.grad.clone()
h.grad = emb.grad = None
box = []
l2 = chunked_ce(h, emb, tg, 7, on_embed_grad=box.append)
assert torch.equal(l2, loss) and len(box) == 1 and l2.grad_fn.saved_tensors[1] is None
l2.backward()
assert emb.grad is None, "with a callback autograd gets no embedding gradient from the head"
assert torch.equal(h.grad, ref_h) and torch.equal(box[0], ref_e) and box[0].dtype == torch.float32
l3 = chunked_ce(h, emb.detach(), tg, 7, on_embed_grad=box.append)     # the weight need not require a gradient
assert torch.equal(l3, loss) and len(box) == 2 and torch.equal(box[1], ref_e)
with torch.no_grad():
    chunked_ce(h, emb, tg, 7, on_embed_grad=box.append)
assert len(box) == 2, "no gradient is built, and the callback is not called, when gradients are disabled"
print("chunked_ce on_embed_grad: called once in forward with the stashed gradient, bit-identical; nothing stashed; no call under no_grad")

# ----------------------------------------------------------------------------
# 4. whole model, fp32, no autocast
# ----------------------------------------------------------------------------
PROXY = dict(vocab_size=8192, seq_len=64, d_model=256, n_layers=8, n_heads=4, ffn_dim=768)
ODD = dict(vocab_size=1003, seq_len=64, d_model=60, n_layers=3, n_heads=3, ffn_dim=75)
VARIANTS = (dict(), dict(bias=True), dict(hadamard=True), dict(hadamard=True, hadamard_layers="all", bias=True),
            dict(act_bits=8, hadamard=True, bias=True))


def batch(cfg, b=3, t=33):
    return (torch.randint(0, cfg.vocab_size, (b, t), device=dev), torch.randint(0, cfg.vocab_size, (b, t), device=dev))


def model_case(name, kw, seed):
    torch.manual_seed(seed)
    cfg = Config(**kw)
    model = TernaryLM(cfg).to(dev)
    randomize(model)
    x, y = batch(cfg)
    _, loss = model(x, y)
    loss.backward()
    ref = grads(model)
    assert len(ref) == len(list(model.parameters()))
    e_max, l_max = 0.0, 0.0
    for pack, fuse in ((False, False), (True, False), (True, True)):
        model.zero_grad()
        l2 = lean_forward(model, x, y, chunk=40, pack=pack, fuse=fuse)
        l2.backward()
        l_err = abs(l2.item() - loss.item()) / abs(loss.item())
        assert l_err <= 2e-6, (name, l2.item(), loss.item())
        l_max = max(l_max, l_err)
        got = grads(model)
        assert got.keys() == ref.keys()
        for n in ref:
            e_max = max(e_max, check(f"{name} {kw} pack={pack} fuse={fuse} d/d{n}", got[n], ref[n]))
    return e_max, l_max


t0 = time.time()
for name, base in (("proxy", PROXY), ("odd", ODD)):
    for var in VARIANTS:
        e, le = 0.0, 0.0
        for seed in (0, 1):
            a, b = model_case(name, {**base, "act_bits": 4, **var}, seed)
            e, le = max(e, a), max(le, b)
        print(f"whole model vs model(x, y)  {name:5s} {str(var):62s} loss rel err {le:.1e}  worst gradient error {e:.1e}")
print(f"  ({time.time() - t0:.1f}s; every parameter, 2 seeds, 3 storage variants: int8 codes / packed / packed + fused)")

# codes only + callback for every ternary weight (the mode the fused optimizer step will use), against the
# plain-autograd reference with the same exact-product arithmetic
e_cb = 0.0
for name, base in (("proxy", PROXY), ("odd", ODD)):
    for var in (dict(), dict(hadamard=True, hadamard_layers="all", bias=True)):
        torch.manual_seed(2)
        cfg = Config(**{**base, "act_bits": 4, **var})
        model = TernaryLM(cfg).to(dev)
        randomize(model)
        x, y = batch(cfg)
        clean = as_clean(model)
        _, loss = clean(x, y)
        loss.backward()
        ref = grads(clean)
        names = {m: n for n, m in model.named_modules()}
        got_w = {}

        def on_w(layer, grad):
            assert names[layer] + ".weight" not in got_w
            got_w[names[layer] + ".weight"] = grad

        l2 = lean_forward(model, x, y, chunk=40, pack=True, fuse=True, on_weight_grad=on_w,
                          ternary_source=lambda m: ternary_codes(m.weight))
        l2.backward()
        assert abs(l2.item() - loss.item()) <= 2e-6 * abs(loss.item()), (l2.item(), loss.item())
        got = grads(model)
        assert all(m.weight.grad is None for m in model.bitlinears()), "autograd must not receive weight gradients"
        assert len(got_w) == len(model.bitlinears()) and set(got) | set(got_w) == set(ref)
        for n in ref:
            e_cb = max(e_cb, check(f"callback mode {name} {var} d/d{n}", got_w[n] if n in got_w else got[n], ref[n]))
print(f"whole model, codes only + weight-gradient callback, vs exact-product autograd reference: worst gradient error {e_cb:.1e}")

# what the codes-only forward does against the unmodified model: not asserted, see the report (1-ulp operand
# differences can flip a downstream 4-bit code, and the network amplifies that)
obs = []
for seed in range(4):
    torch.manual_seed(seed)
    cfg = Config(**{**PROXY, "act_bits": 4})
    model = TernaryLM(cfg).to(dev)
    x, y = batch(cfg)
    _, loss = model(x, y)
    loss.backward()
    ref = grads(model)
    model.zero_grad()
    l2 = lean_forward(model, x, y, chunk=40, ste_arith=False)
    l2.backward()
    obs.append((abs(l2.item() - loss.item()) / loss.item(), max(rel(g, ref[n]) for n, g in grads(model).items())))
print("observation, codes-only forward vs the unmodified model (proxy, 4 seeds): loss rel diff / worst gradient diff: "
      + ", ".join(f"{a:.0e} / {b:.0e}" for a, b in obs))

# ----------------------------------------------------------------------------
# 5. bf16 autocast (how training runs)
# ----------------------------------------------------------------------------
AC = dict(device_type=dev, dtype=torch.bfloat16)
e_l = 0.0
for (i, o, had, xdt) in ((256, 768, False, torch.float32), (256, 256, True, torch.bfloat16), (75, 60, True, torch.bfloat16)):
    m = BitLinear(i, o, act_bits=4, hadamard=had, bias=True).to(dev)
    randomize(m)
    x = torch.randn(3, 33, i, device=dev).to(xdt).requires_grad_()
    with torch.autocast(**AC):
        y = m(x)
    co = torch.randn(y.shape, device=dev).to(y.dtype)
    (y * co).sum().backward()
    ref_x, ref = x.grad.clone(), grads(m)
    x.grad = None
    m.zero_grad()
    with torch.autocast(**AC):
        y2 = lean_layer(m, x, pack=True)
    assert y2.dtype == y.dtype == torch.bfloat16 and torch.equal(y2, y)
    saved = y2.grad_fn.saved_tensors
    assert saved[0] is x or saved[0].data_ptr() == x.data_ptr(), "the input must be kept by reference"
    assert saved[7].dtype == torch.uint8 and saved[8].shape[-1] == 1 and saved[9].shape[-1] == 1
    assert not any(t.dtype == torch.float32 and t.shape[:2] == (3, 33) and t.shape[-1] > 1
                   for t in saved[1:] if t is not None), "an fp32 activation tensor was saved"
    (y2 * co).sum().backward()
    e_l = max([e_l, check("bf16 layer d/dx", x.grad, ref_x, TOL_BF16, "bf16")]
              + [check("bf16 layer d/d" + n, g, ref[n], TOL_BF16, "bf16") for n, g in grads(m).items()])
print(f"bf16 autocast, layer alone: output bit-identical and bf16; saved = input reference + packed codes + per-token "
      f"scalars; gradient error {e_l:.1e}")

for name, base in (("proxy", PROXY), ("odd", ODD)):
    torch.manual_seed(0)
    cfg = Config(**{**base, "act_bits": 4, "hadamard": True})
    model = TernaryLM(cfg).to(dev)
    randomize(model)
    x, y = batch(cfg)
    with torch.autocast(**AC):
        _, loss = model(x, y)
    loss.backward()
    ref = grads(model)
    model.zero_grad()
    with torch.autocast(**AC):
        _, loss_b = model(x, y)
    (loss_b * (1 + 1e-6)).backward()       # autograd against itself with the loss gradient nudged by 1e-6
    noise = max(rel(g, ref[n]) for n, g in grads(model).items())
    model.zero_grad()
    with torch.autocast(**AC):
        l2 = lean_forward(model, x, y, chunk=40, pack=True, fuse=True)
    l2.backward()
    assert abs(l2.item() - loss.item()) <= 2e-6 * abs(loss.item())
    errs = [check(f"bf16 {name} d/d{n}", g, ref[n], TOL_BF16, "bf16") for n, g in grads(model).items()]
    print(f"bf16 autocast, whole model {name:5s}: loss {loss.item():.6f} vs {l2.item():.6f}; worst gradient error {max(errs):.1e}, "
          f"{sum(e == 0 for e in errs)}/{len(errs)} tensors bit-identical; autograd vs itself with a 1e-6 nudge: {noise:.1e}")


# ----------------------------------------------------------------------------
# 5b. block recomputation: lean_forward(recompute=True) against lean_forward(recompute=False)
# ----------------------------------------------------------------------------
# The rebuilt block runs the same operations on the same values, so the gradients are expected to be
# bit-identical. That is asserted on the CPU; on other devices the bound is the tolerance.
EXACT = dev == "cpu"
rc = dict(tensors=0, same=0)


def check_rc(what, got, ref, amp):
    e = check(what, got, ref, TOL_BF16 if amp else TOL, "recompute")
    rc["tensors"] += 1
    rc["same"] += e == 0
    assert e == 0 or not EXACT, f"{what}: recomputation changed a gradient (error {e:.2e})"


def run_lean(model, x, y, amp, **kw):
    model.zero_grad()
    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
        loss = lean_forward(model, x, y, chunk=40, **kw)
    loss.backward()
    return loss, grads(model)


t0 = time.time()
n_rc = 0
for name, base in (("proxy", PROXY), ("odd", ODD)):
    for var in VARIANTS:
        torch.manual_seed(3)
        cfg = Config(**{**base, "act_bits": 4, **var})
        model = TernaryLM(cfg).to(dev)
        randomize(model)
        x, y = batch(cfg)
        # fp32: the three storage variants; bf16 autocast: the one the fused step uses
        for amp, pack, fuse in ((False, False, False), (False, True, False), (False, True, True), (True, True, True)):
            l0, ref = run_lean(model, x, y, amp, pack=pack, fuse=fuse)
            l1, got = run_lean(model, x, y, amp, pack=pack, fuse=fuse, recompute=True)
            assert torch.equal(l0, l1), (name, var, amp, l0.item(), l1.item())
            assert got.keys() == ref.keys() and len(ref) == len(list(model.parameters()))
            for n in ref:
                check_rc(f"recompute {name} {var} amp={amp} pack={pack} fuse={fuse} d/d{n}", got[n], ref[n], amp)
            n_rc += 1
print(f"block recomputation vs none, float latents: {n_rc} cases (proxy and odd shapes, Hadamard, bias, int8 / packed / "
      f"packed + fused, fp32 and bf16 autocast): loss bit-identical; {rc['same']} of {rc['tensors']} gradient tensors "
      f"bit-identical, worst difference {worst['recompute'][0]:.1e}   ({time.time() - t0:.1f}s)")

# codes only + callbacks, two backward passes over one outer graph (the fused step with its exact clip):
# a first pass that only looks at the gradients, a second in which every layer is updated inside its own callback
t0 = time.time()
rc.update(tensors=0, same=0)
n_rc = 0
for name, base in (("proxy", PROXY), ("odd", ODD)):
    for var in (dict(), dict(hadamard=True, hadamard_layers="all", bias=True)):
        for amp in (False, True):
            torch.manual_seed(4)
            cfg = Config(**{**base, "act_bits": 4, **var})
            model = TernaryLM(cfg).to(dev)
            randomize(model)
            x, y = batch(cfg)
            names = {m: n for n, m in model.named_modules()}
            layers = model.bitlinears()
            w0 = [m.weight.detach().clone() for m in layers]

            def two_passes(recompute):
                calls, first, log, updated, applying = {}, {}, [], set(), [False]

                def source(m):
                    codes, scale = ternary_codes(m.weight)
                    calls[m] = calls.get(m, 0) + 1
                    # the assumption recomputation rests on: what a layer is rebuilt from is what its forward used
                    assert m not in updated, f"{names[m]}: codes were read after the layer was updated"
                    if m in first:
                        assert torch.equal(first[m][0], codes) and torch.equal(first[m][1], scale), \
                            f"{names[m]}: the codes changed between the block's forward and its backward"
                    else:
                        first[m] = (codes, scale)
                    return codes, scale

                def on_w(m, g):
                    log.append((names[m], g.clone()))
                    if applying[0]:                        # an optimizer step inside the layer's own backward, exaggerated
                        with torch.no_grad():
                            m.weight.add_(torch.randn_like(m.weight) * m.weight.abs().mean())
                        updated.add(m)

                model.zero_grad()
                with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
                    loss = lean_forward(model, x, y, chunk=40, pack=True, fuse=True, recompute=recompute,
                                        ternary_source=source, on_weight_grad=on_w)
                # what tbt/real.py reads: the loss node and the stashed fp32 embedding gradient
                fn = loss.grad_fn
                assert type(fn).__name__ == "_ChunkedCEFnBackward"
                de = fn.saved_tensors[1]
                assert de is not None and de.shape == model.embed.weight.shape and de.dtype == torch.float32
                loss.backward(retain_graph=True)
                first_pass = (list(log), grads(model))
                log.clear()
                model.zero_grad()
                applying[0] = True
                loss.backward()
                second_pass = (list(log), grads(model))
                assert all(m.weight.grad is None for m in layers), "autograd must not receive weight gradients"
                changed = sum(not torch.equal(ternary_codes(m.weight)[0], first[m][0]) for m in layers)
                assert changed == len(layers), "the simulated update must change every layer's codes"
                with torch.no_grad():
                    for m, w in zip(layers, w0):
                        m.weight.copy_(w)
                return loss, first_pass, second_pass, calls

            l0, ref1, ref2, calls0 = two_passes(False)
            l1, got1, got2, calls1 = two_passes(True)
            assert torch.equal(l0, l1)
            assert set(calls0.values()) == {1} and set(calls1.values()) == {3}, "codes are read once per forward and once per rebuilt block"
            order = [n for n, _ in ref1[0]]
            assert len(order) == len(layers) == len(set(order)), "one callback per layer per pass"
            for tag, (log, small), (rlog, rsmall) in (("pass 1", got1, ref1), ("pass 2", got2, ref2), ("pass 2 vs pass 1", got2, got1)):
                assert [n for n, _ in log] == order, f"{tag}: every callback once, in the order backward reaches the layers"
                for (n, g), (_, r) in zip(log, rlog):
                    check_rc(f"recompute + callbacks {name} {var} amp={amp} {tag} d/d{n}.weight", g, r, amp)
                assert small.keys() == rsmall.keys()
                for n in rsmall:
                    check_rc(f"recompute + callbacks {name} {var} amp={amp} {tag} d/d{n}", small[n], rsmall[n], amp)
            n_rc += 1
print(f"block recomputation, codes only + callbacks, two passes with retain_graph: {n_rc} cases: one callback per layer "
      f"per pass, same order; codes read again only before the layer's update; {rc['same']} of {rc['tensors']} gradient "
      f"tensors bit-identical (each pass vs no recomputation, pass 2 vs pass 1)   ({time.time() - t0:.1f}s)")

# on_embed_grad through lean_forward: head gradient to the callback, lookup gradient through autograd
torch.manual_seed(5)
cfg = Config(**{**ODD, "act_bits": 4, "hadamard": True})
model = TernaryLM(cfg).to(dev)
randomize(model)
x, y = batch(cfg)
l0, ref = run_lean(model, x, y, False, pack=True, fuse=True)
for recompute in (False, True):
    box = []
    model.zero_grad()
    l1 = lean_forward(model, x, y, chunk=40, pack=True, fuse=True, recompute=recompute, on_embed_grad=box.append)
    assert torch.equal(l0, l1) and len(box) == 1 and l1.grad_fn.saved_tensors[1] is None
    l1.backward()
    got = grads(model)
    check("on_embed_grad: head part + lookup part d/dembed.weight", box[0] + got["embed.weight"], ref["embed.weight"])
    assert all(torch.equal(got[n], ref[n]) for n in ref if n != "embed.weight") or not EXACT
print("lean_forward on_embed_grad: callback gradient + autograd's lookup gradient = the embedding gradient; other gradients unchanged")


# ----------------------------------------------------------------------------
# 5c. fast path (torch.compile'd arithmetic) against the default path
# ----------------------------------------------------------------------------
# On the GPU the compiled kernels differ from the default ones in last bits (fused multiply-adds, another
# summation order). A last-bit change can move a value across a rounding boundary of the 4-bit quantizer, and
# everything after that differs by one code step. So the comparison has three parts:
#   A  one layer: the saved state of the forward (codes, scales) and, on identical saved state, the backward
#   B  the whole model without the activation quantizer, where nothing is discrete inside the compiled code
#   C  the whole model at 4 bits in the configuration tbt/real.py uses (codes from a source, weight gradients to
#      a callback), next to what two small changes of the embedding do to the default path
# The fast path also compares each compiled function with the default arithmetic the first time it sees a shape
# and falls back when they disagree (the GPU backend produced wrong codes in one configuration, 2026-11-22);
# part 0 tests that mechanism, and the functions that fell back are listed at the end.
# On the CPU the backend is aot_eager: the same trace through the same kernels, so everything is identical
# there and the test checks the plumbing. --fast_backend overrides.
if not args.skip_fast:
    import torch._dynamo.utils as dynamo_utils
    FAST_BACKEND = args.fast_backend or ("inductor" if dev == "cuda" else "aot_eager")
    lean_mod.configure(backend=FAST_BACKEND)
    t0 = time.time()
    worst["fast"] = (0.0, "")
    # every new shape is one more compile, so the CPU run (which only checks the plumbing) uses fewer of them
    FAST_MODELS = ((ODD, "odd", dict(hadamard=True, hadamard_layers="all", bias=True)), (PROXY, "proxy", dict()))[:1 if dev == "cpu" else 2]
    if args.fast_models:
        FAST_MODELS = tuple(m for m in FAST_MODELS if m[1] == args.fast_models)

    # 0. the fast path checks its compiled functions against the default arithmetic (verify="first"). That check
    #    itself: the float form of the packing gives the same bytes; a wrong compiled result is caught, reported
    #    and replaced by the default result; the packing fault measured on the GPU is caught; one flipped code is not.
    qf = torch.randint(-8, 8, (5, 7, 33), device=dev).float()
    assert torch.equal(lean_mod._pack_float(qf), pack_nibbles(qf.to(torch.int8)))
    assert torch.equal(lean_mod._pack_float(qf[..., :32]), pack_nibbles(qf[..., :32].to(torch.int8)))
    real_compile = torch.compile
    torch.compile = lambda f, backend=None: (lambda *a: tuple(1.01 * t for t in f(*a)))     # a "compiler" that is 1% off
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xx, gg = torch.randn(4, 9, 16, device=dev), torch.rand(16, device=dev) + 0.5
            got = lean_mod._fast(lean_mod._norm_forward, "self-test", check=lean_mod._check_floats)(xx, gg, 1e-6)
    finally:
        torch.compile = real_compile
    ref = lean_mod._norm_forward(xx, gg, 1e-6)
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1]), "a wrong compiled result was returned"
    assert len(caught) == 1 and "differs from the default arithmetic" in str(caught[0].message)
    bad = [k for k in lean_mod._FAILED if "self-test" in k]
    assert len(bad) == 1
    for k in bad:
        del lean_mod._FAILED[k], lean_mod._COMPILED[k], lean_mod._CHECKS[k]
    qq = torch.randint(-8, 8, (4, 50, 32), device=dev, dtype=torch.int8)
    good, pairs = pack_nibbles(qq), qq.reshape(4, 50, 16, 2)
    wrong = pairs[..., 0].to(torch.uint8) | ((pairs[..., 1] + 8).to(torch.uint8) << 4)      # low nibble without its +8
    yy, ss = torch.randn(4, 50, 8, device=dev), torch.rand(4, 50, 1, device=dev) + 1
    largs = (None, torch.ones(32, device=dev))
    one = good.clone()
    one[0, 0, 0] ^= 1
    assert lean_mod._check_layer_forward((yy, good, ss), (yy, good, ss), largs)[1] is None
    assert lean_mod._check_layer_forward((yy, one, ss), (yy, good, ss), largs)[1] is None
    assert lean_mod._check_layer_forward((yy, wrong, ss), (yy, good, ss), largs)[1] is not None
    assert lean_mod._check_layer_forward((yy * 1.01, good, ss), (yy, good, ss), largs)[1] is not None
    assert lean_mod._check_layer_forward((yy, good, ss * 1.01), (yy, good, ss), largs)[1] is not None
    # the bf16 rounding written in integer arithmetic is the cast, including ties, overflow to inf and signed zeros
    t = torch.cat([torch.randn(100000, device=dev) * torch.logspace(-30, 30, 100000, device=dev),
                   torch.tensor([0.0, -0.0, 1.0, 1.00390625, 1.01171875, 3.3e38, -3.4e38, float("inf"), 1e-40, -1e-45], device=dev)])
    assert torch.equal(lean_mod._round_bf16(t).view(torch.int32), t.to(torch.bfloat16).float().view(torch.int32))
    print("fast path self-check: float packing gives the same bytes; a compiled result 1% off is caught and replaced by the "
          "default result; the GPU packing fault (low nibble without +8) is caught; one flipped code passes; integer-arithmetic "
          "bf16 rounding equals the cast")

    # A. one layer
    a_stats = dict(flips=0, codes=0, s=0.0, y=0.0, bwd=0.0, same=0, strict=0)
    for amp in (False, True):
        tol_y, tol_b = (FAST_TOL_BF16, FAST_TOL_BF16) if amp else (FAST_TOL, FAST_TOL)
        for name, pre, i, o, had, bias, lead in (("qkv-like", None, 256, 768, False, False, (8, 64)),
                                                 ("o-plain", "merge_heads", 256, 256, False, False, (8, 64)),
                                                 ("o-like", "merge_heads", 256, 256, True, True, (8, 64)),
                                                 ("down-like", "relu2_gate", 768, 256, False, True, (8, 64)),
                                                 ("odd", None, 60, 75, True, True, (3, 33))):
            m = BitLinear(i, o, act_bits=4, hadamard=had, bias=bias).to(dev)
            randomize(m)
            tern, scale = ternary_codes(m.weight)
            if pre == "merge_heads":
                xs = (torch.randn(lead[0], 4, lead[1], i // 4, device=dev),)
            elif pre == "relu2_gate":
                xs = (torch.randn(*lead, i, device=dev), torch.randn(*lead, i, device=dev))
            else:
                xs = (torch.randn(*lead, i, device=dev) * 2,)
            if amp and pre is not None:              # these layers get bf16 inputs under autocast
                xs = tuple(t.bfloat16() for t in xs)
            xs = tuple(t.requires_grad_() for t in xs)
            st = {}
            for fast in (False, True):
                with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
                    y = lean_bitlinear(xs if pre == "relu2_gate" else xs[0], tern, scale, m.norm.weight, m.bias,
                                       hadamard=m.h if had else None, pack=True, pre=pre, on_weight_grad=lambda g: None, fast=fast)
                sv = y.grad_fn.saved_tensors
                st[fast] = (y.detach(), sv[7], sv[8], sv[9])
            (y0, c0, s0, r0), (y1, c1, s1, r1) = st[False], st[True]
            assert c1.dtype == c0.dtype == torch.uint8 and c1.shape == c0.shape and y1.dtype == y0.dtype
            flip = unpack_nibbles(c0, i) != unpack_nibbles(c1, i)
            keep = ~flip.any(-1)
            tag = f"fast layer {name} amp={amp}"
            same = torch.equal(c1, c0) and torch.equal(y1, y0) and torch.equal(s1, s0) and torch.equal(r1, r0)
            # On the CPU the compiled forward gives the default path's bits. On the GPU the compiled inverse rms is
            # summed in another order and differs in the last bit; under bf16 autocast that bit can move a 4-bit
            # code on a rounding boundary by one step, and with a bf16 layer input the quantizer scale by one bf16
            # step. These are the bounds the library's run-time check (_check_layer_forward_in) accepts.
            strict = dev == "cpu"
            bf16_in = amp and pre is not None and not strict
            a_stats["same"] += same
            a_stats["strict"] += strict
            assert same or not strict, f"{tag}: the compiled forward does not give the default path's bits"
            a_stats["flips"] += int(flip.sum())
            a_stats["codes"] += flip.numel()
            assert flip.float().mean().item() <= lean_mod._FLIP_MAX, f"{tag}: {int(flip.sum())} of {flip.numel()} codes differ"
            step = (unpack_nibbles(c0, i).int() - unpack_nibbles(c1, i).int()).abs().max().item()
            assert step <= 1, f"{tag}: a code moved by {step} steps"
            a_stats["s"] = max(a_stats["s"], check(tag + " quantizer scale", s1, s0, BF16_STEP if bf16_in else FAST_TOL, "fast"),
                               check(tag + " inverse rms", r1, r0, FAST_TOL, "fast"))
            e_y = ((y1.float() - y0.float())[keep].abs().max() / y0.float().abs().max()).item()
            assert e_y <= tol_y, f"{tag}: output differs by {e_y:.1e} on tokens whose codes agree"
            a_stats["y"] = max(a_stats["y"], e_y)
            # the backward, plain against compiled, on the same saved state
            a, b = (xs[0].detach(), xs[1].detach()) if pre == "relu2_gate" else (xs[0].detach(), None)
            dy = torch.randn_like(y0)
            bargs = (dy, a, b, m.norm.weight.detach(), tern, scale, None, m.h if had else None, c0, s0, r0, pre, True,
                     bias, True, b is not None, True, True)
            with torch.autocast(device_type=dev, enabled=False):
                ref = lean_mod._core_layer_backward(*bargs)
                got = lean_mod._fast_layer_backward(*bargs[:13], bargs[13:])
            for k, g, r in zip(("d/da", "d/db", "d/dgain", "d/dbias", "d/dW"), got, ref):
                assert (g is None) == (r is None)
                if r is not None:
                    a_stats["bwd"] = max(a_stats["bwd"], check(f"{tag} backward {k}", g, r, tol_b, "fast"))
    print(f"fast path [{FAST_BACKEND}], one layer, 10 cases (5 layer kinds, fp32 and bf16 autocast): codes that differ "
          f"{a_stats['flips']} of {a_stats['codes']}; scales {a_stats['s']:.1e}; output where codes agree {a_stats['y']:.1e}; "
          f"backward on identical saved state {a_stats['bwd']:.1e}; forward bit-identical (output, codes, scales) in "
          f"{a_stats['same']} of 10 (required in {a_stats['strict']})   ({time.time() - t0:.1f}s)")

    # B and C. the whole model
    def run_real(model, x, y, amp, src, **kw):
        """The configuration tbt/real.py uses: codes from a source, every weight gradient to a callback, packed
        codes, fused inputs. Returns the loss and all gradients, the callbacks' under '<layer>.weight (callback)'."""
        model.zero_grad()
        wg = {}
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
            loss = lean_forward(model, x, y, chunk=40, pack=True, fuse=True, ternary_source=src,
                                on_weight_grad=lambda m, g: wg.__setitem__(m, g.detach().float().clone()), **kw)
        loss.backward()
        g = grads(model)
        names = {m: n for n, m in model.named_modules()}
        g.update({names[m] + ".weight (callback)": v for m, v in wg.items()})
        return loss, g

    def fast_case(base, var, bits, amp, seed, real):
        """fast against default, and the default path against itself after two small changes to the embedding:
        one fp32 ulp on every element, and one bf16 ulp (2^-8 relative) on one element in a thousand."""
        torch.manual_seed(seed)
        cfg = Config(**{**base, "act_bits": bits, **var})
        model = TernaryLM(cfg).to(dev)
        randomize(model)
        x, y = batch(cfg)
        if real:
            cache = {m: ternary_codes(m.weight.detach()) for m in model.bitlinears()}
            run = lambda **kw: run_real(model, x, y, amp, cache.__getitem__, **kw)  # noqa: E731
        else:
            run = lambda **kw: run_lean(model, x, y, amp, pack=True, fuse=True, **kw)  # noqa: E731
        l0, g0 = run()
        l1, g1 = run(fast=True)
        g_fp32 = None
        if amp:   # the default path in fp32: how far bf16 alone moves this model's gradient
            if real:
                _, g_fp32 = run_real(model, x, y, False, cache.__getitem__)
            else:
                _, g_fp32 = run_lean(model, x, y, False, pack=True, fuse=True)
        w = model.embed.weight
        saved = w.detach().clone()
        with torch.no_grad():
            w.copy_(torch.nextafter(w, torch.full_like(w, float("inf"))))
        la, ga = run()
        with torch.no_grad():
            w.copy_(torch.where(torch.rand_like(saved) < 1e-3, saved * (1 + 2.0 ** -8), saved))
        lb, gb = run()
        with torch.no_grad():
            w.copy_(saved)

        def cmp(lx, gx):
            flat = lambda g: torch.cat([g[n].flatten().double() for n in g0])  # noqa: E731
            cos = F.cosine_similarity(flat(gx), flat(g0), dim=0).item()
            return abs(lx.item() - l0.item()) / abs(l0.item()), 1 - cos, max(rel(gx[n], g0[n]) for n in g0)

        assert g1.keys() == g0.keys() and (not real or sum("(callback)" in k for k in g0) == len(model.bitlinears()))
        prec = None
        if g_fp32 is not None:
            flat = lambda g: torch.cat([g[n].flatten().double() for n in g0])  # noqa: E731
            dist = lambda a: 1 - F.cosine_similarity(flat(a), flat(g_fp32), dim=0).item()  # noqa: E731
            prec = (dist(g0), dist(g1))   # (default, fast) bf16 against the default path in fp32
        return cmp(l1, g1), cmp(la, ga), cmp(lb, gb), model, x, y, prec

    t0 = time.time()
    e16 = 0.0
    for base, _, var in FAST_MODELS:
        for real in (False, True):
            (dl, dc, de), _, _, _, _, _, _ = fast_case(base, var, 16, False, 6, real)
            assert dl <= 2e-6 and de <= FAST_TOL, f"fast, no activation quantizer, fp32, real={real}: loss {dl:.1e}, gradient {de:.1e}"
            e16 = max(e16, de)
    print(f"fast path, whole model without the activation quantizer, fp32, float latents and the real-path configuration "
          f"(codes from a source, weight gradients to a callback): worst gradient difference {e16:.1e} "
          f"(bound {FAST_TOL:.0e})   ({time.time() - t0:.1f}s)")
    t0 = time.time()
    for base, name, var in FAST_MODELS:
        for amp in (False, True):
            if args.fast_amp and amp != (args.fast_amp == "bf16"):
                continue
            f, n, nb, model, x, y, prec = fast_case(base, var, 4, amp, 7, True)
            print(f"fast path, whole model, 4-bit, real-path configuration, {name:5s} {'bf16' if amp else 'fp32'}: fast vs default: "
                  f"loss {f[0]:.1e}, 1 - cosine of the whole gradient {f[1]:.1e}, worst tensor {f[2]:.1e} | default vs default, "
                  f"embedding one fp32 ulp up: {n[0]:.1e}, {n[1]:.1e}, {n[2]:.1e} | one bf16 ulp on 0.1%: {nb[0]:.1e}, {nb[1]:.1e}, {nb[2]:.1e}")
            lim_l, lim_c = (FAST_LOSS_4BIT, FAST_COS_4BIT) if amp else (FAST_LOSS_4BIT_FP32, FAST_COS_4BIT_FP32)
            msg = "the fast path is further from the default path than a few code flips explain"
            assert f[0] <= lim_l, msg + " (loss)"
            if prec is not None:
                # bf16: a 4-bit model's gradient direction can be very sensitive to last-bit rounding (on the 256-wide
                # proxy at initialisation, 1 - cosine 0.40-0.43 between the default path in bf16 and in fp32). The fast
                # path rounds differently in the last bit; it must not move the gradient further from the default
                # path than bf16 itself moves it, nor be further from the fp32 gradient than the default path is.
                print(f"   bf16 against the default path in fp32, 1 - cosine: default {prec[0]:.2e}, fast {prec[1]:.2e}")
                assert f[1] <= max(lim_c, prec[0]), msg + " (direction, beyond what bf16 alone does)"
                assert prec[1] <= 1.15 * prec[0] + lim_c, "the fast path is further from the fp32 gradient than the default path"
            else:
                assert f[1] <= lim_c, msg
            # recomputation and two backward passes on the fast path, against the fast path itself
            l1, g1 = run_lean(model, x, y, amp, pack=True, fuse=True, fast=True)
            l2, g2 = run_lean(model, x, y, amp, pack=True, fuse=True, fast=True, recompute=True)
            assert torch.equal(l1, l2)
            for k in g1:
                check_rc(f"fast + recompute vs fast {name} amp={amp} d/d{k}", g2[k], g1[k], amp)
            log = []
            model.zero_grad()
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
                loss = lean_forward(model, x, y, chunk=40, pack=True, fuse=True, recompute=True, fast=True,
                                    ternary_source=lambda m: ternary_codes(m.weight), on_weight_grad=lambda m, g: log.append((m, g.clone())))
            loss.backward(retain_graph=True)
            n1 = len(log)
            loss.backward()
            assert n1 == len(model.bitlinears()) and len(log) == 2 * n1, "one callback per layer per pass"
            for (ma, ga), (mb, gb) in zip(log[:n1], log[n1:]):
                assert ma is mb
                check_rc(f"fast + recompute, pass 2 vs pass 1 {name} amp={amp}", gb, ga, amp)
            # what is kept for backward does not depend on the path
            for kw in (dict(), dict(recompute=True)):
                kept = []
                for fast in (False, True):
                    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
                        loss = lean_forward(model, x, y, chunk=40, pack=True, fuse=True, fast=fast, **kw)
                    kept.append(sorted((r["node"], r["field"], r["shape"], str(r["dtype"]), r["bytes"]) for r in saved_for_backward(loss, {3, 99})))
                    del loss
                # 2026-12-05: was equality. The fast path's hand-written split + rotary step (_SplitRopeFn) saves
                # nothing, where autograd's MulBackward0 saves cos / sin, so the fast path may keep LESS, never more.
                # 2026-12-21: compared as bytes per autograd node and dtype, not tensor by tensor: with the fused FFN
                # backward (configure(fused_ffn_bwd=...), on by default on the compiled CUDA path under autocast) the
                # down layer keeps the gate_up output unsplit, one [..., 2F] tensor, where the default path keeps gate
                # and up as two [..., F] halves: the same bytes.
                from collections import Counter

                def by_node(rows):
                    c = Counter()
                    for node, _field, _shape, dt, nbytes in rows:
                        c[(node, dt)] += nbytes
                    return c
                fast_b, default_b = by_node(kept[1]), by_node(kept[0])
                more = sorted((k, v, default_b[k]) for k, v in fast_b.items() if v > default_b[k])
                assert not more, f"the fast path keeps more for backward (node, dtype, fast bytes, default bytes): {more[:4]}"
                assert sum(r[4] for r in kept[1]) <= sum(r[4] for r in kept[0])
    # every call compared with the default arithmetic, not only the first of each shape: two more steps
    n_failed = len(lean_mod.fast_info()["failed"])
    lean_mod.configure(verify="always")
    cache = {m: ternary_codes(m.weight.detach()) for m in model.bitlinears()}
    run_real(model, x, y, True, cache.__getitem__, fast=True)
    run_real(model, x, y, False, cache.__getitem__, fast=True, recompute=True)
    lean_mod.configure(verify="first")
    info = lean_mod.fast_info()
    assert len(info["failed"]) == n_failed, "a compiled function passed its first comparison and failed a later one"
    for k, v in info["failed"].items():
        print(f"  fast path falls back to the default arithmetic: {k}: {v}")
    assert not info["failed"] or FAST_BACKEND != "aot_eager", info["failed"]
    n_checks, worst_check = sum(v[0] for v in info["checks"].values()), max([v[1] for v in info["checks"].values()] or [0.0])
    assert not dynamo_utils.counters["graph_break"], dict(dynamo_utils.counters["graph_break"])
    # the module switch, which is how a caller that passes neither keyword (tbt/real.py) gets both
    lean_mod.configure(fast=True, recompute=True)
    loss = lean_forward(model, x, y, chunk=40)
    nodes = {r["node"] for r in saved_for_backward(loss, {3, 99})}
    assert loss.grad_fn.n_inputs == 9 and "_RecomputeBlockFnBackward" in nodes
    lean_mod.configure(fast=False, recompute=False)
    loss = lean_forward(model, x, y, chunk=40)
    assert loss.grad_fn.n_inputs == 7 and "_RecomputeBlockFnBackward" not in {r["node"] for r in saved_for_backward(loss, {3, 99})}
    del loss
    print(f"fast path: recomputation and two passes equal to the fast path itself; no more kept for backward than on the "
          f"default path; {len(info['compiled'])} compiled functions, {len(info['failed'])} fell back to the default "
          f"arithmetic, {n_checks} comparisons with the default arithmetic (largest difference {worst_check:.1e}), "
          f"no graph breaks; configure() switch ok   ({time.time() - t0:.1f}s)")


# ----------------------------------------------------------------------------
# 6. what each path keeps for backward, full-scale shape
# ----------------------------------------------------------------------------
def count(loss, cfg, bsz, seq):
    """bytes per token kept for backward: (total, body, head) by saved-tensor bytes and by whole allocations."""
    recs = [r for r in saved_for_backward(loss, {bsz, bsz * seq}) if r["activation"]]
    out = {}
    for key in ("bytes", "storage_bytes"):
        head = sum(r[key] for r in recs if r["node"].startswith("_ChunkedCE") or cfg.vocab_size in r["shape"])
        total = sum(r[key] for r in recs)
        out[key] = (total / (bsz * seq), (total - head) / (bsz * seq), head / (bsz * seq))
    return out, recs


if not args.skip_memory:
    t0 = time.time()
    torch.manual_seed(0)
    cfg = Config(vocab_size=50304, seq_len=256, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, act_bits=4)
    model = TernaryLM(cfg).to(dev).train()
    bsz, seq = 3, 200                      # neither collides with a model dimension
    tokens = bsz * seq
    x, y = batch(cfg, bsz, seq)
    FLOOR = 12816
    gib = 16384 / 2 ** 30
    print("\nkept alive for backward, full-scale shape (d_model 512, 8 layers, FFN 1536, vocabulary 50304), bf16 autocast")
    print("bytes per token; 'allocated' counts whole allocations (a saved view pins the tensor it was cut from)")
    print(f"  {'':36s}{'saved tensors':>14}{'allocated':>11}{'body':>10}{'head':>9}{'body/layer':>12}{'vs floor':>10}{'GiB at 16,384 tokens':>22}")
    rows = {}
    for label, kw in (("autograd, model(x, y)", None), ("lean, int8 codes", dict()), ("lean, packed codes", dict(pack=True)),
                      ("lean, packed codes + fused inputs", dict(pack=True, fuse=True)),
                      ("lean, packed + fused + recompute", dict(pack=True, fuse=True, recompute=True))):
        with torch.autocast(**AC):
            loss = model(x, y)[1] if kw is None else lean_forward(model, x, y, chunk=256, **kw)
        c, recs = count(loss, cfg, bsz, seq)
        tot, body, head = c["storage_bytes"]
        rows[label] = c
        print(f"  {label:36s}{c['bytes'][0]:>14,.0f}{tot:>11,.0f}{body:>10,.0f}{head:>9,.0f}{body / cfg.n_layers:>12,.0f}"
              f"{body / cfg.n_layers / FLOOR:>9.2f}x{tot * gib:>22.2f}")
        if kw is not None:
            lean = [r for r in recs if r["node"].startswith(("_LeanLayer", "_LeanNorm", "_Relu2", "_ChunkedCE", "_RecomputeBlock"))]
            # the only fp32 [tokens, width] tensors the lean functions keep are references to their own fp32
            # inputs (the residual stream, which is fp32 under autocast); nothing fp32 is created and kept
            wide32 = [r for r in lean if r["dtype"] == torch.float32 and r["shape"][-1] > 1]
            if dev == "cuda" and not kw.get("fuse") and not kw.get("recompute"):
                # CUDA autocast runs pow in fp32, so without fuse the FFN product relu(gate)^2 * up (the down
                # layer's input) is fp32 and kept as such: one [tokens, ffn] fp32 tensor per block. Full-precision
                # memory, listed in docs/limitations.md (low-bit plan: keep codes, recompute gate/up). fuse=True,
                # RealTrainer's default, keeps gate and up instead.
                ffn32 = [r for r in wide32 if r["node"] == "_LeanLayerFnBackward" and r["shape"][-1] == cfg.ffn_dim]
                assert len(ffn32) == cfg.n_layers, ffn32
                wide32 = [r for r in wide32 if r not in ffn32]
            assert all(r["field"] == "saved0" and r["shape"][-1] == cfg.d_model for r in wide32), wide32
            if kw.get("recompute"):
                assert len(wide32) == cfg.n_layers + 1, len(wide32)       # each block's input, final norm input
                assert not any(r["node"].startswith(("_LeanLayer", "_Relu2", "ScaledDot")) for r in recs), "a block's graph was kept"
                # each block's fp32 input and the final norm's, the token indices (int64) and one scalar per token
                assert body == (cfg.n_layers + 1) * cfg.d_model * 4 + 8 + 4, body
            else:
                assert len(wide32) == 2 * cfg.n_layers + 1, len(wide32)   # qkv and gate_up inputs, final norm input
            assert not any(cfg.vocab_size in r["shape"] for r in recs), "a tokens x vocabulary tensor is kept"
            if kw.get("fuse"):
                by = {}
                for r in recs:
                    k = (r["node"].replace("FnBackward", "").replace("Backward0", ""), r["field"],
                         str(r["dtype"]).replace("torch.", ""), r["shape"][-1])
                    by[k] = by.get(k, 0) + r["storage_bytes"]
                print("    what the leanest variant keeps (node, field, dtype, last dimension, bytes per token):")
                for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
                    if v:
                        print(f"      {k[0]:44s}{k[1]:10s}{k[2]:10s}{k[3]:>6}{v / tokens:>10,.0f}")
        del loss
    b_saved, b_alloc = rows["autograd, model(x, y)"]["bytes"], rows["autograd, model(x, y)"]["storage_bytes"]
    a_alloc = rows["lean, packed codes + fused inputs"]["storage_bytes"]
    if dev == "cuda":
        # CUDA autocast keeps pow in fp32, so autograd's own FFN keeps fp32 squares and products the CPU plan (bf16)
        # does not count; the plan's figure is the CPU one
        print(f"  autograd keeps {b_saved[0]:,.0f} bytes per token on CUDA (CPU build plan 558,996: CUDA autocast runs "
              "the FFN square in fp32)")
        assert 558996 <= b_saved[0] < 558996 * 1.25, b_saved[0]
    else:
        assert abs(b_saved[0] - 558996) / 558996 < 0.01, f"autograd count {b_saved[0]} does not reproduce the build plan"
    assert rows["lean, int8 codes"]["storage_bytes"][0] < b_alloc[0] / 3
    assert a_alloc[0] < b_alloc[0] / 4 and a_alloc[1] < b_alloc[1] / 3 and a_alloc[2] == cfg.d_model * 2
    print(f"  autograd -> leanest, allocated: total {b_alloc[0] / a_alloc[0]:.1f}x smaller, body {b_alloc[1] / a_alloc[1]:.2f}x, "
          f"head {b_alloc[2] / a_alloc[2]:.0f}x   ({time.time() - t0:.1f}s)")
    r_alloc = rows["lean, packed + fused + recompute"]["storage_bytes"]
    print(f"  leanest -> with recomputation, allocated: total {a_alloc[0]:,.0f} -> {r_alloc[0]:,.0f} ({a_alloc[0] / r_alloc[0]:.1f}x smaller), "
          f"per layer {a_alloc[1] / cfg.n_layers:,.0f} -> {r_alloc[1] / cfg.n_layers:,.0f}; autograd -> with recomputation "
          f"{b_alloc[0] / r_alloc[0]:.0f}x")
    print(f"  the block being backpropagated holds, on top of that and only while it runs, "
          f"{(a_alloc[1] - r_alloc[1]) / cfg.n_layers:,.0f} bytes per token (one block's lean graph without its input)")

# ----------------------------------------------------------------------------
# 6b. CPU time of one step (forward + backward) with and without recomputation, full-scale shape
# ----------------------------------------------------------------------------
if dev == "cpu" and not args.skip_time:
    torch.manual_seed(0)
    cfg = Config(vocab_size=50304, seq_len=256, d_model=512, n_layers=8, n_heads=8, ffn_dim=1536, act_bits=4)
    model = TernaryLM(cfg).train()
    x, y = batch(cfg, 4, 256)

    def one_step(amp, passes, kw):
        model.zero_grad()
        t = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            loss = model(x, y)[1] if kw is None else lean_forward(model, x, y, chunk=256, **kw)
        t_fwd = time.perf_counter() - t
        for i in range(passes):
            loss.backward(retain_graph=i < passes - 1)
        return time.perf_counter() - t, t_fwd

    print(f"\nCPU time of one step, full-scale shape, {x.numel()} tokens, {torch.get_num_threads()} threads, best of 3 "
          f"(seconds; forward call alone in brackets)")
    lean_kw = dict(pack=True, fuse=True)
    for amp in (False, True):
        res = {}
        for label, passes, kw in (("autograd", 1, None), ("lean", 1, lean_kw), ("lean + recompute", 1, dict(lean_kw, recompute=True)),
                                  ("lean, two backward passes", 2, lean_kw),
                                  ("lean + recompute, two backward passes", 2, dict(lean_kw, recompute=True))):
            res[label] = min(one_step(amp, passes, kw) for _ in range(3))
        print(f"  {'bf16 autocast' if amp else 'fp32'}: " + "; ".join(f"{k} {v[0]:.2f} [{v[1]:.2f}]" for k, v in res.items()))
        print(f"    recomputation costs {res['lean + recompute'][0] / res['lean'][0]:.2f}x the time of a one-pass step and "
              f"{res['lean + recompute, two backward passes'][0] / res['lean, two backward passes'][0]:.2f}x of a two-pass step; "
              f"the forward call is {res['lean'][1] / res['lean'][0]:.0%} of a one-pass lean step")

# ----------------------------------------------------------------------------
# 7. torch.compile (observation only)
# ----------------------------------------------------------------------------
if args.compile:
    import torch._dynamo as dynamo
    torch.manual_seed(0)
    cfg = Config(**{**ODD, "act_bits": 4, "hadamard": True})
    model = TernaryLM(cfg).to(dev)
    x, y = batch(cfg)
    got_w = {}
    modes = {"latent receives the weight gradient": dict(pack=True, fuse=True),
             "codes only + callback": dict(pack=True, fuse=True, ternary_source=lambda m: ternary_codes(m.weight),
                                           on_weight_grad=lambda layer, g: got_w.__setitem__(layer, g))}
    for mode, kw in modes.items():
        fwd = lambda a, b: lean_forward(model, a, b, **kw)  # noqa: E731
        model.zero_grad()
        got_w.clear()
        l0 = fwd(x, y)
        l0.backward()
        ref, ref_w = grads(model), dict(got_w)
        for backend in ("aot_eager", "inductor"):
            dynamo.reset()
            model.zero_grad()
            got_w.clear()
            try:
                loss = torch.compile(fwd, backend=backend)(x, y)
                loss.backward()
                got = grads(model)
                assert got.keys() == ref.keys() and got_w.keys() == ref_w.keys()
                e = max([rel(g, ref[n]) for n, g in got.items()] + [rel(g, ref_w[k]) for k, g in got_w.items()])
                dynamo.reset()
                ex = dynamo.explain(fwd)(x, y)
                print(f"torch.compile [{mode}] backend={backend}: ran; loss {loss.item():.7f} vs uncompiled {l0.item():.7f}; "
                      f"worst gradient diff vs uncompiled lean {e:.1e}; graphs {ex.graph_count}, graph breaks {ex.graph_break_count}")
                for r in list(dict.fromkeys(str(r.reason).splitlines()[0][:160] for r in ex.break_reasons))[:3]:
                    print("   break reason:", r)
            except Exception as ex:  # noqa: BLE001
                print(f"torch.compile [{mode}] backend={backend}: failed: {type(ex).__name__}: {str(ex).splitlines()[0][:160]}")
    dynamo.reset()

print(f"\nfp32 tolerance {TOL:.0e} (relative to each tensor's largest entry). worst fp32 gradient error {worst['fp32'][0]:.2e} "
      f"at: {worst['fp32'][1]}")
print(f"bf16 tolerance {TOL_BF16:.0e}. worst bf16 gradient error {worst['bf16'][0]:.2e} at: {worst['bf16'][1]}")
print(f"block recomputation against no recomputation (fp32 and bf16): worst gradient difference {worst['recompute'][0]:.2e}"
      + (f" at: {worst['recompute'][1]}" if worst["recompute"][0] else " (bit-identical)"))
print("all lean checks passed")
