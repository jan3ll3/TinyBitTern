"""Peak memory of one training step, split into its terms. Also the shared helpers of bench/.

One measurement ("point") is one shape, one optimizer, one batch, compiled or not:

  weights          bytes of parameters and buffers (allocator reading after the model is built)
  optimizer state  what the optimizers hold between steps
  gradients        what is live after backward, before the optimizer step
  saved, body      what the graph keeps for backward when the loss is taken on the final norm output
  saved, head      the same for the real loss, minus the body
  stage peaks      forward without grad, forward with grad, backward, clip + optimizer step
  step peak        torch.cuda.max_memory_allocated over 5 whole steps (build_plan.md section 3.4)

Every number is a difference of allocator readings around a stage (GPU: torch.cuda.memory_allocated and
max_memory_allocated; CPU: the profiler's allocation events). Without --compile the autograd graph is also
walked and its saved tensors are counted by kind, which reproduces the CPU table of build_plan.md 1.3.

Paths (--path):
  train   train.py's step: autograd through tbt/model.py, fp32 AdamW (--opt fp32) or the simulated candidate
          (--opt lowbit), eager or under torch.compile (--compile, what train.py runs by default)
  real    tbt/real.py's RealTrainer: packed optimizer state, lean backward, update inside backward. Never
          compiled. --clip_passes two|one picks the number of backward passes, --chunk the head's chunk.

  python benchmarks/memprof.py --shape full --opt fp32 --compile          # one point, staged
  python benchmarks/memprof.py --shape full --path real --clip_passes two
  python benchmarks/memprof.py --shape d1024 --opt fp32 --compile --sweep # largest batch that fits under --cap_gib
  python benchmarks/memprof.py --dims 576,30,9,1536,49152 --path real --sweep     # any shape: d_model,layers,heads,ffn[,vocab]
  python benchmarks/memprof.py --path real --ladder 16,20,24,28,32 --batch 8      # largest d=64k x k layers that fits
  python benchmarks/memprof.py --device cpu --shape tiny --opt lowbit     # dry run
  python benchmarks/memprof.py --device cpu --shape tiny --path real      # dry run

Note on "forward without grad": the model takes its eval branch under no_grad (integer matmul in fp32),
so that stage measures the eval path, not the training path with saving switched off.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tbt.lowbit_opt import LowBitAdamW  # noqa: E402
from tbt.model import Config, TernaryLM  # noqa: E402
from tbt.quant import BitLinear  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
LOCK = ROOT / ".gpu.lock"
GIB = 2 ** 30

# batch x seq is the recipe's tokens per step. "full" is what runs/full used: batch 32 x seq 512.
SHAPES = {
    "tiny":  dict(vocab=512,   d_model=64,   n_layers=2,  n_heads=2,  ffn_dim=192,  seq=32,  batch=4,  data=None),
    "proxy": dict(vocab=8192,  d_model=256,  n_layers=8,  n_heads=4,  ffn_dim=768,  seq=256, batch=64, data="data_ts8k"),
    "full":  dict(vocab=50304, d_model=512,  n_layers=8,  n_heads=8,  ffn_dim=1536, seq=512, batch=32, data="data_ts"),
    "d1024": dict(vocab=50304, d_model=1024, n_layers=16, n_heads=16, ffn_dim=3072, seq=512, batch=8,  data="data_ts"),
    # SmolLM2-135M's sizes in this project's model class (the real SmolLM2 layer layout differs): a size test only.
    # Random tokens: the data sets use a larger vocabulary.
    "smol135": dict(vocab=49152, d_model=576, n_layers=30, n_heads=9, ffn_dim=1536, seq=512, batch=8, data=None),
}


# ------------------------------------------------------------------------------------------------
# shared helpers (stepprof.py and gemm_bench.py import these)
# ------------------------------------------------------------------------------------------------

def smi():
    """(utilization %, MiB used) from nvidia-smi, or None if it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        u, m = (float(v) for v in out.split(","))
        return u, m
    except Exception:
        return None


def gpu_state(samples=3, gap=1.0):
    """Highest utilization and memory in use over a few readings, taken BEFORE this process touches the GPU."""
    seen = []
    for i in range(samples):
        s = smi()
        if s:
            seen.append(s)
        if i + 1 < samples:
            time.sleep(gap)
    if not seen:
        return {"read": False}
    return {"read": True, "util_pct": max(s[0] for s in seen), "used_mib": max(s[1] for s in seen),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def busy_exit(msg):
    """Exit code 3 = the GPU was busy or locked, nothing was measured (a caller may retry later)."""
    print(msg, flush=True)
    sys.exit(3)


def quiet(state, max_util=10.0, max_mib=1024.0):
    return bool(state.get("read")) and state["util_pct"] < max_util and state["used_mib"] < max_mib


def _pid_alive(pid):
    """True if a process with this id exists (on Windows through OpenProcess, elsewhere signal 0)."""
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259                           # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stale_lock():
    """The lock's owner pid if that process no longer runs (a killed benchmark leaves its lock behind), else None."""
    with contextlib.suppress(Exception):
        words = (LOCK / "owner.txt").read_text().split()
        pid = int(words[words.index("pid") + 1])
        if not _pid_alive(pid):
            return pid
    return None


@contextlib.contextmanager
def gpu_lock(name, device, wait_s=0):
    """Hold <repository root>/.gpu.lock (a directory; creating it fails if another process has it).

    A child process started by a script that already holds the lock sets TBT_GPU_LOCK_HELD and skips this."""
    if device != "cuda" or os.environ.get("TBT_GPU_LOCK_HELD"):
        yield
        return
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            break
        except FileExistsError:
            dead = _stale_lock()
            if dead is not None:
                print(f"GPU lock {LOCK}: its owner (pid {dead}) is no longer running; taking it over", flush=True)
                shutil.rmtree(LOCK, ignore_errors=True)
                continue
            if time.time() - t0 >= wait_s:
                owner = ""
                with contextlib.suppress(Exception):
                    owner = (LOCK / "owner.txt").read_text().strip()
                busy_exit(f"GPU lock {LOCK} is held ({owner}); not running.")
            time.sleep(15)
    (LOCK / "owner.txt").write_text(f"{name} pid {os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    os.environ["TBT_GPU_LOCK_HELD"] = "1"
    try:
        yield
    finally:
        os.environ.pop("TBT_GPU_LOCK_HELD", None)
        shutil.rmtree(LOCK, ignore_errors=True)


def build_model(shape, device, act_bits=4, seq=None):
    s = SHAPES[shape] if isinstance(shape, str) else shape
    cfg = Config(vocab_size=s["vocab"], seq_len=seq or s["seq"], d_model=s["d_model"], n_layers=s["n_layers"],
                 n_heads=s["n_heads"], ffn_dim=s["ffn_dim"], quant="ternary", act_bits=act_bits)
    return TernaryLM(cfg).to(device).train()


def build_opts(model, kind, device, lr=3e-3, wd=0.1):
    """The optimizers train.py builds. fp32: one fused AdamW. lowbit: the simulated candidate for the ternary
    weights (8-bit midrise latent, stochastic rounding, 4-bit m and v) and AdamW for the rest."""
    is_decay = lambda n, p: p.dim() >= 2 and "embed" not in n  # noqa: E731
    named = list(model.named_parameters())
    tern = {id(m.weight) for m in model.modules() if isinstance(m, BitLinear)} if kind == "lowbit" else set()

    def groups(keep):
        gs = [{"params": [p for n, p in named if is_decay(n, p) and keep(id(p))], "weight_decay": wd},
              {"params": [p for n, p in named if not is_decay(n, p) and keep(id(p))], "weight_decay": 0.0}]
        return [g for g in gs if g["params"]]

    opts = [torch.optim.AdamW(groups(lambda i: i not in tern), lr=lr, betas=(0.9, 0.95), eps=1e-8,
                              fused=device == "cuda")]
    if kind == "lowbit":
        opts.append(LowBitAdamW(groups(lambda i: i in tern), lr=lr, betas=(0.9, 0.95), eps=1e-8,
                                lat_bits=8, lat_round="sr", grid="midrise", regrid_tol=0.05,
                                m_bits=4, v_bits=4, m_round="sr", v_round="rtn"))
    return opts


class BodyOnly(nn.Module):
    """The model without its output head and loss: the loss is the mean of the final norm output.
    Used only to split memory and time between the body and the head."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, idx, targets=None):
        m = self.m
        t = idx.shape[1]
        x = m.embed(idx)
        cos, sin = m.rope_cos[:t], m.rope_sin[:t]
        for blk in m.blocks:
            x = blk(x, cos, sin)
        return None, m.norm(x).float().mean()


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16)


def forward_loss(fwd, x, y, device):
    with autocast(device):
        _, loss = fwd(x, y)
    return loss


def finish_step(model, opts, clip=1.0):
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], clip)
    for o in opts:
        o.step()
        o.zero_grad(set_to_none=True)


def train_step(fwd, model, opts, x, y, device):
    loss = forward_loss(fwd, x, y, device)
    loss.backward()
    finish_step(model, opts)
    return loss


def random_batch(shape, batch, seq, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = (SHAPES[shape] if isinstance(shape, str) else shape)["vocab"]
    x = torch.randint(0, v, (batch, seq), generator=g).to(device)
    y = torch.randint(0, v, (batch, seq), generator=g).to(device)
    return x, y


def compile_info():
    """What torch.compile did so far in this process."""
    info = {}
    with contextlib.suppress(Exception):
        from torch._dynamo.utils import counters
        info["frames_ok"] = int(counters["frames"].get("ok", 0))
        info["frames_total"] = int(counters["frames"].get("total", 0))
        info["unique_graphs"] = int(counters["stats"].get("unique_graphs", 0))
        info["graph_breaks"] = {str(k)[:160]: int(v) for k, v in counters["graph_break"].items()}
    with contextlib.suppress(Exception):
        import torch._inductor.metrics as im
        info["generated_kernels"] = int(im.generated_kernel_count)
    return info


# ------------------------------------------------------------------------------------------------
# memory meter
# ------------------------------------------------------------------------------------------------

class Meter:
    """stage(fn) -> (peak, net): the highest and the final number of bytes allocated inside fn, both
    relative to what was live when it started."""

    def __init__(self, device):
        self.cuda = device == "cuda"

    def live(self):
        return torch.cuda.memory_allocated() if self.cuda else None

    def stage(self, fn):
        if self.cuda:
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - base, torch.cuda.memory_allocated() - base
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            fn()
        ev = sorted((e.start_ns(), e.nbytes()) for e in prof.profiler.kineto_results.events() if e.name() == "[memory]")
        cur = peak = 0
        for _, n in ev:
            cur += n
            peak = max(peak, cur)
        return peak, cur


def tensor_bytes(ts):
    seen, tot = set(), 0
    for t in ts:
        k = t.untyped_storage().data_ptr()
        if k not in seen:
            seen.add(k)
            tot += t.untyped_storage().nbytes()
    return tot


def opt_state_bytes(opts):
    ts = []
    for o in opts:
        for st in o.state.values():
            ts += [v for v in st.values() if torch.is_tensor(v)]
    return tensor_bytes(ts)


# ------------------------------------------------------------------------------------------------
# autograd graph walk
# ------------------------------------------------------------------------------------------------

_MM = ("MmBackward", "AddmmBackward", "LinearBackward", "MatmulBackward", "BmmBackward", "BaddbmmBackward")


def walk_saved(root, batch, seq, vocab):
    """Count the tensors that backward nodes hold, by kind. Returns bytes: 'views' counts each distinct
    saved view once (the plan's count); 'storage' counts each underlying allocation once and in full."""
    tokens = batch * seq
    seen, stack = set(), [root]
    views, stor = {}, {}
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        node = type(fn).__name__
        for name in dir(fn):
            if not name.startswith("_saved_"):
                continue
            try:
                val = getattr(fn, name)
            except Exception:
                continue
            for v in (val if isinstance(val, (tuple, list)) else [val]):
                if not (isinstance(v, torch.Tensor) and v.numel() > 1):
                    continue
                sh = tuple(v.shape)
                is_act = sh[0] == tokens or (sh[0] == batch and len(sh) >= 2 and seq in sh[1:3])
                if not is_act:
                    kind = "weight_like"
                elif vocab in sh:
                    kind = "head"
                elif "ScaledDotProduct" in node or "Attention" in node:
                    kind = "attention"
                elif node.startswith(_MM):
                    kind = "matmul_inputs"
                elif v.dtype == torch.float32:
                    kind = "fp32_norm_quant"
                elif v.dtype in (torch.bfloat16, torch.float16):
                    kind = "ffn_bf16"
                else:
                    kind = "other"
                sp = v.untyped_storage().data_ptr()
                vk = (sp, v.storage_offset(), sh, v.dtype)
                if vk not in views:
                    views[vk] = (kind, node, name[7:], str(v.dtype).replace("torch.", ""), sh,
                                 v.numel() * v.element_size())
                if sp not in stor:
                    stor[sp] = (kind, v.untyped_storage().nbytes())
        for nxt, _ in fn.next_functions:
            stack.append(nxt)
    by_view, by_stor = defaultdict(int), defaultdict(int)
    detail = defaultdict(lambda: [0, 0])
    for kind, node, field, dt, sh, nb in views.values():
        by_view[kind] += nb
        if kind != "weight_like":
            per = sh[1:] if sh[0] == tokens else tuple(d for d in sh[1:] if d != seq) or sh[1:]
            d = detail[f"{kind} | {node}.{field} {dt} {per}"]
            d[0] += nb
            d[1] += 1
    for kind, nb in stor.values():
        by_stor[kind] += nb
    top = sorted(detail.items(), key=lambda kv: -kv[1][0])[:16]
    return {"nodes": len(seen), "views": dict(by_view), "storage": dict(by_stor),
            "top": [{"what": k, "bytes": v[0], "count": v[1]} for k, v in top]}


# ------------------------------------------------------------------------------------------------
# one point
# ------------------------------------------------------------------------------------------------

def staged(meter, fwd, model, opts, x, y, device, walk=None):
    """One training step in stages. Returns peaks and nets in bytes, relative to the start of each stage."""
    box = {}
    r = {}

    def nograd():
        with torch.no_grad():
            forward_loss(fwd, x, y, device)

    def fwd_grad():
        box["loss"] = forward_loss(fwd, x, y, device)

    def bwd():
        box.pop("loss").backward()

    r["fwd_nograd_peak"], _ = meter.stage(nograd)
    r["live_before"] = meter.live()
    r["fwd_peak"], r["saved"] = meter.stage(fwd_grad)
    if walk is not None:
        r["walk"] = walk(box["loss"].grad_fn)
    r["bwd_peak"], net = meter.stage(bwd)
    r["grads"] = r["saved"] + net
    r["opt_peak"], _ = meter.stage(lambda: finish_step(model, opts))
    # peaks on top of what was live before the step (weights + optimizer state + the batch)
    r["step_peak_over_base"] = max(r["fwd_peak"], r["saved"] + r["bwd_peak"], r["grads"] + r["opt_peak"])
    r["peak_stage"] = max((r["fwd_peak"], "forward"), (r["saved"] + r["bwd_peak"], "backward"),
                          (r["grads"] + r["opt_peak"], "optimizer"))[1]
    return r


def run_real(a, res, meter, batch, seq):
    """The real path (tbt/real.py). Stages: at rest, forward (what lean_forward keeps), five whole steps."""
    from tbt.real import RealTrainer
    device, cuda, s = a.device, a.device == "cuda", SHAPES[a.shape]
    cfg = Config(vocab_size=s["vocab"], seq_len=seq, d_model=s["d_model"], n_layers=s["n_layers"],
                 n_heads=s["n_heads"], ffn_dim=s["ffn_dim"], quant="ternary", act_bits=a.act_bits)
    stage = "build"
    try:
        model = TernaryLM(cfg)                       # float model on the CPU; converted one matrix at a time
        res["params"] = sum(p.numel() for p in model.parameters())
        res["ternary_params"] = sum(m.weight.numel() for m in model.bitlinears())
        tr = RealTrainer(model, device=device, seed=0, clip_passes=a.clip_passes, chunk=a.chunk)
        sb = tr.stored_bytes()
        res["stored"] = {k: (int(v) if k != "per_ternary_weight" and k != "per_embedding_weight" else float(v))
                         for k, v in sb.items()}
        x, y = random_batch(a.shape, batch, seq, device)
        stage = "warmup"
        t0 = time.time()
        for _ in range(2):
            out = tr.step(x, y, 1e-3, 0.1)
        res["warmup_s"] = round(time.time() - t0, 1)
        res["passes"] = out["passes"]
        gc.collect()
        if cuda:
            torch.cuda.synchronize()
            res["rest_alloc"] = torch.cuda.memory_allocated()
        else:
            res["rest_alloc"] = int(sb["total"])
        # the split's vocabulary: weights = what is stored, there is no separate optimizer state or gradient
        res["weights"], res["opt_state"] = int(sb["total"]), 0

        stage = "forward"
        box = {}

        def fwd():
            box["loss"] = tr._forward(x, y)

        fwd_peak, saved = meter.stage(fwd)
        res["full"] = {"fwd_peak": fwd_peak, "saved": saved}
        with contextlib.suppress(Exception):
            from tbt.lean import saved_for_backward
            rows = saved_for_backward(box["loss"], (batch, batch * seq))
            acts = [r for r in rows if r.get("activation")]
            res["full"]["lean_saved_bytes"] = sum(r["bytes"] for r in acts)
            res["full"]["lean_saved_storage_bytes"] = sum(r["storage_bytes"] for r in acts)
        box.clear()
        tr._de = None
        gc.collect()

        stage = "steps"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(5):
                tr.step(x, y, 1e-3, 0.1)
            torch.cuda.synchronize()
            res["step_peak"] = torch.cuda.max_memory_allocated()
            res["step_peak_reserved"] = torch.cuda.max_memory_reserved()
            res["rest_alloc_after"] = torch.cuda.memory_allocated()
        else:
            pk, left = meter.stage(lambda: [tr.step(x, y, 1e-3, 0.1) for _ in range(5)])
            res["step_peak"] = res["rest_alloc"] + pk
            res["rest_alloc_after"] = res["rest_alloc"] + left
        res["step_over_rest"] = res["step_peak"] - res["rest_alloc"]
        res["ok"] = True
    except torch.OutOfMemoryError as e:
        res.update(ok=False, oom=True, oom_stage=stage, error=str(e)[:300])
    return res


def run_point(a):
    device = a.device
    cuda = device == "cuda"
    s = SHAPES[a.shape]
    batch, seq = a.batch or s["batch"], a.seq or s["seq"]
    res = {"shape": a.shape, "path": a.path, "opt": a.opt if a.path == "train" else "packed", "batch": batch, "seq": seq,
           "tokens": batch * seq, "device": device,
           "compiled": bool(a.compile), "act_bits": a.act_bits, "torch": torch.__version__,
           **{k: s[k] for k in ("vocab", "d_model", "n_layers", "ffn_dim")}}
    if a.path == "real":
        res.update(clip_passes=a.clip_passes, chunk=a.chunk)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        free, total = torch.cuda.mem_get_info()
        res["gpu_total_gib"] = total / GIB
        res["gpu_free_at_start_gib"] = free / GIB
        if a.cap_gib > 0:
            cap = min(a.cap_gib * GIB, free - 0.3 * GIB)
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
            res["cap_gib"] = cap / GIB
    torch.manual_seed(0)
    meter = Meter(device)
    if a.path == "real":
        return run_real(a, res, meter, batch, seq)
    stage = "build"
    try:
        model = build_model(a.shape, device, a.act_bits, seq)
        res["params"] = sum(p.numel() for p in model.parameters())
        res["ternary_params"] = sum(m.weight.numel() for m in model.bitlinears())
        res["weights"] = tensor_bytes(list(model.parameters()) + list(model.buffers()))
        res["weights_alloc"] = meter.live()
        opts = build_opts(model, a.opt, device)
        full = torch.compile(model) if a.compile else model
        body = None
        if not a.no_body:
            body = BodyOnly(model)
            body = torch.compile(body) if a.compile else body
        x, y = random_batch(a.shape, batch, seq, device)

        stage = "warmup"
        t0 = time.time()
        for _ in range(2):      # creates optimizer state; compiles forward, backward and the no-grad branch
            train_step(full, model, opts, x, y, device)
            if body is not None:
                train_step(body, model, opts, x, y, device)
            with torch.no_grad():
                forward_loss(full, x, y, device)
                if body is not None:
                    forward_loss(body, x, y, device)
        res["warmup_s"] = round(time.time() - t0, 1)
        gc.collect()
        res["opt_state"] = opt_state_bytes(opts)
        if cuda:
            torch.cuda.synchronize()
            res["opt_state_alloc"] = meter.live() - res["weights_alloc"] - 2 * x.numel() * 8

        stage = "staged_full"
        walk = None if a.compile else (lambda fn: walk_saved(fn, batch, seq, s["vocab"]))
        res["full"] = staged(meter, full, model, opts, x, y, device, walk)
        if body is not None:
            stage = "staged_body"
            res["body"] = staged(meter, body, model, opts, x, y, device, walk)

        stage = "steps"

        def as_train_py(n=5):
            # train.py's loop keeps `_` (the logits) and `loss` bound until the next forward returns
            logits = loss = None
            for _ in range(n):
                with autocast(device):
                    logits, loss = full(x, y)
                loss.backward()
                finish_step(model, opts)
            del logits, loss

        if cuda:
            torch.cuda.synchronize()
            res["rest_alloc"] = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(5):
                train_step(full, model, opts, x, y, device)
            torch.cuda.synchronize()
            res["step_peak_refs_dropped"] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            as_train_py()
            torch.cuda.synchronize()
            res["step_peak"] = max(torch.cuda.max_memory_allocated(), res["step_peak_refs_dropped"])
            res["step_peak_train_py_loop"] = torch.cuda.max_memory_allocated()
            res["step_peak_reserved"] = torch.cuda.max_memory_reserved()
        else:
            res["rest_alloc"] = res["weights"] + res["opt_state"]
            pk, _ = meter.stage(lambda: [train_step(full, model, opts, x, y, device) for _ in range(5)])
            res["step_peak_refs_dropped"] = res["weights"] + res["opt_state"] + pk
            pk2, _ = meter.stage(as_train_py)
            res["step_peak_train_py_loop"] = res["weights"] + res["opt_state"] + pk2
            res["step_peak"] = max(res["step_peak_refs_dropped"], res["step_peak_train_py_loop"])
        if a.compile:
            res["compile"] = compile_info()
        res["ok"] = True
    except torch.OutOfMemoryError as e:
        res.update(ok=False, oom=True, oom_stage=stage, error=str(e)[:300])
    return res


def split(res):
    """The terms of the step peak, in bytes."""
    f = res["full"]
    base = res["weights"] + res["opt_state"]
    out = {"weights": res["weights"], "opt_state": res["opt_state"], "gradients": f["grads"],
           "saved_total": f["saved"], "peak_stage": f["peak_stage"], "step_peak": res["step_peak"],
           "over_base": res["step_peak"] - base}
    if "body" in res:
        b = res["body"]
        out["saved_body"] = b["saved"]
        out["saved_head"] = f["saved"] - b["saved"]
        out["body_at_peak"] = b["step_peak_over_base"]
        out["head_at_peak"] = f["step_peak_over_base"] - b["step_peak_over_base"]
    return out


def show(res):
    g = lambda b: f"{b / GIB:7.3f} GiB"  # noqa: E731
    print(f"\n== {res['shape']} | {res['opt']} | batch {res['batch']} x seq {res['seq']} = {res['tokens']:,} tokens | "
          f"{'compiled' if res['compiled'] else 'eager'} | {res['device']}")
    if not res.get("ok"):
        print(f"   OUT OF MEMORY during {res.get('oom_stage')}: {res.get('error', '')[:160]}")
        return
    if res.get("path") == "real":
        f, tok = res["full"], res["tokens"]
        print(f"   real path, {res['passes']} backward pass(es), head chunk {res['chunk']}; parameters {res['params'] / 1e6:.1f}M "
              f"({res['ternary_params'] / 1e6:.1f}M ternary)")
        print(f"   stored between steps {g(res['weights'])} by tensor sizes; allocated at rest {g(res['rest_alloc'])}")
        if "lean_saved_bytes" in f:      # the rest is per model, not per token: the head's fp32 [vocab, d] embedding gradient
            act = f["lean_saved_bytes"]
            print(f"   kept after forward   {g(f['saved'])} (forward peak {g(f['fwd_peak'])}): activations {g(act)} = "
                  f"{act / tok:,.0f} bytes per token, the rest {g(f['saved'] - act)} does not grow with the batch "
                  f"(the head's fp32 embedding gradient, computed in forward)")
        else:
            print(f"   kept after forward   {g(f['saved'])}  (forward peak {g(f['fwd_peak'])}; includes the head's fp32 "
                  f"embedding gradient, which does not grow with the batch)")
        print(f"   STEP PEAK            {g(res['step_peak'])}  (5 steps) = {g(res['step_over_rest'])} over rest"
              + (f"; reserved {g(res['step_peak_reserved'])}" if "step_peak_reserved" in res else ""))
        return
    sp = split(res)
    tok = res["tokens"]
    print(f"   parameters {res['params'] / 1e6:.1f}M ({res['ternary_params'] / 1e6:.1f}M ternary)")
    print(f"   weights            {g(sp['weights'])}")
    print(f"   optimizer state    {g(sp['opt_state'])}")
    print(f"   gradients          {g(sp['gradients'])}")
    print(f"   saved for backward {g(sp['saved_total'])}  = {sp['saved_total'] / tok:,.0f} bytes per token")
    if "saved_body" in sp:
        print(f"     body             {g(sp['saved_body'])}  = {sp['saved_body'] / tok:,.0f} bytes per token")
        print(f"     head and loss    {g(sp['saved_head'])}  = {sp['saved_head'] / tok:,.0f} bytes per token")
    f = res["full"]
    print(f"   stage peaks over weights + state: forward without grad {g(f['fwd_nograd_peak'])}, forward {g(f['fwd_peak'])}, "
          f"backward {g(f['saved'] + f['bwd_peak'])}, optimizer {g(f['grads'] + f['opt_peak'])}")
    print(f"   STEP PEAK          {g(sp['step_peak'])}  (5 steps; highest in {sp['peak_stage']})"
          + (f"; reserved {g(res['step_peak_reserved'])}" if "step_peak_reserved" in res else "")
          + (f"; with references dropped {g(res['step_peak_refs_dropped'])}, as train.py's loop holds them "
             f"{g(res['step_peak_train_py_loop'])}" if "step_peak_train_py_loop" in res else ""))
    if "body_at_peak" in sp:
        print(f"     of which weights + state {g(sp['weights'] + sp['opt_state'])}, body {g(sp['body_at_peak'])}, "
              f"head and loss {g(sp['head_at_peak'])}")
    if "walk" in f:
        w = f["walk"]
        acts = {k: v for k, v in w["views"].items() if k != "weight_like"}
        tot = sum(acts.values())
        print(f"   graph walk: {w['nodes']} nodes, saved activations {tot / tok:,.0f} bytes per token by views "
              f"({sum(v for k, v in w['storage'].items() if k != 'weight_like') / tok:,.0f} by whole allocations)")
        for k, v in sorted(acts.items(), key=lambda kv: -kv[1]):
            print(f"     {k:<18}{v / tok:>10,.0f} bytes per token {100 * v / tot:5.1f}%")
        print(f"     weight-sized tensors saved as well (do not grow with the batch): {w['views'].get('weight_like', 0) / 2 ** 20:,.1f} MiB")
    if "compile" in res:
        print(f"   torch.compile: {res['compile']}")


# ------------------------------------------------------------------------------------------------
# sweep: the largest batch that fits
# ------------------------------------------------------------------------------------------------

def child(a, batch, extra=(), dims=None):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--shape", a.shape0, "--opt", a.opt, "--batch", str(batch),
           "--device", a.device, "--cap_gib", str(a.cap_gib), "--act_bits", str(a.act_bits), "--path", a.path,
           "--clip_passes", a.clip_passes, "--chunk", str(a.chunk), "--child", *extra]
    if dims or a.dims:
        cmd += ["--dims", dims or a.dims]
    if a.seq:
        cmd += ["--seq", str(a.seq)]
    if a.compile:
        cmd.append("--compile")
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, TBT_GPU_LOCK_HELD="1"))
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"ok": False, "batch": batch, "crash": True, "error": (p.stderr or p.stdout)[-400:]}


def sweep(a):
    """Peak memory is close to linear in the batch. Measure two batches, predict the largest that fits under
    the cap, then walk up or down from the prediction until the boundary is between two neighbours. The fit is
    to allocated peaks while the cap limits reserved memory, so the walk can run out of probes short of the
    boundary: then bisect between the largest batch that fits and the smallest larger one that does not (or
    gallop up), up to --max_probes more runs. "bracketed" says whether the two ended at most one step apart."""
    s = SHAPES[a.shape]
    seq = a.seq or s["seq"]
    pts = {}

    def get(b, extra=("--no_body",)):
        if b not in pts:
            pts[b] = child(a, b, extra)
            r = pts[b]
            print(f"   batch {b:5d} ({b * seq:>8,} tokens): "
                  + (f"peak {r['step_peak'] / GIB:.2f} GiB allocated, {r['step_peak_reserved'] / GIB:.2f} reserved"
                     if r.get("ok") and "step_peak_reserved" in r else
                     f"peak {r['step_peak'] / GIB:.2f} GiB" if r.get("ok") else
                     f"does not fit ({r.get('oom_stage') or r.get('error', '')[:120]})"), flush=True)
        return pts[b]

    b0 = a.batch or s["batch"]
    while b0 > 1 and not get(b0).get("ok"):
        b0 //= 2
    if not get(b0).get("ok"):
        return {"shape": a.shape, "opt": a.opt, "compiled": bool(a.compile), "seq": seq, "max_batch": 0, "points": pts}
    b1 = max(1, b0 // 2) if b0 > 1 else 2
    lo = b0
    if get(b1).get("ok") and b1 != b0:
        k = (pts[b0]["step_peak"] - pts[b1]["step_peak"]) / (b0 - b1)
        c = pts[b0]["step_peak"] - k * b0
        cap = pts[b0].get("cap_gib", a.cap_gib) * GIB
        pred = max(1, int((cap - c) / k)) if k > 0 else b0
        step = max(1, round(pred * 0.03))
        b = pred
        for _ in range(a.max_probes):
            if get(b).get("ok"):
                lo = max(lo, b)
                if (b + step) in pts and not pts[b + step].get("ok"):
                    break
                b += step
            else:
                if (b - step) in pts and pts[b - step].get("ok"):
                    break
                b = max(1, b - step)
        fit = {"bytes_per_seq": k, "bytes_per_token": k / seq, "fixed": c, "step": step, "predicted": pred}
    else:
        fit = {}
        step = max(1, round(b0 * 0.03))
    up = step
    for _ in range(a.max_probes):
        best = max(b for b, r in pts.items() if r.get("ok"))
        above = [b for b, r in pts.items() if not r.get("ok") and b > best]
        if above and min(above) - best <= step:
            break
        if above:
            get((best + min(above)) // 2)
        else:
            up *= 2
            get(best + up)
    ok = [b for b, r in pts.items() if r.get("ok")]
    bad = [b for b, r in pts.items() if not r.get("ok")]
    best = max(ok)
    above = [b for b in bad if b > best]
    bracketed = bool(above) and min(above) - best <= step
    final = child(a, best)          # the split at the largest batch that fits, with the body-only pass
    if not final.get("ok"):
        final = pts[best]
    return {"shape": a.shape, "path": a.path, "opt": a.opt, "compiled": bool(a.compile), "seq": seq,
            "cap_gib": pts[best].get("cap_gib"), "max_batch": best, "max_tokens": best * seq,
            "smallest_failing_batch": min(above) if above else None, "bracketed": bracketed, "step": step, "fit": fit, "at_max": final,
            "points": {str(b): ({"ok": True, "step_peak": r["step_peak"], "reserved": r.get("step_peak_reserved")}
                                if r.get("ok") else {"ok": False, "stage": r.get("oom_stage"), "error": r.get("error", "")[:200]})
                       for b, r in sorted(pts.items())}}


def ladder(a):
    """The largest model of the family d_model = 64 k, k layers, k heads, FFN = 3 d_model (GPT-2 vocabulary)
    that runs five steps under the cap at --batch x --seq tokens. k is searched by bisection over --ladder."""
    ks = sorted(int(k) for k in a.ladder.split(","))
    batch, seq = a.batch or 8, a.seq or 512
    pts = {}

    def get(k):
        if k not in pts:
            t0 = time.time()
            r = child(a, batch, ("--no_body",), dims=f"{64 * k},{k},{k},{192 * k}")
            pts[k] = r
            print(f"   k {k:3d}: d_model {64 * k}, {k} layers, {r.get('params', 0) / 1e6:,.0f}M parameters: "
                  + (f"peak {r['step_peak'] / GIB:.2f} GiB allocated, {r.get('step_peak_reserved', 0) / GIB:.2f} reserved"
                     if r.get("ok") else f"does not fit ({r.get('oom_stage') or r.get('error', '')[:200]})")
                  + f"  [{time.time() - t0:.0f} s]", flush=True)
        return pts[k].get("ok", False)

    lo, hi = -1, len(ks)                      # ks[lo] fits, ks[hi] does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if get(ks[mid]):
            lo = mid
        else:
            hi = mid
    keep = ("ok", "params", "ternary_params", "step_peak", "step_peak_reserved", "rest_alloc", "cap_gib", "oom_stage",
            "error", "weights", "opt_state", "warmup_s")
    return {"path": a.path, "opt": a.opt, "compiled": bool(a.compile), "batch": batch, "seq": seq, "tokens": batch * seq,
            "largest_k": ks[lo] if lo >= 0 else None, "smallest_failing_k": ks[hi] if hi < len(ks) else None,
            "points": {str(k): {kk: r[kk] for kk in keep if kk in r} for k, r in sorted(pts.items())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="full", choices=sorted(SHAPES))
    ap.add_argument("--opt", default="fp32", choices=["fp32", "lowbit"])
    ap.add_argument("--path", default="train", choices=["train", "real"])
    ap.add_argument("--clip_passes", default="two", choices=["two", "one"], help="real path: backward passes per step")
    ap.add_argument("--chunk", type=int, default=1024, help="real path: tokens per chunk of the output head")
    ap.add_argument("--dims", default="", help="d_model,n_layers,n_heads,ffn_dim[,vocab]: a shape outside the table "
                                               "(seq 512, batch 4 unless --batch and --seq)")
    ap.add_argument("--ladder", default="", help="comma list of k: find the largest d_model = 64 k, k layers that fits")
    ap.add_argument("--batch", type=int, default=0, help="default: the shape's recipe batch")
    ap.add_argument("--seq", type=int, default=0)
    ap.add_argument("--act_bits", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no_body", action="store_true", help="skip the body-only pass (no body / head split)")
    ap.add_argument("--cap_gib", type=float, default=15.0,
                    help="GPU: allocator limit for this process, so that a batch that does not fit fails instead of "
                         "spilling into Windows shared memory. Lowered to what is free. 0 = no limit")
    ap.add_argument("--sweep", action="store_true", help="find the largest batch that fits under the cap")
    ap.add_argument("--max_probes", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="run although nvidia-smi shows the GPU in use")
    ap.add_argument("--tag", default="")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.shape0 = a.shape
    if a.dims:
        v = [int(t) for t in a.dims.split(",")]
        a.shape = f"d{v[0]}x{v[1]}"
        SHAPES[a.shape] = dict(vocab=v[4] if len(v) > 4 else 50304, d_model=v[0], n_layers=v[1], n_heads=v[2],
                               ffn_dim=v[3], seq=512, batch=4, data="data_ts")

    if a.child:
        print("RESULT " + json.dumps(run_point(a)))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    state = gpu_state() if a.device == "cuda" else {}
    if a.device == "cuda" and not a.force and not (state.get("read") and state["util_pct"] < 10):
        busy_exit(f"GPU is in use ({state}); not running. --force overrides.")
    with gpu_lock("P1 memprof", a.device):
        kind = (f"{a.opt}_{'compiled' if a.compile else 'eager'}" if a.path == "train" else
                f"real{2 if a.clip_passes == 'two' else 1}" + (f"_chunk{a.chunk}" if a.chunk != 1024 else ""))
        name = f"mem_{a.shape}_{kind}_{a.device}{a.tag}"
        if a.ladder:
            b_, s_ = a.batch or 8, a.seq or 512
            print(f"ladder {kind} | {b_} x {s_} = {b_ * s_:,} tokens | cap {a.cap_gib} GiB")
            res = ladder(a)
            res["gpu_before"] = state
            print(f"   LARGEST THAT FITS: k = {res['largest_k']}; smallest that does not: k = {res['smallest_failing_k']}")
            name = f"ladder_{kind}_{b_ * s_}tok_{a.device}{a.tag}"
            (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
            print(f"   -> {OUT / (name + '.json')}")
            return
        if a.sweep:
            print(f"sweep {a.shape} | {kind} | cap {a.cap_gib} GiB")
            res = sweep(a)
            res["gpu_before"] = state
            if res.get("max_batch"):
                print(f"   LARGEST THAT FITS: batch {res['max_batch']} = {res['max_tokens']:,} tokens per step "
                      f"under {res['cap_gib']:.2f} GiB")
                if not res.get("bracketed"):
                    print(f"   WARNING: not bracketed: no failing batch within {res.get('step')} above it "
                          f"(smallest failing above: {res.get('smallest_failing_batch')}); the limit may be higher. "
                          f"Raise --max_probes.")
                show(res["at_max"])
            name = "sweep_" + name
        else:
            res = child(a, a.batch or SHAPES[a.shape]["batch"], ("--no_body",) if a.no_body else ())
            res["gpu_before"] = state
            if res.get("crash"):
                print(res["error"])
            else:
                show(res)
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(f"   -> {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
