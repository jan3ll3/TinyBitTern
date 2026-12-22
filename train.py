"""Train a ternary-weight (W1.58) LM with 8- or 4-bit activations.

Examples
  # ternary weights, 8-bit activations (BitNet b1.58 recipe)
  python train.py --run w158a8 --act_bits 8

  # ternary weights, 4-bit activations, Hadamard rotation; first 30% of steps at A8
  python train.py --run w158a4 --act_bits 4 --hadamard --a8_frac 0.3

  # full-precision baseline with the same architecture, for comparison
  python train.py --run fp16 --quant none --act_bits 16 --lr 6e-4
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch

from tbt import BitLinear, Config, TernaryLM
from tbt.lowbit_opt import LowBitAdamW


DEVICE_TYPE = "cuda"  # autocast device; set from --device in main()


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="w158a8")
    ap.add_argument("--out_dir", default="runs")
    # model
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--ffn_dim", type=int, default=1536)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--quant", default="ternary", choices=["ternary", "none"])
    ap.add_argument("--act_bits", type=int, default=8, choices=[4, 8, 16])
    ap.add_argument("--a8_frac", type=float, default=0.0,
                    help="fraction of steps at 8-bit activations before switching to --act_bits. "
                         "BitNet v2 uses 0.95, but on short runs (round 1) A4 from step 0 was better")
    ap.add_argument("--hadamard", action="store_true")
    ap.add_argument("--hadamard_layers", default="od", choices=["od", "d", "all"],
                    help="od: o_proj+down_proj inputs (BitNet v2); d: down_proj only; all: every BitLinear")
    ap.add_argument("--bias", action="store_true", help="full-precision output bias on every BitLinear")
    ap.add_argument("--no_tie", action="store_true")
    ap.add_argument("--ffn_act", default="relu2", choices=["relu2", "silu"])
    # optimization
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=0, help="first block of the looped core")
    ap.add_argument("--loop_end", type=int, default=0, help="one past the last block of the looped core")
    ap.add_argument("--loop_iters", type=int, default=1, help="times the core runs per forward pass (1: no loop)")
    ap.add_argument("--lr", type=float, default=None, help="default: 2e-3 ternary, 6e-4 fp")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--schedule", default="two_stage", choices=["two_stage", "cosine"])
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--clip_mode", default="global", choices=["global", "none", "lag"],
                    help="global: clip by this step's total norm; none: no clipping (norm still logged); "
                         "lag: clip by the previous step's total norm, plus a per-tensor cap at "
                         "--clip_cap x that tensor's running-average norm (works with a fused update)")
    ap.add_argument("--clip_cap", type=float, default=3.0)
    ap.add_argument("--min_lr_frac", type=float, default=0.1, help="cosine schedule floor, as a fraction of peak")
    ap.add_argument("--emb_state_bits", type=int, default=32, choices=[32, 4],
                    help="4: 4-bit m and v (paired, RTN) for the embedding/head; its weights stay fp32")
    ap.add_argument("--gate_lr_mult", type=float, default=1.0,
                    help="LR multiplier for ffn.gate_up weights in --gate_layers (early-layer unit death)")
    ap.add_argument("--gate_layers", default="1,2,3")
    # simulated S4 (tbt/lowbit_opt.py): low-bit latent weights and optimizer states for ternary weights
    ap.add_argument("--lat_bits", type=int, default=32, choices=[32, 8, 6, 5, 4])
    ap.add_argument("--lat_round", default="sr", choices=["sr", "eco_sr", "eco"],
                    help="sr: stochastic rounding; eco_sr: SR + rounding error fed into m; eco: RTN + feedback (stalls)")
    ap.add_argument("--grid", default="midrise", choices=["midrise", "midtread"],
                    help="midrise: threshold between levels, drift-triggered rebuild; midtread: S4 round 1 grid")
    ap.add_argument("--regrid_tol", type=float, default=0.05, help="midrise: rebuild when absmean drifts this much")
    ap.add_argument("--lat_range", type=float, default=1.75, help="midtread only: grid spans +- this many absmean")
    ap.add_argument("--state_bits", type=int, default=32, choices=[32, 8, 4])
    ap.add_argument("--state_round", default="rtn", choices=["rtn", "sr"], help="default for --m_round/--v_round")
    ap.add_argument("--m_bits", type=int, default=None, choices=[32, 8, 4], help="default: --state_bits")
    ap.add_argument("--v_bits", type=int, default=None, choices=[32, 8, 4], help="default: --state_bits")
    ap.add_argument("--m_round", default=None, choices=["rtn", "sr"])
    ap.add_argument("--v_round", default=None, choices=["rtn", "sr"])
    ap.add_argument("--v_row", action="store_true", help="one fp32 second moment per output row (ternary weights)")
    ap.add_argument("--lat_beta1", type=float, default=0.9, help="beta1 for the ternary weights; 0 stores no m")
    # bookkeeping
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=40)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--no_compile", action="store_true", help="disable torch.compile (needs triton-windows)")
    ap.add_argument("--compile_mode", default=None, choices=[None, "reduce-overhead", "max-autotune-no-cudagraphs"],
                    help="torch.compile mode; reduce-overhead uses CUDA graphs (helps small models)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda", help="cpu works for tiny smoke runs (use --no_compile)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the run already in --out_dir/--run (its checkpoints and log are removed first)")
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------
# Files of a run (shared with train_real.py)
# ----------------------------------------------------------------------------------------------

RUN_FILES = ("last.pt", "best.pt", "packed.pt", "log.jsonl")


def _replace(tmp, path, tries=8):
    """os.replace, retried while another process holds `path` open. On Windows a reader (an export of best.pt, a
    copy, an antivirus scan of the new file) makes the replace fail with PermissionError until it lets go."""
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 * 2 ** i)                   # about 6 s in all


def _free_tmp(path):
    """A temporary name next to `path` that holds no file. A file left there by an earlier save (kept, or linked
    by best.pt) is removed, never written into; if it cannot be removed (it is open), another name is used."""
    for n in range(4):
        tmp = f"{path}.tmp" + (str(n) if n else "")
        try:
            os.remove(tmp)
        except FileNotFoundError:
            return tmp
        except PermissionError:
            continue
        return tmp
    raise PermissionError(f"no free temporary name next to {path}")


def save_atomic(write, path, keep=False):
    """Write a file through `write(tmp_path)` and move it over `path` only once it is complete, so an interrupted
    save (killed, out of memory, disk full) leaves the previous file whole. A checkpoint is the only resume point.

    Returns where the file now is. With `keep`, a finished file that cannot be moved over `path` (still held open
    by another process after the retries) is not an error: it stays under its temporary name (`path`.tmp), a warning
    says so, and that name is returned. A training run is not stopped by someone reading its checkpoint."""
    path = os.fspath(path)
    tmp = _free_tmp(path)
    try:
        write(tmp)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    try:
        _replace(tmp, path)
    except PermissionError:
        if not keep:
            os.remove(tmp)
            raise
        print(f"warning: {path} is held open by another process; this save is kept as {tmp} (the next one "
              f"tries again)", flush=True)
        return tmp
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def copy_atomic(src, dst, keep=False):
    """`dst` becomes a copy of the finished file `src`: a hard link where the file system allows one (no second
    write of a checkpoint; safe because every save here replaces its file instead of writing into it), else a copy.
    `keep` and the return value are save_atomic's."""
    def write(tmp):
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
    return save_atomic(write, dst, keep=keep)


def check_run_dir(run_dir, overwrite):
    """The files of an earlier run in `run_dir` (checkpoints, or a log with records), to be removed when the new
    run starts. Without `overwrite` such a directory is refused: two runs would otherwise mix in one log, and the
    new run's first evaluation would replace the earlier run's best.pt. Has no effect on the files."""
    old = [f for f in RUN_FILES if os.path.exists(os.path.join(run_dir, f))]
    if not any(f != "log.jsonl" or os.path.getsize(os.path.join(run_dir, f)) for f in old):
        return old                                      # nothing but an empty log (a run that never evaluated)
    if not overwrite:
        raise SystemExit(f"{run_dir} already holds a run ({', '.join(old)}): continue it with --resume (train_real.py), "
                         "replace it with --overwrite, or choose another --run")
    return old


def start_run_dir(run_dir, old, args):
    """Remove the earlier run's files found by check_run_dir, write args.json and open a new log."""
    os.makedirs(run_dir, exist_ok=True)
    for f in old:
        os.remove(os.path.join(run_dir, f))
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    return open(os.path.join(run_dir, "log.jsonl"), "w")


def lr_wd_at(step, args, peak):
    """two_stage (BitNet-style): high LR + weight decay for the first half, then a
    sharp LR drop and weight decay 0 for the cooldown. cosine: plain baseline."""
    if step < args.warmup:
        return peak * (step + 1) / args.warmup, args.wd
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    if args.schedule == "cosine":
        f = args.min_lr_frac
        return peak * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * p))), args.wd
    if p < 0.5:
        q = p / 0.5
        return peak * (0.4 + 0.6 * 0.5 * (1 + math.cos(math.pi * q))), args.wd
    q = (p - 0.5) / 0.5
    return peak * (0.15 * (1 - q) + 0.01 * q), 0.0


class Batches:
    def __init__(self, path, seq_len, batch, device):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len, self.batch, self.device = seq_len, batch, device
        assert len(self.data) > seq_len + 1, f"{path} has too few tokens"

    def get(self, rng):
        ix = rng.integers(0, len(self.data) - self.seq_len - 1, self.batch)
        x = np.stack([self.data[i: i + self.seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1: i + 1 + self.seq_len] for i in ix]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device == "cpu":
            return x, y
        return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)


@torch.no_grad()
def dead_units(model, val, iters=4, split=1):
    """Per-layer fraction of FFN units whose down_proj input is exactly 0 on every token of
    `iters` fixed val batches (each run in `split` equal parts, as evaluate)."""
    fired, hooks = [], []
    for blk in model.blocks:
        f = torch.zeros(blk.ffn.ffn_dim, dtype=torch.bool, device=model.embed.weight.device)
        fired.append(f)
        def hook(m, inp, f=f):
            f.logical_or_((inp[0] != 0).flatten(0, -2).any(0))  # returns None: input untouched
        hooks.append(blk.ffn.down.register_forward_pre_hook(hook))
    model.eval()
    rng = np.random.default_rng(1)
    try:
        for _ in range(iters):
            x, _ = val.get(rng)
            for xi in x.chunk(split):
                with torch.autocast(DEVICE_TYPE, dtype=torch.bfloat16):
                    model(xi)
    finally:
        for h in hooks:
            h.remove()
        model.train()
    return [round(1.0 - f.float().mean().item(), 4) for f in fired]


class Clipper:
    """Gradient clipping; returns the pre-clip global norm (a device tensor, no sync).

    global  clip_grad_norm_ on this step's total norm (the default, as in every earlier run).
    none    no clipping.
    lag     scale this step by clip / (previous step's total norm), which a fused update can compute as
            tensors stream past, plus a per-tensor guard: a tensor whose norm exceeds clip_cap x its
            running average (EMA 0.99, seeded with its first norm) is scaled down to that cap.
    """

    def __init__(self):
        self.prev, self.ema = None, None

    @torch.no_grad()
    def __call__(self, model, args):
        params = [p for p in model.parameters() if p.grad is not None]
        if args.clip_mode == "global":
            return torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        grads = [p.grad for p in params]
        norms = torch.stack(torch._foreach_norm(grads))
        total = norms.square().sum().sqrt()
        if args.clip_mode == "lag":
            scale = torch.ones_like(norms)
            if self.prev is not None:
                scale = scale * (args.grad_clip / (self.prev + 1e-6)).clamp(max=1.0)
            if self.ema is not None:
                scale = scale * (args.clip_cap * self.ema / (norms + 1e-12)).clamp(max=1.0)
            for g, s in zip(grads, scale.unbind()):
                g.mul_(s)
            self.ema = norms.clone() if self.ema is None else 0.99 * self.ema + 0.01 * norms
            self.prev = total
        return total


clipper = Clipper()

_WTYPES = {"qkv": "attn.qkv", "o": "attn.o", "gate_up": "ffn.gate_up", "down": "ffn.down"}


@torch.no_grad()
def weight_stats(model):
    """Per matrix type, averaged over layers: absmean, max/median of |w|, and the share of weights
    above 10x the median. A runaway tail (as with 4-bit m alone) shows up here long before the loss."""
    out = {}
    for short, suffix in _WTYPES.items():
        a, r, tail = [], [], []
        for name, mod in model.named_modules():
            if name.endswith(suffix) and isinstance(mod, BitLinear):
                w = mod.weight.detach().float().abs().flatten()
                med = w.median().clamp_min(1e-12)
                a.append(w.mean().item())
                r.append((w.max() / med).item())
                tail.append((w > 10 * med).float().mean().item())
        if a:
            out[short] = [round(float(np.mean(a)), 6), round(float(np.mean(r)), 2), round(float(np.mean(tail)), 5)]
    return out


@torch.no_grad()
def evaluate(model, val, iters, split=1):
    """Mean loss over `iters` fixed val batches, each run in `split` equal parts (with --accum: val.batch is
    --batch x --accum and split is --accum, so a run is scored on the sequences one batch of the update's size gives,
    --batch at a time; the mean over equal parts is the batch's mean)."""
    model.eval()
    rng = np.random.default_rng(0)  # same batches every eval and every run
    losses = []
    for _ in range(iters):
        x, y = val.get(rng)
        for xi, yi in zip(x.chunk(split), y.chunk(split)):
            with torch.autocast(DEVICE_TYPE, dtype=torch.bfloat16):
                _, loss = model(xi, yi)
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    args = parse()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = args.device
    global DEVICE_TYPE
    DEVICE_TYPE = device

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    vocab = int(math.ceil(meta["vocab_size"] / 64) * 64)
    final_bits = args.act_bits
    start_bits = 8 if (args.a8_frac > 0 and final_bits < 8) else final_bits
    cfg = Config(vocab_size=vocab, seq_len=args.seq_len, d_model=args.d_model, n_layers=args.n_layers,
                 n_heads=args.n_heads, ffn_dim=args.ffn_dim, quant=args.quant, act_bits=start_bits,
                 hadamard=args.hadamard, hadamard_layers=args.hadamard_layers, bias=args.bias,
                 ffn_act=args.ffn_act,
                 tie_embeddings=not args.no_tie, loop_start=args.loop_start, loop_end=args.loop_end,
                 loop_iters=args.loop_iters)
    cfg.block_order()                                     # checks the loop range
    run_dir = os.path.join(args.out_dir, args.run)
    old_run = check_run_dir(run_dir, args.overwrite)      # before anything is built: refuse early
    model = TernaryLM(cfg).to(device)
    peak = args.lr or (2e-3 if args.quant == "ternary" else 6e-4)

    rep = model.param_report()
    print(f"params: ternary={rep['ternary'] / 1e6:.2f}M  embed/head={rep['embed_head'] / 1e6:.2f}M  "
          f"other_fp={rep['other_fp'] / 1e3:.1f}K  | peak lr {peak}")

    gate_names = {f"blocks.{int(i)}.ffn.gate_up.weight" for i in args.gate_layers.split(",") if i.strip()}
    gate_names = gate_names if args.gate_lr_mult != 1.0 else set()
    is_decay = lambda n, p: p.dim() >= 2 and "embed" not in n  # noqa: E731
    decay = [p for n, p in model.named_parameters() if is_decay(n, p) and n not in gate_names]
    gate = [p for n, p in model.named_parameters() if n in gate_names]
    no_decay = [p for n, p in model.named_parameters() if not is_decay(n, p)]
    groups = [{"params": decay, "weight_decay": args.wd, "lr_mult": 1.0, "decays": True},
              {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0, "decays": False}]
    if gate:
        groups.append({"params": gate, "weight_decay": args.wd, "lr_mult": args.gate_lr_mult, "decays": True})
        print(f"gate_up LR x{args.gate_lr_mult} on {sorted(gate_names)}")
    m_bits = args.state_bits if args.m_bits is None else args.m_bits
    v_bits = args.state_bits if args.v_bits is None else args.v_bits
    lowbit = args.quant == "ternary" and (min(args.lat_bits, m_bits, v_bits) < 32 or args.v_row
                                          or args.lat_beta1 != 0.9)
    # Ternary latent weights can move to the simulated low-bit optimizer, and the embedding/head to a
    # second one with low-bit states (its weights stay fp32). Everything else (norms, biases) stays on
    # fp32 AdamW. Same groups, same LR multipliers and schedule everywhere.
    tern = {id(m.weight) for m in model.modules() if isinstance(m, BitLinear)} if lowbit else set()
    emb_lowbit = args.emb_state_bits < 32
    emb = ({id(model.embed.weight)} | ({id(model.lm_head.weight)} if model.lm_head is not None else set())
           if emb_lowbit else set())
    pick = lambda keep: [dict(g, params=[p for p in g["params"] if keep(id(p))]) for g in groups]  # noqa: E731
    nonempty = lambda gs: [g for g in gs if g["params"]]  # noqa: E731
    opts = [torch.optim.AdamW(nonempty(pick(lambda i: i not in tern and i not in emb)), lr=peak,
                              betas=(0.9, 0.95), eps=1e-8, fused=True)]
    lb_opt = emb_opt = None
    state_bits_total = 96.0 * sum(p.numel() for p in model.parameters())  # fp32 AdamW: weight + m + v
    if lowbit:
        lb_opt = LowBitAdamW(nonempty(pick(lambda i: i in tern)), lr=peak, betas=(args.lat_beta1, 0.95),
                             eps=1e-8, lat_bits=args.lat_bits, lat_round=args.lat_round, grid=args.grid,
                             regrid_tol=args.regrid_tol, lat_range=args.lat_range,
                             state_bits=args.state_bits, state_round=args.state_round,
                             m_bits=m_bits, v_bits=v_bits, m_round=args.m_round, v_round=args.v_round,
                             v_row=args.v_row)
        opts.append(lb_opt)
        n_tern = sum(p.numel() for g in lb_opt.param_groups for p in g["params"])
        state_bits_total -= (96 - lb_opt.bits_per_weight()) * n_tern
        v_desc = "fp32 per row" if args.v_row else f"{v_bits}-bit"
        m_desc = "none (beta1 0)" if args.lat_beta1 == 0 else f"{m_bits}-bit, beta1 {args.lat_beta1}"
        lat_desc = f"{args.lat_bits}-bit {args.grid} ({args.lat_round})" if args.lat_bits < 32 else "fp32"
        print(f"S4 sim: latent {lat_desc}, m {m_desc}, v {v_desc} "
              f"-> {lb_opt.bits_per_weight():.1f} bits/weight of training state (fp32 AdamW: 96)")
    if emb_lowbit:
        emb_opt = LowBitAdamW(nonempty(pick(lambda i: i in emb)), lr=peak, betas=(0.9, 0.95), eps=1e-8,
                              state_bits=args.emb_state_bits)
        opts.append(emb_opt)
        n_emb = sum(p.numel() for g in emb_opt.param_groups for p in g["params"])
        state_bits_total -= (96 - emb_opt.bits_per_weight()) * n_emb
        print(f"embedding: fp32 weights, {args.emb_state_bits}-bit m and v "
              f"-> {emb_opt.bits_per_weight():.1f} bits/weight")
    n_all = sum(p.numel() for p in model.parameters())
    print(f"training state, whole model (gradient excluded): {state_bits_total / 8 / 2 ** 20:.1f} MB "
          f"vs {96 * n_all / 8 / 2 ** 20:.1f} MB for fp32 AdamW ({96 * n_all / state_bits_total:.2f}x)")
    fwd = model if args.no_compile else torch.compile(model, mode=args.compile_mode)

    train = Batches(os.path.join(args.data, "train.bin"), args.seq_len, args.batch, device)
    # validation batches of the update's size, evaluated --batch at a time (see evaluate): with --accum a run is scored
    # on the same sequences as one batch of that size (0.1.1 drew --batch, a different and smaller set)
    val = Batches(os.path.join(args.data, "val.bin"), args.seq_len, args.batch * args.accum, device)
    rng = np.random.default_rng(args.seed)

    log = start_run_dir(run_dir, old_run, args)
    switch_step = int(args.steps * args.a8_frac) if start_bits != final_bits else -1
    tok_per_step = args.batch * args.accum * args.seq_len
    best = float("inf")
    t0 = time.time()
    t_skip = 0.0                                          # seconds in eval and checkpoints since the last log line
    clip_hits = torch.zeros((), device=device)

    for step in range(args.steps + 1):
        if step == switch_step:
            model.set_act_bits(final_bits)
            print(f"step {step}: switching activations A{start_bits} -> A{final_bits}")

        if step % args.eval_every == 0 or step == args.steps:
            if device == "cuda":
                torch.cuda.synchronize()                  # queued training work is timed as training
            t_eval = time.time()
            vl = evaluate(fwd, val, args.eval_iters, split=args.accum)
            zero = None
            if args.quant == "ternary":
                zero = float(np.mean([m.ternary_stats()["zero"] for m in model.bitlinears()]))
            dead = dead_units(model, val, split=args.accum)
            rec = {"step": step, "val_loss": vl, "val_ppl": math.exp(vl), "act_bits": model.cfg.act_bits,
                   "tokens": step * tok_per_step, "zero_frac": zero, "dead": dead}
            if lowbit and args.lat_bits < 32 and step:
                ls = lb_opt.latent_stats()
                rec["lat_edge"], rec["regrids"] = ls["edge"], ls["regrids"]
            rec["wstats"] = weight_stats(model)
            print(f"[eval] step {step:5d}  val {vl:.4f}  ppl {math.exp(vl):8.2f}  A{model.cfg.act_bits}"
                  + (f"  zeros {zero:.3f}" if zero is not None else "")
                  + f"  dead {np.mean(dead):.3f} (L1 {dead[1] if len(dead) > 1 else 0:.2f})")
            log.write(json.dumps(rec) + "\n"); log.flush()
            ckpt = {"cfg": model.cfg.to_dict(), "model": model.state_dict(), "step": step, "val_loss": vl,
                    "meta": meta}
            last = os.path.join(run_dir, "last.pt")
            saved = save_atomic(lambda p: torch.save(ckpt, p), last, keep=True)   # a reader of last.pt: kept aside
            # only compare like with like: "best" is tracked in the final activation precision
            if vl < best and model.cfg.act_bits == final_bits:
                best = vl
                copy_atomic(saved, os.path.join(run_dir, "best.pt"), keep=True)
            del ckpt
            t_skip += time.time() - t_eval                # tok/s counts training steps only, as train_real.py's
        if step == args.steps:
            break

        lr, wd = lr_wd_at(step, args, peak)
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
                if g["decays"]:
                    g["weight_decay"] = wd

        loss_sum = None                                   # the update's mean loss, as train_real.py logs it
        for _ in range(args.accum):
            x, y = train.get(rng)
            with torch.autocast(DEVICE_TYPE, dtype=torch.bfloat16):
                _, loss = fwd(x, y)
            (loss / args.accum).backward()
            # a scalar on the device, no sync; a copy before the next micro-batch, whose forward may reuse the
            # output's memory (CUDA graphs under --compile_mode reduce-overhead)
            if loss_sum is None:
                loss_sum = loss.detach() if args.accum == 1 else loss.detach().clone()
            else:
                loss_sum = loss_sum + loss.detach()
        gn = clipper(model, args)
        clip_hits += gn > args.grad_clip  # stays on the device; read at the next log step
        tracking = lb_opt is not None and step % args.log_every == 0
        if lb_opt is not None:
            lb_opt.track = tracking
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % args.log_every == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0 - t_skip                # training steps only: eval and checkpoints excluded
            t0, t_skip = time.time(), 0.0
            tps = tok_per_step * (args.log_every if step else 1) / dt
            lv = loss_sum.item() / args.accum
            print(f"step {step:5d}  loss {lv:.4f}  lr {lr:.2e}  wd {wd:.2f}  gnorm {gn.item():.2f}  "
                  f"{tps / 1e3:.1f}k tok/s")
            n_since = args.log_every if step else 1
            rec = {"step": step, "loss": lv, "lr": lr, "gnorm": gn.item(),
                   "clip_frac": clip_hits.item() / n_since}
            clip_hits.zero_()
            if tracking and lb_opt.last_track:
                rec.update(lb_opt.last_track)   # rho = grid step / mean update; code_change = share moved
            log.write(json.dumps(rec) + "\n")
            log.flush()  # sweep.py reads this file for live progress
            # stop a run that has blown up (worse than a uniform guess) instead of finishing it
            if not math.isfinite(lv) or (step > args.warmup and lv > math.log(vocab) + 1):
                log.write(json.dumps({"step": step, "diverged": True, "loss": lv}) + "\n")
                log.flush()
                print(f"DIVERGED at step {step}: loss {lv}")
                raise SystemExit(3)

    print(f"done. best val loss (A{final_bits}) {best:.4f}  -> {run_dir}")
    log.close()


if __name__ == "__main__":
    main()
