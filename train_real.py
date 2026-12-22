"""Train a ternary-weight LM on the real low-bit path: packed optimizer state, lean backward, fused update.

Same recipe and schedule as train.py with the candidate layout (8-bit midrise latent, stochastic 4-bit m,
4-bit v for the ternary weights), but nothing is simulated: no float copy of a ternary matrix exists between
steps, the embedding is fp16 with 4-bit moments, and each weight gradient is consumed inside its own layer's
backward. See tbt/real.py and docs/training.md.

Examples
  # the candidate at full scale (GPU; run only when the GPU is free)
  python train_real.py --run real_a4 --data data_ts --act_bits 4

  # tiny end-to-end run on CPU
  python train_real.py --device cpu --data data_ts --run real_tiny --d_model 64 --n_layers 2 --n_heads 4 \
      --ffn_dim 192 --seq_len 64 --batch 16 --steps 60 --warmup 10 --eval_every 20 --eval_iters 4 --act_bits 4

  # continue an interrupted run from its last checkpoint (same arguments plus --resume). The recipe comes from the
  # checkpoint; a recipe flag given here replaces it, with a note (the layout flags --lat_bits, --scale_dtype and
  # --lat_beta1 cannot change). The log keeps the records up to the checkpoint and continues from there.
  python train_real.py ... --resume runs/real_tiny/last.pt

  # write the packed inference file from a checkpoint and verify it
  python train_real.py --export runs/real_tiny/best.pt

  # the fastest configuration (the published speed rows): compiled layers, fused optimizer kernel, lagged clip
  python train_real.py --run real_a4 --data data_ts --act_bits 4 --fast --clip_passes lagged

  # gradient accumulation (0.1.2): 8 micro-batches of 16 sequences per update, sums held in 8 bits
  python train_real.py ... --batch 16 --accum 8 --accum_bits 8

  # a looped core (0.1.2): blocks 2..5 run 3 times per forward pass with shared weights
  python train_real.py ... --n_layers 8 --loop_start 2 --loop_end 6 --loop_iters 3

Flags shared with train.py keep its names and meanings. Not offered here: --quant none, --no_tie,
train.py's --clip_mode lag (a different, per-tensor lagged clip; this script's lagged clip is --clip_passes
lagged), the simulated-layout switches (--lat_round, --grid, --state_bits, --m_bits, --v_bits,
--v_row, --emb_state_bits) and whole-model torch.compile (the lean layers are compiled with --fast). The report
lists every difference.
"""
import argparse
import inspect
import json
import math
import os
import time

import numpy as np
import torch

from tbt import Config, TernaryLM
from tbt import lean
from tbt.accum import GradAccumulator, workspace_bytes
from tbt.real import LaggedClipTrainer, RealTrainer, process_memory
from train import Batches, check_run_dir, copy_atomic, lr_wd_at, save_atomic, start_run_dir

# command-line flag -> RealTrainer recipe argument (the stored `hyper`); --no_* flags store the negation
RECIPE_FLAGS = dict(lat_bits="lat_bits", lat_beta1="lat_beta1", regrid_tol="regrid_tol", m_round="m_round",
                    emb_m_round="emb_m_round", scale_dtype="scale_dtype", grad_clip="grad_clip", clip_mode="clip_mode",
                    clip_passes="clip_passes", clip_patience="clip_patience", clip_margin="clip_margin",
                    gate_lr_mult="gate_lr_mult", gate_layers="gate_layers", chunk="chunk", no_pack="pack",
                    no_fuse="fuse", no_autocast="amp", accum="accum", accum_bits="accum_bits",
                    two_pass_clip="one_pass_clip")
# flags whose value is the negation of the trainer setting they name
INVERTED = ("no_pack", "no_fuse", "no_autocast", "two_pass_clip")
# set the stored state's layout or meaning: a resumed run cannot change them
LAYOUT_KEYS = ("lat_bits", "scale_dtype", "lat_beta1")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="real_w158a4")
    ap.add_argument("--out_dir", default="runs")
    # model (as train.py)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--ffn_dim", type=int, default=1536)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--act_bits", type=int, default=8, choices=[4, 8, 16])
    ap.add_argument("--a8_frac", type=float, default=0.0)
    ap.add_argument("--hadamard", action="store_true")
    ap.add_argument("--hadamard_layers", default="od", choices=["od", "d", "all"])
    ap.add_argument("--bias", action="store_true")
    ap.add_argument("--ffn_act", default="relu2", choices=["relu2", "silu"])
    # optimization (as train.py)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=None,
                    help="micro-batches of --batch sequences per update (default 1; on --resume: the checkpoint's); "
                         "their gradients are summed in --accum_bits and "
                         "every state steps once, clipped exactly by the sum's norm (one backward pass per micro-batch)")
    ap.add_argument("--accum_bits", type=int, default=None, choices=[32, 16, 8, 4],
                    help="(default 32; on --resume: the checkpoint's) "
                         "precision of the gradient sums held during a step (accumulation and looped layers): 32 exact, "
                         "16 bf16, 8 or 4 bits with a bf16 scale per 128 weights; all with stochastic rounding below 32. "
                         "Bytes per summed weight: 4, 2, 1.02, 0.52. 4 is experimental: its sums are far noisier (see CHANGELOG)")
    ap.add_argument("--two_pass_clip", action=argparse.BooleanOptionalAction, default=False,
                    help="run the exact clip's steps as two backward passes, as before 0.1.2 (default: one pass that "
                         "holds each layer's bf16 weight gradient until the norm is known; the same update, 2 bytes per "
                         "weight held during the step). On --resume: the checkpoint's, unless --two_pass_clip or "
                         "--no-two_pass_clip is given")
    ap.add_argument("--loop_start", type=int, default=0, help="first block of the looped core")
    ap.add_argument("--loop_end", type=int, default=0, help="one past the last block of the looped core")
    ap.add_argument("--loop_iters", type=int, default=1,
                    help="times the core runs per forward pass, with shared weights (1: no loop)")
    ap.add_argument("--n_kv_heads", type=int, default=0,
                    help="key/value heads for grouped-query attention (0: = n_heads, multi-head attention)")
    ap.add_argument("--window", type=int, default=0,
                    help="causal sliding window in positions for blocks not in --global_blocks (0: all global)")
    ap.add_argument("--global_blocks", default="",
                    help="blocks with full causal attention when --window is set, e.g. 0,6,12-13")
    ap.add_argument("--rope_theta", type=float, default=10000.0, help="RoPE base")
    ap.add_argument("--rope_scale", type=float, default=1.0, help="RoPE position interpolation factor")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--schedule", default="two_stage", choices=["two_stage", "cosine"])
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--clip_mode", default="global", choices=["global", "none"],
                    help="global: exact clip by this step's total norm (two backward passes while it can bind)")
    ap.add_argument("--min_lr_frac", type=float, default=0.1)
    ap.add_argument("--gate_lr_mult", type=float, default=1.0)
    ap.add_argument("--gate_layers", default="1,2,3")
    ap.add_argument("--lat_bits", type=int, default=8, help="2 to 16; above 8 the codes are int16 (3.03 bytes per weight)")
    ap.add_argument("--regrid_tol", type=float, default=0.05)
    ap.add_argument("--m_round", default="sr", choices=["rtn", "sr"])
    ap.add_argument("--lat_beta1", type=float, default=0.9)
    # the real path's own switches
    ap.add_argument("--clip_passes", default="auto", choices=["auto", "two", "one", "lagged"],
                    help="auto: two backward passes until the norm has stayed under --clip_margin x --grad_clip for "
                         "--clip_patience steps, then one; back to two if a one-pass step exceeds the threshold. "
                         "lagged: exact two-pass clip for the first --clip_exact_steps steps, then one pass on every "
                         "step, scaled by the largest norm of the previous --clip_lag steps (tbt.real.LaggedClipTrainer; "
                         "its effect on quality over a full run is not measured)")
    ap.add_argument("--clip_patience", type=int, default=100)
    ap.add_argument("--clip_margin", type=float, default=0.8)
    ap.add_argument("--clip_lag", type=int, default=3, help="--clip_passes lagged: steps whose largest norm sets the factor")
    ap.add_argument("--clip_exact_steps", type=int, default=20, help="--clip_passes lagged: exact two-pass steps at the start")
    ap.add_argument("--fast", action="store_true",
                    help="compiled lean layers (as TBT_LEAN_FAST=1) and the fused optimizer kernel (one Triton launch per "
                         "tensor per step; needs CUDA, Triton and bf16 or fp32 block scales; elsewhere the step stays plain PyTorch in its deferred "
                         "form: same rules, but not bit-equal to a run without --fast). The kernel draws its own random "
                         "numbers, so a --fast run is to a plain run what another seed is. The status line at the start "
                         "says whether the kernel is actually in use")
    ap.add_argument("--recompute", action="store_true",
                    help="block recomputation (as TBT_LEAN_RECOMPUTE=1): each block keeps only its input between forward "
                         "and backward and is run a second time in backward. Much less activation memory, about 20%% "
                         "slower; same arithmetic, so a --recompute run follows a plain run up to GPU nondeterminism")
    ap.add_argument("--emb_m_round", default="sr", choices=["rtn", "sr"], help="rounding of the embedding's 4-bit m")
    ap.add_argument("--scale_dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="block scales of m and v")
    ap.add_argument("--chunk", type=int, default=1024, help="tokens per chunk of the output head")
    ap.add_argument("--no_pack", action="store_true", help="keep activation codes as int8 instead of two per byte")
    ap.add_argument("--no_fuse", action="store_true", help="do not recompute the two fused layer inputs in backward")
    ap.add_argument("--no_autocast", action="store_true", help="fp32 forward instead of bf16 autocast")
    ap.add_argument("--resume", default=None,
                    help="a last.pt written by this script; continue that run. Its recipe is the checkpoint's: a recipe "
                         "flag given here replaces it (with a note), except --lat_bits, --scale_dtype and --lat_beta1")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the run already in --out_dir/--run (its checkpoints and log are removed first)")
    ap.add_argument("--stop_after", type=int, default=None,
                    help="write a checkpoint at this step and stop there (for tests)")
    ap.add_argument("--export", default=None, metavar="CKPT",
                    help="no training: write the packed inference file for this checkpoint and verify it")
    ap.add_argument("--export_out", default=None)
    # bookkeeping (as train.py)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=40)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--no_compile", action="store_true", help="accepted for compatibility with train.py and ignored (the compiled layers are controlled by --fast)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda", help="cpu works for tiny runs")
    ap.add_argument("--int_mm", choices=["on", "off"], default=None,
                    help="the forward matmul on integer codes (CUDA; default on, as TBT_LEAN_INT_MM)")
    ap.add_argument("--rebuild", default=None,
                    help="which activations are rebuilt from codes in backward instead of kept (with the integer "
                         "forward): full (default, as TBT_LEAN_REBUILD), none, or sites joined by commas from "
                         "attention, resid, ffn; on / off mean full / none")
    ap.add_argument("--rebuild_blocks", default=None,
                    help="the blocks the rebuild policy applies to, e.g. 0-9 (default all; others keep everything)")
    ap.add_argument("--grad_mm", choices=["bf16", "int8_dx", "int8_dw", "int8"], default=None,
                    help="EXPERIMENTAL, changes the arithmetic: the backward's matmuls on block-scaled int8 gradient "
                         "codes (dX, dW or both); default bf16 (as TBT_LEAN_GRAD_MM)")
    ap.add_argument("--profile", default=None,
                    help="apply an autotune.py profile (batch, accumulation, chunk, switches); a flag given on the "
                         "command line wins over the profile")
    ap.add_argument("--autotune", action="store_true",
                    help="run autotune.py --quick for this model first and apply its profile (see --objective)")
    ap.add_argument("--objective", default="throughput", choices=["throughput", "memory", "balanced", "fixed_batch"],
                    help="with --autotune")
    return ap


def parse(argv=None):
    return build_parser().parse_args(argv)


def given_flags(argv=None):
    """The destinations of the options given on the command line, as opposed to left at their defaults."""
    ap = build_parser()
    for a in ap._actions:
        a.default = argparse.SUPPRESS
    return set(vars(ap.parse_args(argv)))


def execution_config(trainer, args, lagged, kernel, device):
    """What runs, as opposed to what was asked for: the switches set by flags, environment variables and what this
    machine supports, resolved for this trainer. Stored in args.json ("effective") and printed at the start."""
    import platform
    import subprocess
    from tbt import accum as accum_mod
    from tbt import tern_kernels
    cfg, lc = trainer.cfg, lean.configure()
    cuda = torch.device(device).type == "cuda"
    int_layers = [e for e in trainer.layers if e.module.act_bits <= 8]
    int_mm = bool(lc["int_mm"] and cuda and tern_kernels.available(device) and trainer.rebuild_ternary and int_layers)
    sums_kernels = bool(accum_mod.KERNELS and cuda and accum_mod._K.available(device))
    if trainer.accum > 1 and trainer.clip.mode == "global":
        clip_impl = "exact every update, from the gradient sums"
    elif trainer.clip.mode == "none":
        clip_impl = "none"
    else:
        exact = "two backward passes" if (not trainer.one_pass_clip or trainer.clip.passes == "two") else "one pass, held gradients"
        clip_impl = f"{'lagged' if lagged else trainer.clip.passes}; exact steps: {exact}"
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__)), timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001  not a git checkout, or no git
        commit = None
    gpu = None
    if cuda:
        props = torch.cuda.get_device_properties(device)
        gpu = {"name": props.name, "memory_bytes": props.total_memory, "capability": f"{props.major}.{props.minor}"}
    try:
        import triton
        triton_version = triton.__version__
    except Exception:  # noqa: BLE001
        triton_version = None
    return {
        "env": {k: os.environ.get(k) for k in ("TBT_LEAN_INT_MM", "TBT_LEAN_REBUILD", "TBT_ACCUM_KERNELS",
                                                "TBT_LEAN_FAST", "TBT_LEAN_RECOMPUTE") if os.environ.get(k) is not None},
        "compiled_layers": bool(lc["fast"]), "block_recompute": bool(lc["recompute"]),
        "fused_optimizer_kernel": bool(kernel),
        "integer_forward": int_mm,
        "rebuild_from_codes": sorted(lc["rebuild"]) if (int_mm and trainer.fuse) else [],
        "rebuild_blocks": None if lc["rebuild_blocks"] is None else sorted(lc["rebuild_blocks"]),
        "grad_mm": lc["grad_mm"],                    # experimental when not bf16: other arithmetic in the backward
        "attention_kernel": lc["attn"], "fused_prep": lc["fused_prep"], "fused_ffn_backward": lc["fused_ffn_bwd"],
        "gradient_sums": None if not (trainer.accum > 1 or cfg.loop_iters > 1) else
            {"bits": trainer.accum_bits, "backend": "pytorch in place" if trainer.accum_bits == 32 else
             ("triton" if sums_kernels else "pytorch chunked"),
             "matmul_epilogue": bool(sums_kernels and int_layers)},
        "clip": clip_impl, "act_bits": cfg.act_bits, "accum": trainer.accum,
        "layers_physical": cfg.n_layers, "layers_executed": len(cfg.block_order()),
        "device": str(device), "gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
        "triton": triton_version, "python": platform.python_version(), "git_commit": commit, "seed": args.seed,
    }


def peak_memory(device):
    """(bytes, how it was measured). GPU: the allocator's peak since the trainer was built.
    CPU: the process's peak private bytes since it started (it cannot be reset)."""
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated(device), "cuda_max_allocated"
    return process_memory()["peak"], "process_peak"


class PhasePeaks:
    """GPU only: the allocator's peak of each phase on its own, for the training steps between two log lines and
    for each evaluation (whose int8 copies of the ternary matrices are not part of a training step), and the
    running maximum over all of them, which is what `peak_memory` reports. The allocator's peak is reset at the
    start of each phase; nothing else in a run reads it."""

    def __init__(self, device):
        self.on = str(device).startswith("cuda")
        self.device, self.steps, self.run = device, 0, 0

    def _take(self):
        p = torch.cuda.max_memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.run = max(self.run, p)
        return p

    def steps_so_far(self):
        """Close the current stretch of training steps (an evaluation follows)."""
        if self.on:
            self.steps = max(self.steps, self._take())

    def eval_done(self):
        """The peak of the evaluation that just ended."""
        return self._take() if self.on else None

    def log_line(self):
        """The peak of the training steps since the last log line; starts the next stretch."""
        if not self.on:
            return None
        p, self.steps = max(self.steps, self._take()), 0
        return p


def trim_log(path, step, keep_eval=True):
    """Drop the records a run resumed from its checkpoint at `step` writes again: those of later steps, and the
    training records of `step` itself. Its evaluation came before the checkpoint and stays (`keep_eval`), unless the
    resumed run evaluates `step` again: a checkpoint at the last step is evaluated, saved and exported once more.
    A line cut off by the interruption is dropped too."""
    if not os.path.exists(path):
        return
    keep = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            s = r.get("step", -1)
            if s < step or (s == step and keep_eval and "val_loss" in r):
                keep.append(line if line.endswith("\n") else line + "\n")

    def write(tmp):
        with open(tmp, "w") as f:
            f.writelines(keep)
    save_atomic(write, path)


def val_batches(val, iters, seed=0, split=1):
    """`iters` draws of val.batch sequences, the same every eval and every run (as train.py), each handed on in
    `split` equal parts. With accumulation val.batch is --batch x --accum and split is --accum, so a run evaluates the
    sequences a run of one batch of that size evaluates, --batch at a time (the mean over equal parts is the mean)."""
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        x, y = val.get(rng)
        yield from zip(x.chunk(split), y.chunk(split))


def load_checkpoint(path):
    """A checkpoint of this script, read onto the CPU without running pickled code. The trainer moves its tensors
    to the device one at a time as it adopts them, so the device never holds the checkpoint next to the state the
    trainer is built with."""
    return torch.load(path, map_location="cpu", weights_only=True)


def export_checkpoint(args):
    ck = load_checkpoint(args.export)
    tr = RealTrainer.load(ck, device=args.device)
    out = args.export_out or os.path.join(os.path.dirname(args.export), "packed.pt")
    meta = ck.get("meta")
    del ck
    out = save_atomic(lambda p: tr.export(p, meta=meta), out, keep=True)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, tr.cfg.vocab_size, (4, min(256, tr.cfg.seq_len)), generator=g).to(args.device)
    diff, agree = tr.verify_export(out, x)
    sb = tr.stored_bytes()
    print(f"verify: max |logit diff| = {diff:.2e}, top-1 agreement = {agree * 100:.2f}%")
    print(f"wrote {out}  ({os.path.getsize(out) / 2 ** 20:.2f} MB on disk; training checkpoint "
          f"{os.path.getsize(args.export) / 2 ** 20:.2f} MB; training state in memory {sb['total'] / 2 ** 20:.2f} MB)")


PROFILE_FLAGS = {"batch": "batch", "accum": "accum", "accum_bits": "accum_bits", "chunk": "chunk",
                 "recompute": "recompute", "fast": "fast", "two_pass_clip": "two_pass_clip"}


def apply_profile(args, argv, path):
    """Profile settings for every option not given on the command line; warns when the profile was tuned for
    other hardware, software, code or another model."""
    with open(path) as f:
        prof = json.load(f)
    w = prof.get("winner")
    if not w:
        raise SystemExit(f"--profile {path}: no winning configuration in it (status {prof.get('status')})")
    given = given_flags(argv)
    applied = {}
    for k, dest in PROFILE_FLAGS.items():
        if k in w and dest not in given:
            setattr(args, dest, w[k])
            applied[dest] = w[k]
    for k in ("int_mm", "rebuild", "grad_mm"):
        if k in w and k not in given:
            v = w[k]
            setattr(args, k, ("on" if v else "off") if isinstance(v, bool) else str(v))
            applied[k] = getattr(args, k)
    if "rebuild_blocks" in w and w["rebuild_blocks"] is not None and "rebuild_blocks" not in given:
        args.rebuild_blocks = str(w["rebuild_blocks"])
        applied["rebuild_blocks"] = args.rebuild_blocks
    m = prof.get("model", {})
    mismatch = [f"{k} {m[k]} (here {getattr(args, k)})" for k in ("d_model", "n_layers", "n_heads", "ffn_dim", "seq_len")
                if k in m and m[k] != getattr(args, k)]
    try:
        from autotune import fingerprint
        fp, old = fingerprint(), prof.get("fingerprint", {})
        mismatch += [f"{k} {old.get(k)} (here {fp.get(k)})" for k in ("gpu", "torch", "triton", "code_hash")
                     if old.get(k) != fp.get(k)]
    except Exception as e:  # noqa: BLE001
        mismatch.append(f"could not check the hardware fingerprint ({e!r})")
    print(f"profile {path}: applied {applied}" + (f"; tuned for another setup: {', '.join(mismatch)}" if mismatch else ""))
    if prof.get("changes_arithmetic"):
        print("profile: its settings change the training arithmetic (tuned with --experimental)")
    args.profile_applied = {"path": path, "applied": applied, "mismatch": mismatch}


def main(argv=None):
    args = parse(argv)
    if args.export:
        return export_checkpoint(args)
    if args.autotune:
        import subprocess
        import sys
        out = os.path.join(args.out_dir, args.run, "autotune_profile.json")
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "autotune.py"), "--quick",
               "--objective", args.objective, "--out", out, "--d_model", str(args.d_model), "--n_layers",
               str(args.n_layers), "--n_heads", str(args.n_heads), "--ffn_dim", str(args.ffn_dim), "--seq_len",
               str(args.seq_len), "--act_bits", str(args.act_bits), "--data", args.data, "--no_validate"]
        if args.objective == "fixed_batch" or "batch" in given_flags(argv):
            cmd += ["--objective", "fixed_batch", "--effective_batch", str(args.batch * (args.accum or 1))]
        print("autotune: " + " ".join(cmd[2:]), flush=True)
        if subprocess.run(cmd).returncode:
            raise SystemExit("autotune failed; run without --autotune or with --profile")
        args.profile = out
    if args.profile:
        apply_profile(args, argv, args.profile)
    if args.int_mm is not None:
        lean.configure(int_mm=args.int_mm == "on")
    if args.rebuild is not None:
        lean.configure(rebuild=args.rebuild)                    # full / none / on / off / "ffn,resid" ...
    if args.rebuild_blocks is not None:
        lean.configure(rebuild_blocks=args.rebuild_blocks)
    if args.grad_mm is not None:
        lean.configure(grad_mm=args.grad_mm)
    assert args.accum is None or args.accum >= 1, "--accum must be at least 1"
    run_dir = os.path.join(args.out_dir, args.run)
    old_run = None if args.resume else check_run_dir(run_dir, args.overwrite)   # refused before anything is built
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = args.device

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    vocab = int(math.ceil(meta["vocab_size"] / 64) * 64)
    final_bits = args.act_bits
    start_bits = 8 if (args.a8_frac > 0 and final_bits < 8) else final_bits
    cfg = Config(vocab_size=vocab, seq_len=args.seq_len, d_model=args.d_model, n_layers=args.n_layers,
                 n_heads=args.n_heads, ffn_dim=args.ffn_dim, quant="ternary", act_bits=start_bits,
                 hadamard=args.hadamard, hadamard_layers=args.hadamard_layers, bias=args.bias,
                 ffn_act=args.ffn_act, tie_embeddings=True, loop_start=args.loop_start, loop_end=args.loop_end,
                 loop_iters=args.loop_iters, n_kv_heads=args.n_kv_heads, window=args.window,
                 global_blocks=args.global_blocks, rope_theta=args.rope_theta, rope_scale=args.rope_scale)
    cfg.block_order()                                           # checks the loop range
    lagged = args.clip_passes == "lagged"
    assert not lagged or args.clip_mode == "global", "--clip_passes lagged needs --clip_mode global"
    assert not lagged or args.clip_lag >= 1, "--clip_lag must be at least 1"
    trainer_cls = LaggedClipTrainer if lagged else RealTrainer
    if args.fast:
        lean.configure(fast=True)                               # compiled lean layers, as TBT_LEAN_FAST=1
    if args.recompute:
        lean.configure(recompute=True)                          # block recomputation, as TBT_LEAN_RECOMPUTE=1
    recipe = dict(lat_bits=args.lat_bits, lat_beta1=args.lat_beta1, regrid_tol=args.regrid_tol, m_round=args.m_round,
                  emb_m_round=args.emb_m_round, scale_dtype=args.scale_dtype, grad_clip=args.grad_clip,
                  clip_mode=args.clip_mode, clip_passes="auto" if lagged else args.clip_passes,
                  clip_patience=args.clip_patience,
                  clip_margin=args.clip_margin, gate_lr_mult=args.gate_lr_mult,
                  gate_layers=tuple(int(i) for i in args.gate_layers.split(",") if i.strip()),
                  chunk=args.chunk, pack=not args.no_pack, fuse=not args.no_fuse, amp=not args.no_autocast,
                  accum=args.accum or 1, accum_bits=args.accum_bits or 32,
                  one_pass_clip=not args.two_pass_clip)
    peak = args.lr

    rng = np.random.default_rng(args.seed)
    start_step, best = 0, float("inf")
    if args.resume:
        ck = load_checkpoint(args.resume)
        saved = Config.from_dict(ck["cfg"]).to_dict()           # a 0.1.1 checkpoint has no loop fields
        assert saved == {**cfg.to_dict(), "act_bits": saved["act_bits"]}, "--resume: the model arguments differ"
        if ck["step"] > args.steps:
            raise SystemExit(f"--resume: the checkpoint is at step {ck['step']}, past --steps {args.steps}")
        # the checkpoint's recipe, except where a flag on the command line says otherwise, and then say so
        defaults = inspect.signature(RealTrainer.__init__).parameters    # keys a pre-0.1.2 checkpoint lacks
        explicit = given_flags(argv)
        given = {}
        for flag, k in RECIPE_FLAGS.items():
            if flag not in explicit:
                continue
            old = ck["hyper"].get(k, defaults[k].default)
            if recipe[k] == old:
                continue
            if k in LAYOUT_KEYS:
                raise SystemExit(f"--resume: --{flag} {getattr(args, flag)} differs from the checkpoint's {old}; it sets "
                                 "the layout of the stored state and cannot change within a run")
            given[k] = recipe[k]
            inv = flag in INVERTED
            what = (f"--{flag}" if getattr(args, flag) else f"--no-{flag}") if flag == "two_pass_clip" else (
                f"--{flag}" if inv else f"--{flag} {getattr(args, flag)}")
            print(f"note: {what} overrides the checkpoint's {f'{k}={old}' if inv else old}")
        trainer = trainer_cls.load(ck, device=device, **given)
        c = trainer.clip                                        # the clip settings asked for, not the saved ones
        for attr, k, conv in (("clip", "grad_clip", float), ("mode", "clip_mode", str), ("passes", "clip_passes", str),
                              ("margin", "clip_margin", float), ("patience", "clip_patience", int),
                              ("patience0", "clip_patience", int)):
            if k in given:
                setattr(c, attr, conv(given[k]))
        rng.bit_generator.state = ck["data_rng"]
        start_step, best = ck["step"], ck["best"]
        print(f"resumed {args.resume} at step {start_step}")
        if not trainer.gen_restored:
            print("note: this checkpoint was written on the other kind of device (cpu / cuda); the rounding generator "
                  "was seeded anew, so the run continues from the saved weights but not with the same random draws")
        del ck
    else:
        # The float model is built on the CPU and converted one matrix at a time, so the device never holds it.
        trainer = trainer_cls(TernaryLM(cfg), device=device, seed=args.seed, **recipe)
    if lagged:
        trainer.lag, trainer.exact_steps = args.clip_lag, args.clip_exact_steps
    if args.fast:
        trainer.set_fast(True)                                  # not stored in checkpoints, so set after a resume too
    # the recipe that runs (on --resume mostly the checkpoint's), for the lines below and args.json
    for flag, k in RECIPE_FLAGS.items():
        v = trainer.hyper[k]
        v = (not v) if flag in INVERTED else ",".join(map(str, v)) if k == "gate_layers" else v
        setattr(args, flag, "lagged" if (k == "clip_passes" and lagged) else v)
    # what actually runs, not only what was asked for: the kernel needs CUDA, Triton and bf16 or fp32 block scales
    kernel = args.fast and all(e.state._use_kernel() for e in trainer.layers)
    why = "" if kernel or not args.fast else " (requested, but not available here: needs CUDA, Triton and bf16 or fp32 block scales)"
    # with accumulation every update is clipped exactly by its sums' norm, in one backward pass per micro-batch
    passes = ("exact (gradient sums)" if trainer.accum > 1 and trainer.clip.mode == "global" else
              "lagged" if lagged else trainer.clip.passes)
    print(f"speed: compiled layers {'on' if lean.configure()['fast'] else 'off'}, fused optimizer kernel "
          f"{'on' if kernel else 'off'}{why}, clip {trainer.clip.mode}/{passes}, "
          f"block recompute {'on' if lean.configure()['recompute'] else 'off'}")
    args.effective = execution_config(trainer, args, lagged, kernel, device)
    eff = args.effective
    eff["step_memory_bytes"] = mem = trainer.step_memory()
    print("memory beyond activations (MB, each an upper bound during a step): " +
          ", ".join(f"{k} {v / 2 ** 20:.1f}" for k, v in mem.items()))
    print(f"effective: integer forward {'on' if eff['integer_forward'] else 'off'}, rebuild from codes "
          f"{','.join(eff['rebuild_from_codes']) or 'off'}, clip {eff['clip']}, gradient sums {eff['gradient_sums']}, "
          f"backward matmuls {eff['grad_mm']}{' (EXPERIMENTAL)' if eff['grad_mm'] != 'bf16' else ''}, "
          f"layers {eff['layers_physical']} physical / {eff['layers_executed']} executed, "
          f"{(eff['gpu'] or {}).get('name', eff['device'])}, torch {eff['torch']}, commit {eff['git_commit']}")
    peaks = PhasePeaks(device)
    if peaks.on:
        torch.cuda.reset_peak_memory_stats(device)

    rep, sb = trainer.counts(), trainer.stored_bytes()
    n_all = sum(rep.values())
    print(f"params: ternary={rep['ternary'] / 1e6:.2f}M  embed/head={rep['embed_head'] / 1e6:.2f}M  "
          f"other_fp={rep['other_fp'] / 1e3:.1f}K  | peak lr {peak}")
    print(f"real S4: latent {args.lat_bits}-bit midrise (sr), m 4-bit ({args.m_round}), v 4-bit, {args.scale_dtype} block "
          f"scales -> {sb['per_ternary_weight']:.4f} bytes per ternary weight; embedding fp16 + 4-bit m, v -> "
          f"{sb['per_embedding_weight']:.4f} bytes per weight")
    print(f"training state, whole model (gradient excluded): {sb['total'] / 2 ** 20:.1f} MB "
          f"vs {12 * n_all / 2 ** 20:.1f} MB for fp32 AdamW ({12 * n_all / sb['total']:.2f}x)")
    if cfg.loop_iters > 1 and cfg.loop_end > cfg.loop_start:
        print(f"looped core: blocks {cfg.loop_start}..{cfg.loop_end - 1} run {cfg.loop_iters} times "
              f"({len(cfg.block_order())} block passes per forward from {cfg.n_layers} blocks)")
    if args.accum > 1 or trainer.accum_bytes():
        # the fused GPU kernels add, measure and read the 16/8/4-bit sums in one pass, with no workspace
        fused = args.accum_bits < 32 and GradAccumulator((1,), args.accum_bits, device=device).kernels()
        work = ("fused GPU kernels, no workspace" if fused else
                f"plus up to {workspace_bytes(args.accum_bits) / 2 ** 20:.0f} MB of workspace per add")
        print(f"gradient sums: {args.accum} micro-batch(es) of {args.batch} sequences, {args.accum_bits}-bit, "
              f"up to {trainer.accum_bytes() / 2 ** 20:.1f} MB stored during a step ({work})")
        if args.accum_bits == 4:
            print("note: 4-bit gradient sums are experimental: on the test model they were 48% off the exact gradient on "
                  "average (8 micro-batches); every micro-batch and every use of a looped layer adds rounding noise")

    train = Batches(os.path.join(args.data, "train.bin"), args.seq_len, args.batch, device)
    # validation draws batches of the update's size (--batch x --accum), evaluated --batch at a time: a run with
    # accumulation is scored on the same sequences as one batch of that size (before 0.1.2's release it drew --batch,
    # a quarter of the sequences at --accum 4, and a harder quarter on TinyStories: +0.016 to +0.021 nats)
    val = Batches(os.path.join(args.data, "val.bin"), args.seq_len, args.batch * args.accum, device)

    if args.resume:                                             # the same log, up to the checkpoint
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        trim_log(os.path.join(run_dir, "log.jsonl"), start_step, keep_eval=start_step < args.steps)
        log = open(os.path.join(run_dir, "log.jsonl"), "a")
    else:
        log = start_run_dir(run_dir, old_run, args)
    switch_step = int(args.steps * args.a8_frac) if start_bits != final_bits else -1
    tok_per_step = args.batch * args.accum * args.seq_len
    if trainer.tokens_seen is None:                             # a checkpoint from before 0.1.2 kept no count
        trainer.tokens_seen = start_step * tok_per_step
        print(f"note: the checkpoint has no token count; estimated {trainer.tokens_seen:,} from the current batch settings")
    t_train = 0.0                                               # seconds in training steps since the last log line
    clip_hits = n_two = n_exact = n_since = 0
    step_times = []
    n_steps = n_clipped = 0                                     # this process's steps, for the accumulation summary
    model = trainer.model

    for step in range(start_step, args.steps + 1):
        if step == switch_step:
            model.set_act_bits(final_bits)
            print(f"step {step}: switching activations A{start_bits} -> A{final_bits}")

        resumed_here = args.resume is not None and step == start_step and step < args.steps
        if (step % args.eval_every == 0 or step == args.steps or step == args.stop_after) and not resumed_here:
            peaks.steps_so_far()
            vl = trainer.evaluate(val_batches(val, args.eval_iters, split=args.accum))
            dead = trainer.dead_units(val_batches(val, 4, seed=1, split=args.accum))   # train.py's dead_units: 4 val batches, rng 1
            ws = trainer.weight_stats()
            eval_pk = peaks.eval_done()
            pk, how = (peaks.run, "cuda_max_allocated") if peaks.on else peak_memory(device)
            rec = {"step": step, "val_loss": vl, "val_ppl": math.exp(vl), "act_bits": model.cfg.act_bits,
                   "tokens": trainer.tokens_seen, "zero_frac": ws["zero_frac"], "dead": dead,
                   "lat_edge": ws["lat_edge"], "regrids": ws["regrids"], "wstats": ws["wstats"],
                   "state_bytes": trainer.stored_bytes()["total"], "peak_mem": pk, "peak_mem_kind": how,
                   "clip_exact_steps": trainer.clip.exact_steps, "clip_two_pass_steps": trainer.clip.two_pass_steps,
                   "clip_one_pass_exact_steps": trainer.clip.one_pass_exact_steps,
                   "clip_inexact_steps": trainer.clip.inexact_steps, "clip_clipped_steps_total": trainer.clip.clipped_steps,
                   "clip_missed": len(trainer.clip.missed), "micro_batches": trainer.micro_batches_seen}
            if eval_pk is not None:
                rec["eval_peak_mem"] = eval_pk                  # this evaluation alone
            if trainer.accum > 1:   # accumulation steps clip exactly in one pass, outside ClipSchedule's counts
                rec.update(clip_steps=n_steps, clip_clipped_steps=n_clipped)
            if lagged:   # lagged steps bypass ClipSchedule: their record is the trainer's own
                rec.update(lagged_steps=getattr(trainer, "lagged_steps", 0), lag_spikes=getattr(trainer, "spikes", 0))
            print(f"[eval] step {step:5d}  val {vl:.4f}  ppl {math.exp(vl):8.2f}  A{model.cfg.act_bits}"
                  f"  zeros {ws['zero_frac']:.3f}  dead {np.mean(dead):.3f} (L1 {dead[1] if len(dead) > 1 else 0:.2f})"
                  f"  state {rec['state_bytes'] / 2 ** 20:.1f} MB  peak {pk / 2 ** 20:.0f} MB ({how})")
            log.write(json.dumps(rec) + "\n"); log.flush()
            if vl < best and model.cfg.act_bits == final_bits:
                best = vl
                is_best = True
            else:
                is_best = False
            extra = dict(step=step, val_loss=vl, best=best, meta=meta, data_rng=rng.bit_generator.state)
            last = os.path.join(run_dir, "last.pt")
            saved = save_atomic(lambda p: trainer.save(p, **extra), last, keep=True)   # an interrupted save keeps
            if is_best:                                                 # the previous one; a held one is kept aside
                copy_atomic(saved, os.path.join(run_dir, "best.pt"), keep=True)   # the same bytes: linked, not written
            peaks.eval_done()                                   # the checkpoint's peak: not counted as a step's
        if step == args.steps or (args.stop_after is not None and step >= args.stop_after):
            break

        lr, wd = lr_wd_at(step, args, peak)
        t0 = time.perf_counter()
        if args.accum > 1:                                      # one draw per micro-batch, as train.py; each built
            x, y = (train.get(rng) for _ in range(args.accum)), None   # when the trainer reaches it
        else:
            x, y = train.get(rng)
        out = trainer.step(x, y, lr, wd)                        # ends with a host sync: loss and norm are read
        dt = time.perf_counter() - t0
        t_train += dt
        step_times.append(dt)
        n_since += 1
        clip_hits += out["gnorm"] > trainer.clip.clip           # the threshold that runs
        n_two += out["passes"] == 2
        n_exact += bool(out.get("exact", out["passes"] == 2))
        n_steps += 1
        n_clipped += bool(out["clipped"])
        if out["event"]:
            what = ("one backward pass from the next step" if out["event"] == "to_one" else
                    f"norm {out['gnorm']:.3f} exceeded {trainer.clip.clip} in a one-pass step (applied unclipped); back to two passes")
            print(f"step {step}: clip schedule: {what}")
            log.write(json.dumps({"step": step, "clip_event": out["event"], "gnorm": out["gnorm"]}) + "\n")

        last = step + 1 == args.steps or (args.stop_after is not None and step + 1 >= args.stop_after)
        if step % args.log_every == 0 or last:                   # the final window too, however short
            tps = tok_per_step * n_since / t_train              # training steps only: eval and checkpoints excluded
            step_pk = peaks.log_line()
            pk, how = (peaks.run, "cuda_max_allocated") if peaks.on else peak_memory(device)
            print(f"step {step:5d}  loss {out['loss']:.4f}  lr {lr:.2e}  wd {wd:.2f}  gnorm {out['gnorm']:.2f}  "
                  f"{tps / 1e3:.1f}k tok/s  passes {out['passes']}  peak {pk / 2 ** 20:.0f} MB"
                  + (f" (steps {step_pk / 2 ** 20:.0f} MB)" if step_pk is not None else ""))
            rec = {"step": step, "window_steps": n_since, "train_s": t_train,   # this window's steps and their time
                   "loss": out["loss"], "lr": lr, "gnorm": out["gnorm"], "clip_frac": clip_hits / n_since,
                   "two_pass_frac": n_two / n_since, "exact_frac": n_exact / n_since, "tok_per_s": tps, "peak_mem": pk, "peak_mem_kind": how}
            if step_pk is not None:
                rec["step_peak_mem"] = step_pk                  # the training steps since the last log line alone
            if peaks.on:
                rec["peak_reserved"] = torch.cuda.max_memory_reserved(device)   # the allocator's, since the start
            st = np.asarray(step_times) * 1e3                   # wall time per step (each ends with a host sync)
            rec.update(step_ms_p10=float(np.percentile(st, 10)), step_ms_p50=float(np.percentile(st, 50)),
                       step_ms_p90=float(np.percentile(st, 90)))
            step_times = []
            clip_hits = n_two = n_exact = n_since = 0
            t_train = 0.0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if not math.isfinite(out["loss"]) or (step > args.warmup and out["loss"] > math.log(vocab) + 1):
                log.write(json.dumps({"step": step, "diverged": True, "loss": out["loss"]}) + "\n")
                log.flush()
                print(f"DIVERGED at step {step}: loss {out['loss']}")
                raise SystemExit(3)

    if step == args.steps:
        packed = os.path.join(run_dir, "packed.pt")
        packed = save_atomic(lambda p: trainer.export(p, meta=meta), packed, keep=True)
        x, _ = next(val_batches(val, 1, split=args.accum))
        diff, agree = trainer.verify_export(packed, x[:4])
        print(f"export (final step): {packed}  max |logit diff| vs the training path in eval = {diff:.2e}, "
              f"top-1 agreement {agree * 100:.2f}%")
        log.write(json.dumps({"step": step, "export_max_logit_diff": diff, "export_top1_agree": agree}) + "\n")
    c = trainer.clip
    if trainer.accum > 1 and c.mode == "global":
        print(f"clip: exact on every step from the gradient sums (one backward pass per micro-batch): "
              f"{n_clipped} of the {n_steps} steps of this process clipped")
    elif c.mode == "none":
        print("clip: none (the norm is only logged)")
    elif lagged:
        print(f"clip: {c.exact_steps} exact steps ({c.two_pass_steps} in two backward passes, {c.one_pass_exact_steps} "
              f"in one; {c.clipped_steps} clipped)")
    else:
        print(f"clip: {c.exact_steps} exact steps ({c.two_pass_steps} in two backward passes, {c.one_pass_exact_steps} "
              f"in one; {c.clipped_steps} clipped), {c.inexact_steps} one-pass steps without the exact clip "
              f"({len(c.missed)} of them over the threshold), switches {c.switches}")
    if lean.configure()["fast"]:
        info = lean.fast_info()
        print(f"compiled lean functions: {len(info['compiled'])}, fell back: {len(info['failed'])} {sorted(info['failed'])}")
        log.write(json.dumps({"step": step, "compiled_functions": len(info["compiled"]),
                              "compile_fallbacks": info["failed"]}) + "\n")
    if lagged:
        print(f"lagged clip: {getattr(trainer, 'lagged_steps', 0)} one-pass lagged steps, "
              f"{getattr(trainer, 'spikes', 0)} spikes (norm above 1.5x the recent maximum and above the threshold)")
    print(f"done. best val loss (A{final_bits}) {best:.4f}  -> {run_dir}")
    log.close()


if __name__ == "__main__":
    main()
