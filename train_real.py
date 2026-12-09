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

  # continue an interrupted run from its last checkpoint (same arguments plus --resume)
  python train_real.py ... --resume runs/real_tiny/last.pt

  # write the packed inference file from a checkpoint and verify it
  python train_real.py --export runs/real_tiny/best.pt

  # the fastest configuration (the published speed rows): compiled layers, fused optimizer kernel, lagged clip
  python train_real.py --run real_a4 --data data_ts --act_bits 4 --fast --clip_passes lagged

Flags shared with train.py keep its names and meanings. Not offered here: --quant none, --no_tie, --accum > 1,
train.py's --clip_mode lag (a different, per-tensor lagged clip; this script's lagged clip is --clip_passes
lagged), the simulated-layout switches (--lat_round, --grid, --state_bits, --m_bits, --v_bits,
--v_row, --emb_state_bits) and whole-model torch.compile (the lean layers are compiled with --fast). The report
lists every difference.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from tbt import Config, TernaryLM
from tbt import lean
from tbt.real import LaggedClipTrainer, RealTrainer, process_memory
from train import Batches, lr_wd_at


def parse(argv=None):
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
    ap.add_argument("--accum", type=int, default=1, help="must be 1: a fused update cannot accumulate weight gradients")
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
    ap.add_argument("--resume", default=None, help="a last.pt written by this script; continue that run")
    ap.add_argument("--stop_after", type=int, default=None, help="stop after the checkpoint of this step (for tests)")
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
    return ap.parse_args(argv)


def peak_memory(device):
    """(bytes, how it was measured). GPU: the allocator's peak since the trainer was built.
    CPU: the process's peak private bytes since it started (it cannot be reset)."""
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated(device), "cuda_max_allocated"
    return process_memory()["peak"], "process_peak"


def val_batches(val, iters, seed=0):
    rng = np.random.default_rng(seed)                 # same batches every eval and every run, as train.py
    for _ in range(iters):
        yield val.get(rng)


def export_checkpoint(args):
    ck = torch.load(args.export, map_location=args.device, weights_only=False)
    tr = RealTrainer.load(ck, device=args.device)
    out = args.export_out or os.path.join(os.path.dirname(args.export), "packed.pt")
    tr.export(out, meta=ck.get("meta"))
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, tr.cfg.vocab_size, (4, min(256, tr.cfg.seq_len)), generator=g).to(args.device)
    diff, agree = tr.verify_export(out, x)
    sb = tr.stored_bytes()
    print(f"verify: max |logit diff| = {diff:.2e}, top-1 agreement = {agree * 100:.2f}%")
    print(f"wrote {out}  ({os.path.getsize(out) / 2 ** 20:.2f} MB on disk; training checkpoint "
          f"{os.path.getsize(args.export) / 2 ** 20:.2f} MB; training state in memory {sb['total'] / 2 ** 20:.2f} MB)")


def main(argv=None):
    args = parse(argv)
    if args.export:
        return export_checkpoint(args)
    assert args.accum == 1, "--accum must be 1 on the real path (the update is applied inside backward)"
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
                 ffn_act=args.ffn_act, tie_embeddings=True)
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
                  chunk=args.chunk, pack=not args.no_pack, fuse=not args.no_fuse, amp=not args.no_autocast)
    peak = args.lr

    rng = np.random.default_rng(args.seed)
    start_step, best = 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        assert ck["cfg"] == {**cfg.to_dict(), "act_bits": ck["cfg"]["act_bits"]}, "--resume: the model arguments differ"
        trainer = trainer_cls.load(ck, device=device)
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
    # what actually runs, not only what was asked for: the kernel needs CUDA, Triton and bf16 or fp32 block scales
    kernel = args.fast and all(e.state._use_kernel() for e in trainer.layers)
    why = "" if kernel or not args.fast else " (requested, but not available here: needs CUDA, Triton and bf16 or fp32 block scales)"
    print(f"speed: compiled layers {'on' if lean.configure()['fast'] else 'off'}, fused optimizer kernel "
          f"{'on' if kernel else 'off'}{why}, clip {trainer.clip.mode}/{'lagged' if lagged else trainer.clip.passes}, "
          f"block recompute {'on' if lean.configure()['recompute'] else 'off'}")
    if str(device).startswith("cuda"):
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

    train = Batches(os.path.join(args.data, "train.bin"), args.seq_len, args.batch, device)
    val = Batches(os.path.join(args.data, "val.bin"), args.seq_len, args.batch, device)

    run_dir = os.path.join(args.out_dir, args.run)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run_dir, "args.json"), "w"), indent=2)
    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    switch_step = int(args.steps * args.a8_frac) if start_bits != final_bits else -1
    tok_per_step = args.batch * args.seq_len
    t_train = 0.0                                               # seconds in training steps since the last log line
    clip_hits = n_two = n_since = 0
    model = trainer.model

    for step in range(start_step, args.steps + 1):
        if step == switch_step:
            model.set_act_bits(final_bits)
            print(f"step {step}: switching activations A{start_bits} -> A{final_bits}")

        resumed_here = args.resume is not None and step == start_step and step < args.steps
        if (step % args.eval_every == 0 or step == args.steps) and not resumed_here:
            vl = trainer.evaluate(val_batches(val, args.eval_iters))
            dead = trainer.dead_units(val_batches(val, 4, seed=1))   # train.py's dead_units: 4 val batches, rng 1
            ws = trainer.weight_stats()
            pk, how = peak_memory(device)
            rec = {"step": step, "val_loss": vl, "val_ppl": math.exp(vl), "act_bits": model.cfg.act_bits,
                   "tokens": step * tok_per_step, "zero_frac": ws["zero_frac"], "dead": dead,
                   "lat_edge": ws["lat_edge"], "regrids": ws["regrids"], "wstats": ws["wstats"],
                   "state_bytes": trainer.stored_bytes()["total"], "peak_mem": pk, "peak_mem_kind": how,
                   "clip_two_pass_steps": trainer.clip.two_pass_steps, "clip_missed": len(trainer.clip.missed)}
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
            trainer.save(os.path.join(run_dir, "last.pt"), **extra)
            if is_best:
                trainer.save(os.path.join(run_dir, "best.pt"), **extra)
        if step == args.steps or (args.stop_after is not None and step >= args.stop_after):
            break

        lr, wd = lr_wd_at(step, args, peak)
        t0 = time.perf_counter()
        x, y = train.get(rng)
        out = trainer.step(x, y, lr, wd)                        # ends with a host sync: loss and norm are read
        t_train += time.perf_counter() - t0
        n_since += 1
        clip_hits += out["gnorm"] > args.grad_clip
        n_two += out["passes"] == 2
        if out["event"]:
            what = ("one backward pass from the next step" if out["event"] == "to_one" else
                    f"norm {out['gnorm']:.3f} exceeded {args.grad_clip} in a one-pass step (applied unclipped); back to two passes")
            print(f"step {step}: clip schedule: {what}")
            log.write(json.dumps({"step": step, "clip_event": out["event"], "gnorm": out["gnorm"]}) + "\n")

        if step % args.log_every == 0:
            tps = tok_per_step * n_since / t_train              # training steps only: eval and checkpoints excluded
            pk, how = peak_memory(device)
            print(f"step {step:5d}  loss {out['loss']:.4f}  lr {lr:.2e}  wd {wd:.2f}  gnorm {out['gnorm']:.2f}  "
                  f"{tps / 1e3:.1f}k tok/s  passes {out['passes']}  peak {pk / 2 ** 20:.0f} MB")
            rec = {"step": step, "loss": out["loss"], "lr": lr, "gnorm": out["gnorm"], "clip_frac": clip_hits / n_since,
                   "two_pass_frac": n_two / n_since, "tok_per_s": tps, "peak_mem": pk, "peak_mem_kind": how}
            clip_hits = n_two = n_since = 0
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
        trainer.export(packed, meta=meta)
        x, _ = next(val_batches(val, 1))
        diff, agree = trainer.verify_export(packed, x[:4])
        print(f"export (final step): {packed}  max |logit diff| vs the training path in eval = {diff:.2e}, "
              f"top-1 agreement {agree * 100:.2f}%")
        log.write(json.dumps({"step": step, "export_max_logit_diff": diff, "export_top1_agree": agree}) + "\n")
    c = trainer.clip
    if lagged:
        print(f"clip: {c.two_pass_steps} exact two-pass steps ({c.clipped_steps} clipped)")
    else:
        print(f"clip: {c.two_pass_steps} two-pass steps ({c.clipped_steps} clipped), {len(c.missed)} one-pass steps over "
              f"the threshold, switches {c.switches}")
    if lean.configure()["fast"]:
        info = lean.fast_info()
        print(f"compiled lean functions: {len(info['compiled'])}, fell back: {len(info['failed'])} {sorted(info['failed'])}")
    if lagged:
        print(f"lagged clip: {getattr(trainer, 'lagged_steps', 0)} one-pass lagged steps, "
              f"{getattr(trainer, 'spikes', 0)} spikes (norm above 1.5x the recent maximum and above the threshold)")
    print(f"done. best val loss (A{final_bits}) {best:.4f}  -> {run_dir}")
    log.close()


if __name__ == "__main__":
    main()
