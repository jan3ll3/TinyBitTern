"""The shared GPU lock: the directory <repository root>/.gpu.lock exists while someone is using the GPU.

  with gpu_lock("what I am running"):
      ...

Creating a directory is atomic, so two processes cannot both get it. If it exists we wait and retry.
After taking the lock we also require three quiet readings in a row (GPU utilization under 10%): with the
lock ours, anything still busy is a job that ignores the lock, and we must not run beside it. If the GPU is
not quiet the lock is given back and we wait.
Every hold is appended to runs/useful/gpu_time.jsonl so the total GPU time of these tests can be added up.

wait_while_locked() is for CPU-only work that should not disturb another process's timing run.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / ".gpu.lock"
SESSION = "usefulness-probes"
QUIET = 10          # percent


def utilization():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def quiet(readings=3, gap=2.0):
    """Three readings under QUIET percent in a row. Returns (ok, the readings)."""
    seen = []
    for i in range(readings):
        if i:
            time.sleep(gap)
        u = utilization()
        seen.append(u)
        if u is None or u >= QUIET:
            return False, seen
    return True, seen


def holder():
    try:
        return " | ".join(p.read_text(errors="replace").strip() for p in LOCK.iterdir()) or "unknown"
    except OSError:
        return "?"


def wait_while_locked(poll=2.0):
    """Block while another process holds the GPU lock. Returns the seconds spent waiting."""
    t0 = time.time()
    while LOCK.exists() and not holder().startswith(SESSION):      # our own GPU runs do not time anything
        time.sleep(poll)
    return time.time() - t0


@contextlib.contextmanager
def gpu_lock(what: str, poll: float = 10.0):
    waited, t_start, last_note = 0.0, time.time(), -1e9
    time.sleep(12)      # yield first: a chain of runs must not retake the lock ahead of processes that are polling for it
    owner = LOCK / "owner.txt"
    while True:
        try:
            os.mkdir(LOCK)
        except FileExistsError:
            if time.time() - last_note > 60:
                print(f"[gpu lock] held by: {holder()}; waiting ({time.time() - t_start:.0f} s so far)", flush=True)
                last_note = time.time()
            time.sleep(poll)
            continue
        owner.write_text(f"{SESSION}: {what}; taken {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        ok, seen = quiet()
        if ok:
            break
        with contextlib.suppress(OSError):
            owner.unlink()
        with contextlib.suppress(OSError):
            os.rmdir(LOCK)
        print(f"[gpu lock] lock was free but the GPU is busy (utilization readings {seen}): "
              f"a job that ignores the lock? waiting ({time.time() - t_start:.0f} s so far)", flush=True)
        time.sleep(20)
    waited = time.time() - t_start
    t0 = time.time()
    try:
        yield
    finally:
        held = time.time() - t0
        with contextlib.suppress(OSError):
            owner.unlink()
        with contextlib.suppress(OSError):
            os.rmdir(LOCK)
        out = ROOT / "runs" / "useful"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "gpu_time.jsonl", "a") as f:
            f.write(json.dumps({"what": what, "seconds": round(held, 1), "waited": round(waited, 1),
                                "end": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        print(f"[gpu lock] released after {held:.0f} s ({what})", flush=True)
