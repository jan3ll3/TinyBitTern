"""The shared GPU lock: the directory <repository root>/.gpu.lock exists while someone is using the GPU.

  with gpu_lock("what I am running"):
      ...

Creating a directory is atomic, so two processes cannot both get it. If it exists we wait and retry.
After taking the lock we also require three quiet readings in a row (GPU utilization under 10%): with the
lock ours, anything still busy is a job that ignores the lock, and we must not run beside it. If the GPU is
not quiet the lock is given back and we wait, for at most `busy_wait` seconds; after that we go ahead with a
warning rather than wait forever (a display or a foreign job can keep the GPU busy indefinitely). When the
utilization cannot be read at all (no nvidia-smi, as on a CPU-only machine) the lock alone is used.
The owner file records the holder's process id and host: a lock left behind by a process that no longer runs
on this host (killed during its hold) is removed instead of being waited on forever.
Every hold is appended to runs/useful/gpu_time.jsonl so the total GPU time of these tests can be added up.

wait_while_locked() is for CPU-only work that should not disturb another process's timing run.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import socket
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
    """Three readings under QUIET percent in a row. Returns (ok, the readings); ok is None when the
    utilization cannot be read (nvidia-smi missing or failing), so quietness cannot be checked."""
    seen = []
    for i in range(readings):
        if i:
            time.sleep(gap)
        u = utilization()
        seen.append(u)
        if u is None:
            return None, seen
        if u >= QUIET:
            return False, seen
    return True, seen


def _alive(pid: int) -> bool:
    """Whether process `pid` runs on this machine (True when unsure)."""
    if os.name == "nt":                                  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() != 87         # ERROR_INVALID_PARAMETER: no such process
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return not ok or code.value == 259               # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


_OWNER_PID = re.compile(r"; pid (\d+) on (\S+)$")


def _owner_line(what: str) -> str:
    return (f"{SESSION}: {what}; taken {time.strftime('%Y-%m-%d %H:%M:%S')}; "
            f"pid {os.getpid()} on {socket.gethostname()}\n")


def _release(owner: Path, line: str | None = None):
    """Remove the lock. With `line` (our owner line) a lock whose owner file names someone else is left alone:
    it is not ours to remove. A missing or partly written owner file counts as ours."""
    if line is not None:
        try:
            text = owner.read_text(errors="replace").strip()
        except OSError:
            text = ""
        if text and not line.strip().startswith(text):
            print(f"[gpu lock] the lock now belongs to someone else ({text}); leaving it", flush=True)
            return
    with contextlib.suppress(OSError):
        owner.unlink()
    with contextlib.suppress(OSError):
        os.rmdir(LOCK)


def _remove_if_stale(owner: Path) -> bool:
    """Remove the lock if its owner file names a process of this host that no longer runs. Returns True if removed.
    Locks whose owner file has no pid (other tools, or one still being written) are never touched.
    The lock is first renamed to a name of our own. Renaming is atomic, so of several waiters that found the
    same stale lock only one moves it; the others find no lock and simply retry. If what we moved is no longer
    the stale lock (it was removed and retaken between our check and the rename), it is put back. Best effort:
    should a third process take the lock in that instant too, the put-back fails and is reported."""
    try:
        text = owner.read_text(errors="replace").strip()
    except OSError:
        return False
    m = _OWNER_PID.search(text)
    if not m or m.group(2) != socket.gethostname() or _alive(int(m.group(1))):
        return False
    tomb = LOCK.with_name(f"{LOCK.name}.stale-{os.getpid()}-{time.time_ns()}")
    try:
        os.rename(LOCK, tomb)
    except OSError:                                      # another waiter moved it first, or it is gone
        return False
    try:
        moved = (tomb / owner.name).read_text(errors="replace").strip()
    except OSError:
        moved = ""
    if moved != text:                                    # a live lock taken meanwhile: give it back
        try:
            os.rename(tomb, LOCK)
        except OSError:
            print(f"[gpu lock] could not put back a lock moved by mistake ({moved or 'no owner yet'}); "
                  f"it is left at {tomb}", flush=True)
        return False
    for p in tomb.iterdir():
        with contextlib.suppress(OSError):
            p.unlink()
    with contextlib.suppress(OSError):
        os.rmdir(tomb)
    print(f"[gpu lock] removed a stale lock left by a process that no longer runs: {text}", flush=True)
    return True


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
def gpu_lock(what: str, poll: float = 10.0, busy_wait: float = 1800.0):
    waited, t_start, last_note, busy_since = 0.0, time.time(), -1e9, None
    time.sleep(12)      # yield first: a chain of runs must not retake the lock ahead of processes that are polling for it
    owner, line = LOCK / "owner.txt", _owner_line(what)
    while True:
        try:
            os.mkdir(LOCK)
        except FileExistsError:
            if _remove_if_stale(owner):
                continue
            if time.time() - last_note > 60:
                print(f"[gpu lock] held by: {holder()}; waiting ({time.time() - t_start:.0f} s so far)", flush=True)
                last_note = time.time()
            time.sleep(poll)
            continue
        try:
            owner.write_text(line)
            ok, seen = quiet()
        except BaseException:                            # e.g. Ctrl+C during the readings: do not leave the lock
            _release(owner, line)
            raise
        if ok:
            break
        if ok is None:
            print(f"[gpu lock] cannot read the GPU utilization (readings {seen}); going ahead with the lock alone",
                  flush=True)
            break
        busy_since = time.time() if busy_since is None else busy_since
        if time.time() - busy_since > busy_wait:
            print(f"[gpu lock] the GPU has stayed busy for {time.time() - busy_since:.0f} s (readings {seen}); going "
                  f"ahead anyway: timings of this run may be disturbed", flush=True)
            break
        _release(owner, line)
        print(f"[gpu lock] lock was free but the GPU is busy (utilization readings {seen}): "
              f"a job that ignores the lock? waiting ({time.time() - t_start:.0f} s so far)", flush=True)
        time.sleep(20)
    waited = time.time() - t_start
    t0 = time.time()
    try:
        yield
    finally:
        held = time.time() - t0
        _release(owner, line)
        out = ROOT / "runs" / "useful"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "gpu_time.jsonl", "a") as f:
            f.write(json.dumps({"what": what, "seconds": round(held, 1), "waited": round(waited, 1),
                                "end": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        print(f"[gpu lock] released after {held:.0f} s ({what})", flush=True)
