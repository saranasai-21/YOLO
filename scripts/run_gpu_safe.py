"""Run ONE GPU job with a temperature guard (laptop-safe training).

Pauses the job at --pause-c, continues at --resume-c, stops it if the GPU
disappears, and refuses to start while another guarded job is running.

    python scripts/run_gpu_safe.py -- python -m ml.training.train_rfdetr_axle
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

LOCK = Path(__file__).resolve().parents[1] / "models" / ".gpu_job.lock"


def gpu_temp() -> int | None:
    """Temperature in C, or None when the driver cannot reach the GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return round(float(r.stdout.strip().splitlines()[0])) if r.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def tree(pid: int) -> list[psutil.Process]:
    try:
        p = psutil.Process(pid)
        return [p, *p.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def each(pid: int, action: str) -> None:
    for p in tree(pid):
        try:
            getattr(p, action)()
        except psutil.Error:
            pass


def guard(proc: subprocess.Popen, pause_c: int, resume_c: int, poll: float, read=gpu_temp) -> int:
    paused, lost = False, 0
    while proc.poll() is None:
        t = read()
        lost = lost + 1 if t is None else 0
        if lost >= 3:
            print("[guard] GPU not responding: stopping the job", flush=True)
            each(proc.pid, "kill")
            proc.wait()
            return 3
        if t is not None and not paused and t >= pause_c:
            print(f"[guard] {t}C: pausing", flush=True)
            each(proc.pid, "suspend")
            paused = True
        elif t is not None and paused and t <= resume_c:
            print(f"[guard] {t}C: continuing", flush=True)
            each(proc.pid, "resume")
            paused = False
        time.sleep(poll)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause-c", type=int, default=80)
    ap.add_argument("--resume-c", type=int, default=68)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command given")
    if cmd[0] == "python":
        cmd[0] = sys.executable
    if gpu_temp() is None:
        print("[guard] GPU not available; restart Windows, then try again", flush=True)
        return 2
    if LOCK.exists() and psutil.pid_exists(int(LOCK.read_text() or 0)):
        print("[guard] another GPU job is already running", flush=True)
        return 4
    LOCK.write_text(str(os.getpid()))
    proc = subprocess.Popen(cmd, env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    try:
        return guard(proc, a.pause_c, a.resume_c, a.poll)
    finally:
        if proc.poll() is None:
            each(proc.pid, "kill")
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
