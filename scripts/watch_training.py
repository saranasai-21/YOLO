"""Live view of a running training job: round, scores, GPU temperature, ETA.

    .venv\\Scripts\\python.exe scripts\\watch_training.py            # the job running now
    .venv\\Scripts\\python.exe scripts\\watch_training.py vehicle    # Phase 2
    add --once to print a single snapshot, --follow to stay open between jobs
"""

from __future__ import annotations

import csv
import itertools
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    "axle": (ROOT / "models" / "rfdetr_axle_run", ROOT / "models" / "axle_phase1.log", 35),
    "vehicle": (ROOT / "models" / "rfdetr_vehicle_run", ROOT / "models" / "vehicle_phase2.log", 15),
    "vehicle2": (ROOT / "models" / "rfdetr_vehicle_v2_run", ROOT / "models" / "vehicle_v2.log", 8),
    "types2": (ROOT / "models" / "vehicle_type_v2_run", ROOT / "models" / "types_v2.log", 8),
    "types": (ROOT / "models" / "vehicle_type_run", ROOT / "models" / "types_phase3.log", 12),
}


def alive() -> bool:
    """True only when a guarded job's process really exists (a restart leaves the lock file behind)."""
    try:
        p = psutil.Process(int((ROOT / "models" / ".gpu_job.lock").read_text()))
        return "python" in p.name().lower() and "run_gpu_safe" in " ".join(p.cmdline())
    except (OSError, ValueError, psutil.Error):
        return False


def gpu() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        t, u, m = [x.strip() for x in r.stdout.split(",")]
        return f"{float(t):.0f}C  load {u}%  memory {int(m) / 1024:.1f} GB"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "not responding"


def rounds(run: Path) -> list[dict]:
    f = run / "metrics.csv"
    if not f.exists():
        return []
    rows = [r for r in csv.DictReader(f.open(encoding="utf-8")) if r.get("val/mAP_50") or r.get("common_recall")]
    return rows


def pct(r: dict, k: str) -> str:
    try:
        return f"{float(r[k]) * 100:5.1f}%"
    except (KeyError, ValueError):
        return "   -  "


def active_job() -> str:
    """The job whose log changed most recently."""
    logs = {n: f for n, f in [("recordings", MINE), ("app", APP), ("compare", COMPARE), *((n, j[1]) for n, j in JOBS.items())] if f.exists()}
    return max(logs, key=lambda n: logs[n].stat().st_mtime) if logs else "vehicle"


COMPARE = ROOT / "models" / "detector_comparison_v2.log"
MINE, APP, DOWN = ROOT / "models" / "mine_tracks.log", ROOT / "models" / "app_test.log", ROOT / "models" / "download_v2.log"


def lines(f: Path) -> list[str]:
    return f.read_text(encoding="utf-8", errors="replace").splitlines() if f.exists() else []


def bar(part: float) -> str:
    return f"[{'#' * int(30 * min(part, 1)):<30}] {min(part, 1):4.0%}"


def recordings() -> str:
    """Progress of the two CCTV recordings (60 minutes each)."""
    log = lines(MINE)
    done = sum(ln.startswith("DONE") for ln in log)
    running = alive()
    guard = next((ln for ln in reversed(log) if "[guard]" in ln), "")
    state = "FINISHED" if done >= 2 else "PAUSED (cooling)" if running and "pausing" in guard else "RUNNING" if running else "NOT RUNNING"
    out = [f"YOUR CCTV RECORDINGS  {datetime.now():%H:%M:%S}   status: {state}",
           f"GPU: {gpu()}   cooling pauses so far: {sum('pausing' in ln for ln in log)}", ""]
    last_done = max((i for i, ln in enumerate(log) if ln.startswith("DONE")), default=-1)
    now = next((ln for ln in reversed(log[last_done + 1:]) if "min of video" in ln), "")
    for i, place in enumerate(("Chakkarakkal", "Chalode")):
        if i < done:
            out.append(f"{place:<13}{bar(1)}  done: {[ln for ln in log if ln.startswith('DONE')][i].split(', ')[1]}")
        elif i == done and now:
            out.append(f"{place:<13}{bar(float(now.split()[0]) / 60)}  {now}")
        else:
            out.append(f"{place:<13}{bar(0)}  {'starting' if i == done and running else 'waiting'}")
    errs = [ln for ln in log if "Error" in ln or "not responding" in ln]
    return "\n".join(out + ([f"LAST ERROR: {errs[-1][:150]}"] if errs else []))


def download() -> str:
    last = next((ln for ln in reversed(lines(DOWN)) if ln.startswith("Train")), "")
    if "DONE" in last:
        return "\n\nExtra images  " + bar(1) + "  done"
    try:
        n, total = last.split()[1].split("/")
        return "\n\nExtra images  " + bar(int(n) / int(total)) + f"  {n} of {total}"
    except (IndexError, ValueError):
        return ""


def app_test() -> str:
    """Progress of the full app test on the recordings."""
    log = lines(APP)
    running = alive()
    guard = next((ln for ln in reversed(log) if "[guard]" in ln), "")
    finished = sum(ln.startswith("== ") for ln in log)
    state = "PAUSED (cooling)" if running and "pausing" in guard else "RUNNING" if running else "FINISHED" if finished else "NOT RUNNING"
    now = next((ln for ln in reversed(log) if ln.startswith("recording ")), "")
    out = [f"FULL APP TEST ON YOUR RECORDINGS  {datetime.now():%H:%M:%S}   status: {state}", f"GPU: {gpu()}", ""]
    if now and running:
        out += [f"{' '.join(now.split()[:2])}  {bar(float(now.split()[2].rstrip('%')) / 100)}", now.split("| ")[-1]]
    i = 0
    while i < len(log):
        if log[i].startswith("== "):
            out += ["", *log[i:i + 3]]
        i += 1
    return "\n".join(out)


def compare() -> str:
    """Progress of the detector comparison on the test images."""
    log = lines(COMPARE)
    now = next((ln for ln in reversed(log) if ln.startswith("progress ")), "")
    guard = next((ln for ln in reversed(log) if "[guard]" in ln), "")
    saved = any(ln.startswith("Saved") for ln in log)
    state = "PAUSED (cooling)" if alive() and "pausing" in guard else "RUNNING" if alive() else "FINISHED" if saved else "NOT RUNNING"
    out = [f"DETECTOR TEST  {datetime.now():%H:%M:%S}   status: {state}", f"GPU: {gpu()}", ""]
    if saved:
        out.append(bar(1))
    elif now:
        out.append(f"{bar(float(now.split()[1]))}  {' '.join(now.split()[2:])}")
    return "\n".join(out)


def snapshot(name: str) -> str:
    if name == "compare":
        return compare()
    if name == "app":
        return app_test()
    if name == "recordings":
        return recordings() + download()
    run, log, total = JOBS[name]
    rows = rounds(run)
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    running = alive() and name == active_job()
    state = "RUNNING" if running else ("FINISHED" if rows and int(rows[-1]["epoch"]) + 1 >= total
                                       else "NOT RUNNING")
    last_guard = next((ln for ln in reversed(text.splitlines()) if "[guard]" in ln), "")
    if state == "RUNNING" and "pausing" in last_guard:
        state = "PAUSED (cooling)"
    out = [f"{name.upper()} TRAINING  {datetime.now():%H:%M:%S}   status: {state}",
           f"GPU: {gpu()}   cooling pauses so far: {text.count('pausing')}", ""]
    if not rows:
        out.append("Waiting for the first round to finish...")
        out += [ln for ln in text.splitlines() if ln.startswith("round ")][-1:]
        return "\n".join(out)
    done = int(rows[-1]["epoch"]) + 1
    part = done / total
    try:  # also move the bar inside a round
        steps = [(int(x["epoch"]), int(x["step"])) for x in csv.DictReader((run / "metrics.csv").open(encoding="utf-8")) if x.get("step")]
        per = (max(n for e, n in steps if e == done - 1) + 1) / done
        part = max(part, min(steps[-1][1] / per / total, (done + 1) / total))
    except (OSError, ValueError, KeyError):
        pass
    out.append(f"{bar(part)}  rounds finished: {done} of {total}")
    started = log.stat().st_ctime if running else None
    if started:
        mins = (time.time() - started) / 60
        out.append(f"Running {mins:.0f} min, about {mins / done * (total - done):.0f} min left "
                   "(less if it stops early)")
    if name.startswith("types"):
        out += [ln for ln in text.splitlines() if ln.startswith("round ")][-1:]
        out += ["", "Round  Correct type (all)  Average per common type"]
        out += [f"{int(r['epoch']) + 1:>5}  {pct(r, 'accuracy'):>18}  {pct(r, 'common_recall'):>23}" for r in rows]
        errs = [ln for ln in text.splitlines() if "Error" in ln]
        return "\n".join(out + ([f"LAST ERROR: {errs[-1][:150]}"] if errs else []))
    out += ["", "Round  Found(recall)  Correct(precision)  mAP50  mAP50-95"]
    for r in rows[-8:]:
        out.append(f"{int(r['epoch']) + 1:>5}  {pct(r, 'val/recall'):>13}  {pct(r, 'val/precision'):>18}"
                   f"  {pct(r, 'val/mAP_50')}  {pct(r, 'val/mAP_50_95')}")
    best = max(rows, key=lambda r: float(r["val/mAP_50_95"]))
    out.append(f"\nBest so far: round {int(best['epoch']) + 1}, mAP50-95 {pct(best, 'val/mAP_50_95')}")
    errs = [ln for ln in text.splitlines() if ("Error" in ln or "not responding" in ln)
            and "cctv_model_versions" not in ln]  # DB warning is harmless
    if errs:
        out.append(f"LAST ERROR: {errs[-1][:150]}")
    return "\n".join(out)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    chosen = args[0] if args else None
    name = chosen or active_job()
    if "--once" in sys.argv:
        print(snapshot(name))
        return
    try:
        for tick in itertools.count():
            name = chosen or active_job()  # follow the next job when it starts
            view = snapshot(name)
            # a turning mark and the clock show that the window itself is alive
            mark = "|/-\\"[tick % 4] if "status: RUNNING" in view else " "
            os.system("cls" if os.name == "nt" else "clear")
            print(f"{mark} {view}")
            if "status: FINISHED" in view and "--follow" not in sys.argv:
                print("\nTRAINING COMPLETE. All rounds are done and nothing is running. Monitor closed.")
                return
            print("\nUpdates every 3 s. Closing this window does not stop the work.")
            time.sleep(3)
    except KeyboardInterrupt:
        print("\nMonitor closed. The work is not affected.")


if __name__ == "__main__":
    main()
