"""Day folders: finds the videos of a day, counts them one after the other, chooses the pictures to check
when the whole day is finished, and adds up the hours for the Excel files.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import ctypes
from datetime import date, datetime, timedelta
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
import torch
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import Camera, ManualReviewLog, ProcessingJob, Survey, SurveyDay, SurveyVideo, VehicleEvent, VideoRecord
from backend.app.database.session import SessionLocal
from backend.config_loader import load_config, resolve_path
from backend.exporter import SURVEY_COL_ORDER, _bucket_lorry
from backend.line_approval import LineApproval
from backend.survey_workbooks import OTHERS, DaySheet, Header, HourSheet, Slot

logger = logging.getLogger(__name__)
VIDEO_TYPES = {".dav", ".mp4", ".avi", ".mkv", ".mov", ".ts", ".h264", ".264", ".h265", ".265", ".asf", ".wmv", ".m4v", ".mpg", ".mpeg"}


# ---- finding the videos ----------------------------------------------------------------------------
def start_from_name(name: str) -> Optional[datetime]:
    """Start time from names such as DVR_ch1_main_20260421190000_20260421200000.dav, 20260412_0800_0900, 2026-04-21_19-00-00."""
    day = r"(?P<y>20\d\d)(?P<s>[-_.]?)(?P<m>0[1-9]|1[0-2])(?P=s)(?P<d>0[1-9]|[12]\d|3[01])"
    yad = r"(?P<d>0[1-9]|[12]\d|3[01])(?P<s>[-_.])(?P<m>0[1-9]|1[0-2])(?P=s)(?P<y>20\d\d)"
    joined = r"(?P<h>[01]\d|2[0-3])(?P<mi>[0-5]\d)(?P<se>[0-5]\d)?(?!\d)"
    split = r"(?P<h>[01]\d|2[0-3])[-:.h](?P<mi>[0-5]\d)(?:[-:.m](?P<se>[0-5]\d))?(?!\d)"
    under = r"(?P<h>[01]\d|2[0-3])_(?P<mi>[0-5]\d)_(?P<se>[0-5]\d)(?!\d)"
    hours = r"(?P<h>[01]\d|2[0-3])-(?P<to>[01]\d|2[0-4])(?![-:.]?\d)"                   # 08-09: from 8 to 9 o'clock
    twelve = r"(?P<h>0?[1-9]|1[0-2])(?:[-:._ ]?(?P<mi>[0-5]\d)(?:[-:._ ]?(?P<se>[0-5]\d))?)?[-_ .]?(?P<half>[AaPp])\.?[Mm](?![A-Za-z])"
    for d in (day, yad):
        for t in (twelve, hours, joined, split, under):
            m = re.search(rf"(?<!\d){d}[-_ T.]{{0,3}}{t}", name)
            if m:
                g = m.groupdict()
                h = int(g["h"])
                if g.get("to") and int(g["to"]) not in (h + 1, (h + 1) % 24):
                    continue
                if g.get("half"):
                    h = h % 12 + (12 if g["half"].lower() == "p" else 0)
                try:
                    return datetime(int(g["y"]), int(g["m"]), int(g["d"]), h, int(g.get("mi") or 0), int(g.get("se") or 0))
                except ValueError:
                    continue
    return None


def _natural(name: str) -> List[Any]:
    return [(0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in re.split(r"(\d+)", name) if p]


def scan_folder(folder: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(videos in time order, remarks). Raises ValueError with a message for the user."""
    root = Path(folder.strip().strip('"')).expanduser()
    if not folder.strip() or not root.is_dir():
        raise ValueError("This folder was not found. Check the path, and that the disk is connected.")
    try:
        files = [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_TYPES and p.is_file()]
    except OSError as exc:
        raise ValueError(f"This folder could not be read: {exc}") from exc
    vids, remarks, seen = [], [], {}
    for p in sorted(files, key=lambda p: _natural(str(p.relative_to(root)))):
        size = p.stat().st_size
        if size < 10_000:
            remarks.append(f"{p.name} is empty and was left out.")
            continue
        start = start_from_name(p.name)
        twin = seen.get((start or p.name, size))
        if twin:
            remarks.append(f"{p.name} is the same recording as {twin} and was left out.")
            continue
        seen[(start or p.name, size)] = p.name
        vids.append({"path": str(p), "name": p.name, "size": size, "start": start})
    if not vids:
        raise ValueError("There are no videos in this folder.")
    times = sorted(v["start"] for v in vids if v["start"])
    gaps = sorted((b - a).total_seconds() for a, b in zip(times, times[1:]))
    if len(times) >= 3 and gaps[len(gaps) // 2] < 300 and not any(t.second for t in times):
        # 20260421_0001, 20260421_0002 ...: running numbers, not times
        for v in vids:
            v["start"] = None
        times = []
    if times and max(times) - min(times) >= timedelta(hours=25):
        days = sorted({t.strftime("%d-%m-%Y") for t in times})
        raise ValueError(f"These videos are from {len(days)} different dates ({days[0]} to {days[-1]}). Choose the folder of one day.")
    if len(vids) > 200:
        raise ValueError(f"This folder holds {len(vids)} videos. Choose the folder of one day.")
    vids.sort(key=lambda v: (v["start"] is None, v["start"] or datetime.max, _natural(v["name"])))
    return vids, remarks


def ask_for_folder() -> Optional[str]:
    """Opens the normal Windows folder window on this computer. None = nothing chosen."""
    code = ("import tkinter as t;from tkinter import filedialog as f;r=t.Tk();r.withdraw();r.attributes('-topmost',True);r.update();"
            "import sys;sys.stdout.buffer.write((f.askdirectory(parent=r,title='Choose the folder with the videos of this day') or '').encode('utf-8'))")
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=600,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("The folder window could not be opened. Paste the folder path instead.") from exc
    if done.returncode:
        raise ValueError("The folder window could not be opened. Paste the folder path instead.")
    return done.stdout.decode("utf-8").strip() or None


# ---- adding up -------------------------------------------------------------------------------------
def survey_column(category: str, axle_status: str, lorry: set) -> Tuple[str, bool]:
    """(column of the survey form, True when it is a lorry whose axles are not known)"""
    if category in lorry:
        col = _bucket_lorry(str(axle_status), "")
        return (col, False) if col in SURVEY_COL_ORDER else (OTHERS, True)
    return (category if category in SURVEY_COL_ORDER else OTHERS), False


def follow_clock(readings: List[Dict[str, Any]], start: Optional[datetime]) -> Tuple[Optional[datetime], List[List[float]], bool]:
    """Compare the clock in the picture with the position in the file.

    After a power break a recorder may go on in the same file, or start later than the file name says.
    Returns (time of the first picture, [[second in the file, seconds the clock has jumped since the start], ...],
    True when the clock could be followed to the end). One wrong reading changes nothing: a new time counts
    only when three readings in a row agree on it.
    """
    pts = sorted({round(float(r["elapsed_sec"]), 2): datetime.fromisoformat(r["parsed_dt"]) for r in readings if r.get("parsed_dt")}.items())
    need = 3 if len(pts) >= 5 else 2
    base, seen = start, False            # clock time of second 0, and whether a reading has confirmed it
    now, last_ok, trail = start, 0.0, []
    jumps: List[List[float]] = []
    for sec, clock in pts:
        zero = clock - timedelta(seconds=sec)
        if now is not None and abs((zero - now).total_seconds()) <= 3.0:
            now, last_ok, seen, trail = zero, sec, True, []
        else:
            if now is not None and not (-600 if seen else -86400) <= (zero - now).total_seconds() <= 86400:
                continue                 # a misread date, or a recorder clock that lost its setting
            if trail and abs((zero - trail[-1][1]).total_seconds()) > 3.0:
                trail = []
            trail.append((sec, zero))
            if len(trail) < need:
                continue
            if not seen:                 # the file name was wrong, or there was no time in it
                base, jumps = zero, []
            else:
                jumps.append([round((last_ok + trail[0][0]) / 2, 2), round((zero - base).total_seconds(), 1)])
            now, last_ok, seen, trail = zero, sec, True, []
            continue
        if base is not None and abs((now - base).total_seconds() - (jumps[-1][1] if jumps else 0.0)) > 5.0:  # slow drift
            jumps.append([sec, round((now - base).total_seconds(), 1)])
    return base, jumps, not pts or (seen and pts[-1][0] - last_ok <= 120)


def clock_parts(v: SurveyVideo, length: Optional[float] = None) -> List[Tuple[float, float, datetime]]:
    """The video as (from second, to second, clock time at its beginning): one part, or more after power breaks."""
    if not v.start_iso:
        return []
    start, end = datetime.fromisoformat(v.start_iso), float(length if length is not None else v.duration_sec or 0.0)
    cuts = [[0.0, 0.0], *[c for c in (v.clock_json or []) if c[0] < end]]
    return [(a, b, start + timedelta(seconds=a + jump)) for (a, jump), b in zip(cuts, [c[0] for c in cuts[1:]] + [end])]


def clock_at(v: SurveyVideo, sec: float) -> Optional[datetime]:
    parts = clock_parts(v, max(float(v.duration_sec or 0.0), sec) + 1.0)
    return next((t + timedelta(seconds=sec - a) for a, _b, t in reversed(parts) if sec >= a), None)


def _snap(t: datetime, tol: float) -> datetime:
    hour = (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    return hour if abs((t - hour).total_seconds()) <= tol else t


def hours_of_day(db: Session, day: SurveyDay, cfg: Optional[Dict[str, Any]] = None) -> List[HourSheet]:
    """The finished videos of a day as clock hours with four 15-minute parts each."""
    cfg = cfg or load_config()
    lorry = set(cfg.get("lorry_categories", ["Lorry"]))
    tol = float(cfg.get("survey", {}).get("clock_tolerance_seconds", 120))
    hours: Dict[datetime, HourSheet] = {}
    watched: Dict[datetime, float] = defaultdict(float)
    no_axles: Counter = Counter()

    def hour(t: datetime) -> HourSheet:
        key = t.replace(minute=0, second=0, microsecond=0)
        return hours.setdefault(key, HourSheet(key, [Slot() for _ in range(4)]))

    for v in db.execute(select(SurveyVideo).where(SurveyVideo.day_id == day.id, SurveyVideo.status == "DONE")).scalars():
        if not v.start_iso or not v.job_id:
            continue
        rows = db.execute(select(VehicleEvent.elapsed_sec, VehicleEvent.direction, VehicleEvent.vehicle_category, VehicleEvent.axle_status)
                          .where(VehicleEvent.job_id == v.job_id, VehicleEvent.review_state != "REJECTED")).all()
        length = max(v.duration_sec or 0.0, max((r[0] or 0.0 for r in rows), default=0.0))
        spans = []
        for a, b, start in clock_parts(v, length):
            end = start + timedelta(seconds=b - a)
            # Recorders start and stop a few seconds off the full hour: those seconds still belong to the same hour.
            # Not for a short piece around a power break: there the clock in the picture decides.
            lo = _snap(start, tol) if a == 0 and length >= 1800 else start
            hi = _snap(end, tol) if b == length and length >= 1800 else end
            if hi <= lo:
                lo, hi = start, max(end, start + timedelta(seconds=1))
            spans.append((a, lo, hi, start))
            t = lo.replace(minute=lo.minute // 15 * 15, second=0, microsecond=0)
            while t < hi:
                part = (min(hi, t + timedelta(minutes=15)) - max(lo, t)).total_seconds()
                h = hour(t)
                h.slots[t.minute // 15].covered = True
                watched[h.start] += part
                t += timedelta(minutes=15)
        for sec, direction, cat, axles in rows:
            sec = sec or 0.0
            a, lo, hi, start = next(s for s in reversed(spans) if sec >= s[0] or s is spans[0])
            at = min(max(start + timedelta(seconds=sec - a), lo), hi - timedelta(microseconds=1))
            h = hour(at)
            col, unknown = survey_column(cat, axles, lorry)
            side = h.slots[at.minute // 15].reverse if str(direction).lower() == "reverse" else h.slots[at.minute // 15].forward
            side[col] = side.get(col, 0) + 1
            no_axles[h.start] += unknown
    out = [hours[k] for k in sorted(hours)]
    for h in out:
        h.watched, notes = watched[h.start], []
        if no_axles[h.start]:
            notes.append(f"{no_axles[h.start]} lorries without an axle number are in column 19 (Others).")
        if watched[h.start] < 3600 - tol:
            notes.append(f"Only {round(watched[h.start] / 60)} of 60 minutes were recorded.")
        h.note = "Note: " + " ".join(notes) if notes else ""
    return out


def header(survey: Survey, day: Optional[SurveyDay] = None) -> Header:
    a, b = survey.direction_from or "Origin", survey.direction_to or "Destination"
    return Header(survey.project_name, survey.location or survey.name, survey.chainage, f"{a} to {b}", f"{b} to {a}", day.weather if day else "")


def day_sheet(db: Session, day: SurveyDay, cfg: Optional[Dict[str, Any]] = None) -> DaySheet:
    cfg = cfg or load_config()
    hours = hours_of_day(db, day, cfg)
    tol = float(cfg.get("survey", {}).get("clock_tolerance_seconds", 120))
    n = sum(int(m[1]) for h in hours if (m := re.search(r"(\d+) lorries without", h.note)))
    notes = [f"{n} lorries without an axle number are in column 19 (Others)."] if n else []
    watched: Dict[int, float] = defaultdict(float)
    for h in hours:
        watched[h.start.hour] += h.watched
    short = [f"{k:02d}:00-{(k + 1) % 24:02d}:00 ({round(s / 60)} of 60 minutes)" for k, s in sorted(watched.items()) if s < 3600 - tol]
    if short:
        notes.append("Only a part was recorded: " + ", ".join(short[:6]) + (f" and {len(short) - 6} more hours" if len(short) > 6 else "") + ".")
    starts = db.execute(select(SurveyVideo.start_iso).where(SurveyVideo.day_id == day.id, SurveyVideo.status == "DONE", SurveyVideo.start_iso.is_not(None))).scalars().all()
    return DaySheet(day.day_no, hours, "Note: " + " ".join(notes) if notes else "", date_of(starts))


def date_of(starts: List[str]) -> Optional[date]:
    """The date of a day folder. A first video that starts some minutes before midnight belongs to the new day."""
    return (datetime.fromisoformat(min(starts)) + timedelta(minutes=30)).date() if starts else None


# ---- choosing pictures to check --------------------------------------------------------------------
def _reason(e: VehicleEvent, min_doubt: float) -> Optional[Tuple[str, float]]:
    doubt = 1.0 - (e.confidence or 0.0)
    if e.axle_status == "Unverified":
        return "axles", 1.0 + doubt
    if e.is_uturn:
        return "uturn", 0.7 + doubt * 0.3
    return ("type", doubt) if doubt >= min_doubt else None


def choose(found: Dict[str, List[Tuple[float, int]]], most: int, share: Dict[str, float]) -> List[int]:
    """The `most` events worth checking: first each kind up to its share, then the best of what is left."""
    picked: List[int] = []
    rest: List[Tuple[float, int]] = []
    for kind, rows in found.items():
        rows = sorted(rows, key=lambda r: (-r[0], r[1]))
        n = min(len(rows), int(round(most * share.get(kind, 1.0))))
        picked += [i for _, i in rows[:n]]
        rest += rows[n:]
    picked = picked[:most]
    rest.sort(key=lambda r: (-r[0], r[1]))
    return picked + [i for _, i in rest[:most - len(picked)]]


def select_reviews(db: Session, day: SurveyDay, cfg: Optional[Dict[str, Any]] = None, extra: int = 0) -> Dict[str, Any]:
    """Pick at most `reviews_per_day` pictures for the whole day. Every other vehicle is accepted as it is."""
    c = (cfg or load_config()).get("survey", {})
    videos = db.execute(select(SurveyVideo.job_id, SurveyVideo.status).where(SurveyVideo.day_id == day.id, SurveyVideo.job_id.is_not(None))).all()
    jobs, every = [j for j, s in videos if s == "DONE"], [j for j, _ in videos]
    events = list(db.execute(select(VehicleEvent).where(VehicleEvent.job_id.in_(jobs))).scalars())
    by_id = {e.id: e for e in events}
    touched = {i for (i,) in db.execute(select(ManualReviewLog.event_id).where(ManualReviewLog.event_id.in_(select(VehicleEvent.id).where(VehicleEvent.job_id.in_(every)))))}  # also in videos left out later: they were work too
    old = [i for i in (day.review_json or {}).get("ids", []) if i in by_id]
    done = [i for i in old if i in touched]  # already checked ones stay in the list
    done += sorted(i for i in touched if i in by_id and i not in set(done))
    new = max(0, int(c.get("reviews_per_day", 40)) - len(touched))
    if extra:
        done, new = old, extra
    have, found, kinds = set(done), defaultdict(list), Counter()
    for e in events:
        if e.id in have:
            continue
        why = _reason(e, float(c.get("min_doubt", 0.35)))
        if why is None or e.review_state == "REJECTED" or e.id in touched:
            continue
        kinds[why[0]] += 1
        if e.snapshot_path and Path(e.snapshot_path).exists():
            found[why[0]].append((why[1], e.id))
    share = {"axles": float(c.get("axle_share", 0.5)), "uturn": float(c.get("uturn_share", 0.15)), "type": 1.0}
    ordered = {k: found[k] for k in ("axles", "uturn", "type") if found.get(k)}
    ids = done + choose(ordered, new, share)
    chosen = set(ids)
    for e in events:
        if e.id not in touched:
            e.review_state = "REVIEW_REQUIRED" if e.id in chosen else "CONFIRMED"
    picked = len(ids) - len(done)
    day.review_json = {"ids": ids, "unchecked": sum(kinds.values()) - picked, "more": sum(map(len, found.values())) - picked, "kinds": dict(kinds), "vehicles": sum(e.review_state != "REJECTED" for e in events)}
    db.commit()
    return day.review_json


def review_counts(db: Session, day: SurveyDay) -> Dict[str, int]:
    ids = (day.review_json or {}).get("ids", [])
    left = db.execute(select(func.count(VehicleEvent.id)).where(VehicleEvent.id.in_(ids), VehicleEvent.review_state == "REVIEW_REQUIRED")).scalar() or 0 if ids else 0
    return {"total": len(ids), "left": left}


# ---- the queue -------------------------------------------------------------------------------------
def _fit_layout(layout: Dict[str, Any], path: str) -> Dict[str, Any]:
    """Scale lines to a video with another picture size (main and sub stream of the same camera)."""
    cap = cv2.VideoCapture(path)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    fx, fy = w / layout["width"] if w > 0 else 1.0, h / layout["height"] if h > 0 else 1.0
    if fx == 1.0 and fy == 1.0:
        return layout
    pt = lambda p: [p[0] * fx, p[1] * fy]  # noqa: E731
    roi = layout.get("ocr_roi")
    return {**layout, "width": w, "height": h, "counting_lines": [[pt(a), pt(b)] for a, b in layout["counting_lines"]],
            "road_zone": [pt(p) for p in layout["road_zone"]] if layout.get("road_zone") else None,
            "ocr_roi": [int(roi[0] * fx), int(roi[1] * fy), int(roi[2] * fx), int(roi[3] * fy)] if roi else None}


def simple_error(text: str) -> str:
    """What the user reads when a video fails. The full text stays with the run and in the log."""
    low = text.lower()
    if "disk space" in low or "no space" in low:
        return "The disk is full. Free some space, then try again."
    if "cuda" in low or "out of memory" in low:
        return "The graphics card had a problem. Try again."
    return "This video could not be opened. It may be damaged, or this computer cannot read this type of file."


class DayRunner:
    """One background worker: there is one graphics card, so videos are counted one at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._again = False
        self._errors: Counter = Counter()

    def kick(self) -> None:
        with self._lock:
            self._again = True
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="survey-days", daemon=True)
                self._thread.start()

    def recover(self) -> None:
        """After the app was closed in the middle of a day: go on where it stopped."""
        with SessionLocal() as db:
            for v in db.execute(select(SurveyVideo).where(SurveyVideo.status == "RUNNING")).scalars():
                v.status = "WAITING"
                job = db.get(ProcessingJob, v.job_id) if v.job_id else None
                if job and job.status == "RUNNING":
                    job.status, job.message = "PAUSED", "The app was closed. It goes on from here."
            db.commit()
            if db.execute(select(SurveyDay.id).where(SurveyDay.status == "RUNNING")).first():
                self.kick()

    def _after_error(self, video_id: Optional[int], exc: Exception) -> None:
        """Something outside the counting went wrong (disk, database): try again, and after three times go on with the next video."""
        time.sleep(5)
        self._errors[video_id] += 1
        try:
            with SessionLocal() as db:
                for v in db.execute(select(SurveyVideo).where(SurveyVideo.status == "RUNNING")).scalars():
                    v.status = "WAITING"
                v = db.get(SurveyVideo, video_id) if video_id else None
                if v and v.status == "WAITING" and self._errors[video_id] >= 3:
                    v.status, v.message = "FAILED", simple_error(str(exc))
                    self._errors.pop(video_id)
                db.commit()
        except Exception:
            logger.exception("Day queue could not be put right")

    @staticmethod
    def _keep_awake(on: bool) -> None:
        """Windows must not go to sleep in the middle of a day. The screen may still switch off."""
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)

    def _loop(self) -> None:
        pipe = None
        while True:
            found = None
            with self._lock:
                self._again = False
            try:
                with SessionLocal() as db:
                    found = self._next(db)
                if found:
                    self._keep_awake(True)
                    pipe = self._count(found, pipe)
                    continue
            except Exception as exc:
                logger.exception("Day queue error")
                self._after_error(found, exc)
                if self._errors[found] < 10:  # not for ever, when even the database cannot be read
                    continue
                self._errors.clear()
            with self._lock:
                if not self._again:
                    self._thread, pipe = None, None
                    self._keep_awake(False)
                    torch.cuda.empty_cache()
                    return

    @staticmethod
    def _next(db: Session) -> Optional[int]:
        """Id of the next video to count. Finishes days that have no video left."""
        for day in db.execute(select(SurveyDay).where(SurveyDay.status == "RUNNING").order_by(SurveyDay.started_at, SurveyDay.id)).scalars().all():
            waiting = db.execute(select(SurveyVideo).where(SurveyVideo.day_id == day.id, SurveyVideo.status == "WAITING").order_by(SurveyVideo.id)).scalars().all()
            if waiting:
                return min(waiting, key=lambda v: (v.start_iso is None, v.start_iso or "", v.id)).id
            select_reviews(db, day)
            day.status, day.finished_at = "REVIEW", datetime.utcnow()
            db.commit()
        return None

    def _count(self, video_id: int, pipe: Any) -> Any:
        from backend.app.api import v1  # the single-video code; imported late because it imports this module's tables too
        while True:  # a single uploaded video is being counted: wait for it
            with SessionLocal() as db:
                mine = {j for (j,) in db.execute(select(SurveyVideo.job_id).where(SurveyVideo.job_id.is_not(None)))}
            if not [j for j in list(v1.CANCEL_FLAGS_V1) if j not in mine]:
                break
            time.sleep(2)
        cfg = load_config()
        with SessionLocal() as db:
            v = db.get(SurveyVideo, video_id)
            day = db.get(SurveyDay, v.day_id) if v else None
            if not v or v.status != "WAITING" or day.status != "RUNNING":
                return pipe
            survey = db.get(Survey, day.survey_id)
            if not Path(v.source_path).is_file():
                v.status, v.message = "FAILED", "The file was not found. Is the disk connected?"
                db.commit()
                return pipe
            resume = self._checkpoint(cfg, v)
            if v.job_id and resume is None:
                v1.purge_run_by_id(db, v.job_id, cfg)
                v.job_id = None
            if v.job_id is None:
                cam = db.execute(select(Camera)).scalars().first()
                rec = VideoRecord(camera_id=cam.id if cam else None, filename=v.filename, source_path=v.source_path,
                                  file_size_bytes=min(v.size_bytes, 2 ** 62), recorded_start_iso=v.start_iso)
                db.add(rec)
                db.flush()
                v.job_id = f"run_{uuid.uuid4().hex[:10]}"
                db.add(ProcessingJob(id=v.job_id, video_id=rec.id, camera_id=rec.camera_id, status="RUNNING", visibility_mode="auto"))
            job = db.get(ProcessingJob, v.job_id)
            if job is not None:
                job.status, job.message, job.error_message, job.finished_at = "RUNNING", "Opening the video...", None, None
            v1.CANCEL_FLAGS_V1[v.job_id] = threading.Event()
            v.status, v.message = "RUNNING", ""
            layout, approval = day.layout_json, None
            if not layout and not resume:  # first video of the day: show the road and the lines once
                layout = survey.layout_json
                approval = LineApproval(float(cfg.get("automation", {}).get("approval_timeout_seconds", 60)))
                v1.LINE_APPROVALS_V1[v.job_id] = approval
            elif resume and resume.get("layout"):
                layout = resume["layout"]
            meta = {"project_name": survey.project_name, "location": survey.location, "chainage": survey.chainage,
                    "direction_from": survey.direction_from, "direction_to": survey.direction_to}
            try:
                db.commit()
            except Exception:
                v1.CANCEL_FLAGS_V1.pop(v.job_id, None)
                v1.LINE_APPROVALS_V1.pop(v.job_id, None)
                raise
            job_id, path, start = v.job_id, v.source_path, datetime.fromisoformat(v.start_iso) if v.start_iso else None
            db.refresh(day)
            if day.status != "RUNNING":  # paused in this very moment
                v1.CANCEL_FLAGS_V1[job_id].set()
        try:
            layout = _fit_layout(layout, path) if layout else None
            if pipe is None:
                pipe = v1.TrafficCountingPipeline({**cfg, "video": {**cfg.get("video", {}), "save_annotated_video": False}})
            got = v1.run_job(job_id, survey_meta={k: x for k, x in meta.items() if x}, start_dt=start, approval=approval, pipe=pipe,
                             layout=layout, resume=resume, can_continue=True)
        except Exception as exc:  # models could not be loaded
            logger.exception("Video %s failed", path)
            got = {"status": "failed", "result": {}, "error": str(exc)}
            v1.CANCEL_FLAGS_V1.pop(job_id, None)
            v1.LINE_APPROVALS_V1.pop(job_id, None)
        self._save(video_id, job_id, got)
        if got["status"] == "failed" or (pipe is not None and torch.cuda.is_available() and pipe.detector.device_str == "cpu"):
            pipe = None  # load the models again: after an error, or when the graphics card was full for a moment
            torch.cuda.empty_cache()
        return pipe

    @staticmethod
    def _checkpoint(cfg: Dict[str, Any], v: SurveyVideo) -> Optional[Dict[str, Any]]:
        p = resolve_path(cfg, "checkpoints_dir") / f"{v.job_id}.json"
        if not v.job_id or not p.exists():
            return None
        try:
            ck = json.loads(p.read_text(encoding="utf-8"))
            return ck if ck.get("video_paths") == [v.source_path] and ck.get("layout") else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _use_clock(v: SurveyVideo, res: Dict[str, Any]) -> None:
        """Every vehicle goes to the hour that the clock in the picture showed."""
        try:
            readings = json.loads(Path(res["state_file"]).read_text(encoding="utf-8")).get("all_ocr_log", [])
        except (KeyError, OSError, ValueError):
            return
        start, jumps, followed = follow_clock(readings, datetime.fromisoformat(v.start_iso) if v.start_iso else None)
        v.clock_json = jumps or None
        if start and v.time_source != "user" and (not v.start_iso or abs((start - datetime.fromisoformat(v.start_iso)).total_seconds()) > 5):
            v.start_iso, v.time_source = start.isoformat(timespec="seconds"), "clock"
        if not followed and not v.message:
            v.message = "The clock in the picture does not fit this time. Please check the time."

    @staticmethod
    def _save(video_id: int, job_id: str, got: Dict[str, Any]) -> None:
        res = got["result"]
        with SessionLocal() as db:
            v = db.get(SurveyVideo, video_id)
            if not v:
                return
            day = db.get(SurveyDay, v.day_id)
            survey = db.get(Survey, day.survey_id)
            if got["status"] == "paused":
                v.status, v.message = "WAITING", "Paused"
            elif got["status"] == "failed":
                v.status, v.message = "FAILED", simple_error(got["error"])
            else:
                v.status, v.duration_sec = "DONE", float(res.get("video_seconds") or 0.0)
                v.message = "" if res.get("run_status") == "Complete" else "Only a part of this video could be read."
                if v.message and not Path(v.source_path).is_file():
                    v.status, v.message = "FAILED", "The file was gone before the end. Is the disk connected?"
                if not v.start_iso and res.get("video_start_iso"):
                    v.start_iso, v.time_source = res["video_start_iso"][:19], "clock"
                DayRunner._use_clock(v, res)
            layout = res.get("layout") or {}
            # Paused while the lines were on the screen: nobody has agreed to them yet, so they are shown again
            if layout.get("counting_lines") and not day.layout_json and (got["status"] != "paused" or layout.get("approved")):
                day.layout_json = layout
                if layout.get("approved"):
                    survey.layout_json = layout
            job = db.get(ProcessingJob, job_id)
            if job and not survey.direction_from and not survey.direction_to and job.direction_from not in ("", "Origin"):
                survey.direction_from, survey.direction_to = job.direction_from, job.direction_to  # read from the picture
            db.commit()


RUNNER = DayRunner()
