"""Survey days: one folder per day, counted in the background, a few pictures to check, two Excel files."""
from __future__ import annotations

from datetime import datetime, timedelta
import io
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from backend.app.api import v1
from backend.app.database.models import ManualReviewLog, ProcessingJob, Survey, SurveyDay, SurveyVideo, VehicleEvent
from backend.app.database.session import get_db
from backend.config_loader import load_config, resolve_path
from backend.survey_days import RUNNER, _reason, ask_for_folder, clock_at, clock_parts, date_of, day_sheet, header, hours_of_day, review_counts, scan_folder, select_reviews
from backend.survey_workbooks import TemplateError, build_daily, build_hourly

router = APIRouter(prefix="/api/cctv-traffic/v1", tags=["survey-days"])
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
STEP = 20  # "show more pictures"


class SurveyIn(BaseModel):
    name: Optional[str] = None
    project_name: Optional[str] = None
    location: Optional[str] = None
    chainage: Optional[str] = None
    direction_from: Optional[str] = None
    direction_to: Optional[str] = None


class DayIn(BaseModel):
    day_no: int
    folder: str


class DayEdit(BaseModel):
    weather: str


class VideoEdit(BaseModel):
    action: str                       # "time", "skip", "use" or "retry"
    start_iso: Optional[str] = None
    following: bool = False           # also give the videos after it the next hours


def _get(db: Session, model: Any, key: int, what: str) -> Any:
    row = db.get(model, key)
    if not row:
        raise HTTPException(status_code=404, detail=f"This {what} no longer exists.")
    return row


def _videos(db: Session, day_id: int) -> List[SurveyVideo]:
    rows = db.execute(select(SurveyVideo).where(SurveyVideo.day_id == day_id)).scalars().all()
    return sorted(rows, key=lambda v: (v.start_iso is None, v.start_iso or "", v.id))


def _vehicles(db: Session, jobs: List[str]) -> Dict[str, Dict[str, int]]:
    if not jobs:
        return {}
    fwd = func.sum(case((VehicleEvent.direction != "reverse", 1), else_=0))
    q = (select(VehicleEvent.job_id, func.count(VehicleEvent.id), fwd)
         .where(VehicleEvent.job_id.in_(jobs), VehicleEvent.review_state != "REJECTED").group_by(VehicleEvent.job_id))
    return {j: {"total": n, "forward": int(f or 0), "reverse": n - int(f or 0)} for j, n, f in db.execute(q)}


def _problems(videos: List[SurveyVideo]) -> List[str]:
    out = []
    used = [v for v in videos if v.status != "SKIPPED"]
    failed = sum(v.status == "FAILED" for v in used)
    if failed:
        out.append(f"{failed} video(s) could not be read, so their hours are missing in the Excel files. Check the disk and click Try again in the list.")
    unknown = [v for v in used if not v.start_iso and v.status in ("DONE", "FAILED")]
    if unknown:
        out.append(f"{len(unknown)} video(s) have no time, so they are not in the Excel files. Choose their start time in the list.")
    timed = sorted(((t, b - a, v) for v in used if v.status != "FAILED" for a, b, t in clock_parts(v)), key=lambda t: t[0])
    for (a, sec, va), (b, _, vb) in zip(timed, timed[1:]):
        end = a + timedelta(seconds=sec) if sec else a + timedelta(minutes=1)
        if va is not vb and b < end - timedelta(seconds=120):
            out.append(f"{va.filename} and {vb.filename} cover the same time, so those vehicles are counted twice. Leave one of them out.")
    if timed and timed[-1][0] - timed[0][0] >= timedelta(hours=24):
        out.append("These videos cover more than 24 hours, so one hour of the day is there twice. Leave the extra video out.")
    return out


def _breaks(v: SurveyVideo) -> List[List[str]]:
    """Times without a recording inside one file, for example a power break."""
    parts = clock_parts(v)
    out = [(t0 + timedelta(seconds=b - a), t1) for (a, b, t0), (_, _, t1) in zip(parts, parts[1:])]
    return [[x.isoformat(timespec="seconds"), y.isoformat(timespec="seconds")] for x, y in out if (y - x).total_seconds() >= 20]


def _eta(db: Session, videos: List[SurveyVideo], now_pct: float) -> Optional[int]:
    """Seconds left, from the speed measured on this day's finished videos."""
    done = [v for v in videos if v.status == "DONE" and v.job_id and v.duration_sec]  # by size: after power breaks some files are short
    spent = sum(j.processing_seconds or 0.0 for j in (db.get(ProcessingJob, v.job_id) for v in done) if j)
    if not done or not spent:
        return None
    left = sum(v.size_bytes for v in videos if v.status == "WAITING") + sum(v.size_bytes * (1 - now_pct / 100) for v in videos if v.status == "RUNNING")
    return int(spent / max(1, sum(v.size_bytes for v in done)) * left)


def _day(db: Session, day: SurveyDay, full: bool = False) -> Dict[str, Any]:
    videos = _videos(db, day.id)
    used = [v for v in videos if v.status != "SKIPPED"]
    n = _vehicles(db, [v.job_id for v in videos if v.job_id and v.status == "DONE"])
    running = next((v for v in videos if v.status == "RUNNING"), None)
    job = db.get(ProcessingJob, running.job_id) if running and running.job_id else None
    pct = float(job.progress_pct or 0.0) if job else 0.0
    ready = sum(v.size_bytes for v in used if v.status in ("DONE", "FAILED")) + (running.size_bytes * pct / 100 if running else 0)
    review = review_counts(db, day)
    status = "DONE" if day.status == "REVIEW" and not review["left"] else day.status
    if day.status == "PAUSED" and running:
        status = "PAUSING"
    starts = [v.start_iso for v in used if v.start_iso]
    out = {
        "id": day.id, "survey_id": day.survey_id, "day_no": day.day_no, "folder": day.folder, "weather": day.weather, "status": status,
        "date": date_of(starts).isoformat() if starts else None, "videos_total": len(used), "videos_done": sum(v.status == "DONE" for v in used),
        "videos_failed": sum(v.status == "FAILED" for v in used),
        "progress_pct": round(100.0 * ready / max(1, sum(v.size_bytes for v in used)), 1),
        "vehicles": sum(c["total"] for c in n.values()), "forward": sum(c["forward"] for c in n.values()), "reverse": sum(c["reverse"] for c in n.values()),
        "review": review, "running_job": running.job_id if running else None,
        "needs_lines": bool(running and (a := v1.LINE_APPROVALS_V1.get(running.job_id or "")) and a.view()["waiting"]),
        "eta_seconds": _eta(db, used, pct) if day.status == "RUNNING" else None,
        "waiting_for_day": None,
    }
    if day.status == "RUNNING" and not running:  # there is one graphics card: another day may be first in line
        out["waiting_for_day"] = db.execute(select(SurveyDay.day_no).join(SurveyVideo, SurveyVideo.day_id == SurveyDay.id)
                                            .where(SurveyVideo.status == "RUNNING", SurveyDay.id != day.id)).scalars().first()
    if full:
        info = day.review_json or {}
        out["auto_accepted"] = int(info.get("unchecked", 0))
        out["problems"] = _problems(videos)
        out["videos"] = [{
            "id": v.id, "filename": v.filename, "size_mb": round(v.size_bytes / 1024 ** 2, 1), "start_iso": v.start_iso, "time_source": v.time_source,
            "end_iso": clock_at(v, v.duration_sec).isoformat(timespec="seconds") if v.start_iso and v.duration_sec else None,
            "breaks": _breaks(v), "duration_sec": v.duration_sec, "status": v.status, "message": v.message, "job_id": v.job_id,
            "progress_pct": pct if v is running else (100.0 if v.status == "DONE" else 0.0), **(n.get(v.job_id or "") or {"total": 0, "forward": 0, "reverse": 0}),
        } for v in videos]
    return out


def _survey(db: Session, s: Survey) -> Dict[str, Any]:
    days = db.execute(select(SurveyDay).where(SurveyDay.survey_id == s.id).order_by(SurveyDay.day_no)).scalars().all()
    return {"id": s.id, "name": s.name, "project_name": s.project_name, "location": s.location, "chainage": s.chainage,
            "direction_from": s.direction_from, "direction_to": s.direction_to, "days_planned": max([s.days_planned, *(d.day_no for d in days)]),
            "days": [_day(db, d) for d in days]}


@router.get("/surveys")
def list_surveys(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    return [{"id": s.id, "name": s.name} for s in db.execute(select(Survey).order_by(Survey.id.desc())).scalars()]


@router.post("/surveys")
def create_survey(body: SurveyIn, db: Session = Depends(get_db)) -> Dict[str, Any]:
    values = {k: str(v).strip() for k, v in body.model_dump(exclude_none=True).items()}
    values["name"] = values.get("name") or values.get("location") or f"Survey {(db.execute(select(func.count(Survey.id))).scalar() or 0) + 1}"
    values.setdefault("project_name", str(load_config().get("survey_metadata", {}).get("project_name", "")))
    s = Survey(**values)
    db.add(s)
    db.commit()
    return _survey(db, s)


@router.get("/surveys/{survey_id}")
def get_survey(survey_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return _survey(db, _get(db, Survey, survey_id, "survey"))


@router.patch("/surveys/{survey_id}")
def edit_survey(survey_id: int, body: SurveyIn, db: Session = Depends(get_db)) -> Dict[str, Any]:
    s = _get(db, Survey, survey_id, "survey")
    for k, v in body.model_dump(exclude_none=True).items():
        if k != "name" or v.strip():
            setattr(s, k, v.strip())
    db.commit()
    return _survey(db, s)


def _remove_day(db: Session, day: SurveyDay) -> None:
    videos = _videos(db, day.id)
    if any(v.status == "RUNNING" for v in videos):
        raise HTTPException(status_code=409, detail="Pause this day first, then delete it.")
    cfg = load_config()
    jobs = [v.job_id for v in videos if v.job_id]
    for v in videos:
        db.delete(v)
    db.flush()
    db.delete(day)
    db.commit()
    for j in jobs:  # counts and pictures; the videos in the user's folder are not touched
        v1.purge_run_by_id(db, j, cfg)


@router.delete("/surveys/{survey_id}")
def delete_survey(survey_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    s = _get(db, Survey, survey_id, "survey")
    days = db.execute(select(SurveyDay).where(SurveyDay.survey_id == s.id)).scalars().all()
    if db.execute(select(SurveyVideo.id).where(SurveyVideo.day_id.in_([d.id for d in days]), SurveyVideo.status == "RUNNING")).first():
        raise HTTPException(status_code=409, detail="A day of this survey is being counted. Pause it first.")
    for d in days:
        _remove_day(db, d)
    db.delete(s)
    db.commit()
    return {"deleted": survey_id}


@router.post("/pick-folder")
def pick_folder() -> Dict[str, Optional[str]]:
    try:
        return {"folder": ask_for_folder()}
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/surveys/{survey_id}/days")
def add_day(survey_id: int, body: DayIn, db: Session = Depends(get_db)) -> Dict[str, Any]:
    s = _get(db, Survey, survey_id, "survey")
    if not 1 <= body.day_no <= 31:
        raise HTTPException(status_code=422, detail="The day number must be between 1 and 31.")
    if db.execute(select(SurveyDay.id).where(SurveyDay.survey_id == s.id, SurveyDay.day_no == body.day_no)).first():
        raise HTTPException(status_code=409, detail=f"Day {body.day_no} already has a folder. Delete that day first to choose another one.")
    try:
        videos, remarks = scan_folder(body.folder)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    other = db.execute(select(SurveyDay.day_no).join(SurveyVideo, SurveyVideo.day_id == SurveyDay.id).where(
        SurveyDay.survey_id == s.id, SurveyVideo.source_path.in_([v["path"] for v in videos]))).scalars().first()
    if other:
        raise HTTPException(status_code=409, detail=f"These videos are already in Day {other}.")
    day = SurveyDay(survey_id=s.id, day_no=body.day_no, folder=str(Path(body.folder.strip().strip('"'))))
    db.add(day)
    db.flush()
    for v in videos:
        db.add(SurveyVideo(day_id=day.id, filename=v["name"], source_path=v["path"], size_bytes=v["size"],
                           start_iso=v["start"].isoformat() if v["start"] else None, time_source="name" if v["start"] else ""))
    db.commit()
    return {**_day(db, day, full=True), "remarks": remarks}


@router.get("/days/{day_id}")
def get_day(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return _day(db, _get(db, SurveyDay, day_id, "day"), full=True)


@router.patch("/days/{day_id}")
def edit_day(day_id: int, body: DayEdit, db: Session = Depends(get_db)) -> Dict[str, Any]:
    day = _get(db, SurveyDay, day_id, "day")
    day.weather = body.weather.strip()[:40]
    db.commit()
    return _day(db, day, full=True)


@router.delete("/days/{day_id}")
def delete_day(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    _remove_day(db, _get(db, SurveyDay, day_id, "day"))
    return {"deleted": day_id}


@router.post("/days/{day_id}/start")
def start_day(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    day = _get(db, SurveyDay, day_id, "day")
    if day.status == "REVIEW" and not any(v.status == "WAITING" for v in _videos(db, day.id)):
        raise HTTPException(status_code=409, detail="All videos of this day are already counted.")
    day.status, day.started_at = "RUNNING", day.started_at or datetime.utcnow()
    db.commit()
    RUNNER.kick()
    return _day(db, day, full=True)


@router.post("/days/{day_id}/pause")
def pause_day(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    day = _get(db, SurveyDay, day_id, "day")
    if day.status != "RUNNING":
        raise HTTPException(status_code=409, detail="This day is not being counted now.")
    day.status = "PAUSED"
    db.commit()
    for v in _videos(db, day.id):
        db.refresh(v)
        if v.status == "RUNNING" and v.job_id in v1.CANCEL_FLAGS_V1:
            v1.CANCEL_FLAGS_V1[v.job_id].set()
    return _day(db, day, full=True)


@router.patch("/day-videos/{video_id}")
def edit_day_video(video_id: int, body: VideoEdit, db: Session = Depends(get_db)) -> Dict[str, Any]:
    v = _get(db, SurveyVideo, video_id, "video")
    day = db.get(SurveyDay, v.day_id)
    if v.status == "RUNNING":
        raise HTTPException(status_code=409, detail="This video is being counted now. Pause the day first.")
    if body.action == "time":
        try:
            start = datetime.fromisoformat(str(body.start_iso)).replace(tzinfo=None)
        except ValueError:
            raise HTTPException(status_code=422, detail="Choose a date and a time.")
        rows = _videos(db, day.id)
        for k, other in enumerate(rows[rows.index(v):] if body.following else [v]):
            if k == 0 or (not other.start_iso and other.status != "RUNNING"):
                other.start_iso, other.time_source = (start + timedelta(hours=k)).isoformat(timespec="seconds"), "user"
    elif body.action == "skip":
        v.status = "SKIPPED"
    elif body.action == "use" and v.status == "SKIPPED":
        v.status = "DONE" if v.duration_sec and v.job_id else "WAITING"
    elif body.action == "retry" and (v.status == "FAILED" or (v.status == "DONE" and v.message)):  # also when only a part was read
        ckpt = resolve_path(load_config(), "checkpoints_dir") / f"{v.job_id}.json"
        ckpt.unlink(missing_ok=True)  # from the beginning: the saved point may be what went wrong
        v.status, v.message, v.duration_sec = "WAITING", "", 0.0
    else:
        raise HTTPException(status_code=409, detail="That is not possible for this video now.")
    db.commit()
    now = [x.status for x in _videos(db, day.id)]
    waiting = "WAITING" in now
    if (day.status == "REVIEW" and waiting) or (day.status == "PAUSED" and not waiting and "RUNNING" not in now):  # count the new one / finish the day
        day.status = "RUNNING"
        db.commit()
        RUNNER.kick()
    elif day.status == "REVIEW" and body.action in ("skip", "use"):
        select_reviews(db, day)
    return _day(db, day, full=True)


# ---- checking pictures -----------------------------------------------------------------------------
@router.get("/days/{day_id}/reviews")
def day_reviews(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    day = _get(db, SurveyDay, day_id, "day")
    ids = (day.review_json or {}).get("ids", [])
    rows = {e.id: e for e in db.execute(select(VehicleEvent).where(VehicleEvent.id.in_(ids))).scalars()} if ids else {}
    videos = {v.job_id: v for v in _videos(db, day.id) if v.job_id}
    need = float(load_config().get("survey", {}).get("min_doubt", 0.35))
    was = {}  # the reason belongs to the app's own answer, before a person changed it
    for log in db.execute(select(ManualReviewLog).where(ManualReviewLog.event_id.in_(ids)).order_by(ManualReviewLog.id)).scalars() if ids else []:
        was.setdefault((log.event_id, log.field_changed), log.old_value)
    items = []
    for i in ids:
        e = rows.get(i)
        if not e:
            continue
        at = clock_at(videos[e.job_id], e.elapsed_sec or 0.0) if e.job_id in videos else None
        first = was.get((i, "vehicle_category"), e.vehicle_category)
        why = "axles" if first == "Lorry" else (_reason(e, need) or ("type", 0))[0]
        items.append({**v1._event_to_dict(e), "side_pictures": len(v1._side_views(e)), "why": why, "app_category": first,
                      "time": at.isoformat(timespec="seconds") if at else None, "checked": e.review_state != "REVIEW_REQUIRED"})
    return {"items": items, "left": sum(not x["checked"] for x in items), "can_show_more": int((day.review_json or {}).get("more", 0)) > 0}


@router.post("/days/{day_id}/accept-rest")
def accept_rest(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The user does not want to check more pictures: keep the app's answer for the rest."""
    day = _get(db, SurveyDay, day_id, "day")
    ids = (day.review_json or {}).get("ids", [])
    for e in db.execute(select(VehicleEvent).where(VehicleEvent.id.in_(ids), VehicleEvent.review_state == "REVIEW_REQUIRED")).scalars():
        db.add(ManualReviewLog(event_id=e.id, reviewer="operator", field_changed="review_state", old_value=e.review_state, new_value="CONFIRMED", reason="Accepted together"))
        e.review_state = "CONFIRMED"
    db.commit()
    return _day(db, day, full=True)


@router.post("/days/{day_id}/more-reviews")
def more_reviews(day_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    day = _get(db, SurveyDay, day_id, "day")
    if day.status != "REVIEW":
        raise HTTPException(status_code=409, detail="Wait until the whole day is counted.")
    select_reviews(db, day, extra=STEP)
    return day_reviews(day_id, db)


# ---- Excel -----------------------------------------------------------------------------------------
def _file(data: bytes, name: str) -> StreamingResponse:
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name).strip()
    return StreamingResponse(io.BytesIO(data), media_type=XLSX, headers={
        "Content-Disposition": f"attachment; filename=\"{safe.encode('ascii', 'ignore').decode() or 'report.xlsx'}\"; filename*=UTF-8''{quote(safe)}",
        "Cache-Control": "no-store"})


def _nothing(db: Session, days: Any) -> HTTPException:
    counted = db.execute(select(SurveyVideo.id).where(SurveyVideo.day_id.in_(days), SurveyVideo.status == "DONE")).first()
    return HTTPException(status_code=409, detail="The finished videos have no time yet. Choose their start time in the list." if counted else "No hour is finished yet.")


def _build(fn: Any, template: str, *args: Any) -> bytes:
    try:
        return fn(resolve_path(load_config(), template), *args)
    except TemplateError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/days/{day_id}/hourly.xlsx")
def day_hourly(day_id: int, db: Session = Depends(get_db)) -> StreamingResponse:
    day = _get(db, SurveyDay, day_id, "day")
    s, hours = db.get(Survey, day.survey_id), hours_of_day(db, day)
    if not hours:
        raise _nothing(db, [day.id])
    return _file(_build(build_hourly, "survey_template", hours, header(s, day)), f"Hourly Data - {s.name} - Day {day.day_no}.xlsx")


@router.get("/surveys/{survey_id}/hourly.xlsx")
def survey_hourly(survey_id: int, db: Session = Depends(get_db)) -> StreamingResponse:
    """All days in one workbook, one sheet per hour: "Day 1 08-09", "Day 1 09-10" ..."""
    s = _get(db, Survey, survey_id, "survey")
    hours = []
    for d in db.execute(select(SurveyDay).where(SurveyDay.survey_id == s.id).order_by(SurveyDay.day_no)).scalars():
        for h in hours_of_day(db, d):
            h.title, h.weather = f"Day {d.day_no} {h.start:%H}-{h.start + timedelta(hours=1):%H}", d.weather
            hours.append(h)
    if not hours:
        raise _nothing(db, select(SurveyDay.id).where(SurveyDay.survey_id == s.id))
    return _file(_build(build_hourly, "survey_template", hours, header(s)), f"Hourly Data - {s.name} - all days.xlsx")


@router.get("/surveys/{survey_id}/daily.xlsx")
def survey_daily(survey_id: int, db: Session = Depends(get_db)) -> StreamingResponse:
    s = _get(db, Survey, survey_id, "survey")
    days = [day_sheet(db, d) for d in db.execute(select(SurveyDay).where(SurveyDay.survey_id == s.id).order_by(SurveyDay.day_no)).scalars()]
    days = [d for d in days if d.hours]
    if not days:
        raise _nothing(db, select(SurveyDay.id).where(SurveyDay.survey_id == s.id))
    return _file(_build(build_daily, "daily_template", days, header(s)), f"Daily Data - {s.name}.xlsx")
