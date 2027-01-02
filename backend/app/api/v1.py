"""Comprehensive /api/cctv-traffic/v1/ FastAPI router backed by SQLite (WAL) & real ML."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

import cv2
import psutil
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import (
    Camera, DatasetVersion, ManualReviewLog, ModelVersion, ProcessingError,
    ProcessingJob, Site, SurveyDay, SurveyVideo, TimestampCorrection, VehicleEvent, VideoRecord,
)
from backend.app.database.session import SessionLocal, get_db
from backend.config_loader import load_config, resolve_path
from backend.exporter import SURVEY_COL_ORDER
from backend.line_approval import LineApproval
from backend.pipeline import TrafficCountingPipeline, append_run_to_daily_sheet, apply_reviews_to_report, minute_counts, regenerate_report_with_start_time, swap_run_directions
from backend.video_utils import prepare_video_for_opencv
from ml.vehicle_detection.rfdetr_detector import check_rfdetr_large_feasibility

router = APIRouter(prefix="/api/cctv-traffic/v1", tags=["cctv-traffic-v1"])

LIVE_FRAMES_V1: Dict[str, bytes] = {}
LIVE_COUNTS_V1: Dict[str, Dict[str, Any]] = {}
CANCEL_FLAGS_V1: Dict[str, threading.Event] = {}
LINE_APPROVALS_V1: Dict[str, LineApproval] = {}
MANUAL_STOP_JOBS_V1: set[str] = set()


def purge_run_by_id(db: Session, job_id: str, cfg: Optional[Dict[str, Any]] = None) -> int:
    """Delete a non-running job's DB events, error rows, and output artifacts. Returns bytes freed."""
    cfg = cfg or load_config()
    freed = 0
    for key in ("reports_dir", "annotated_videos_dir", "checkpoints_dir"):
        d = resolve_path(cfg, key)
        if d.exists():
            for p in d.glob(f"{job_id}*"):
                if p.is_file():
                    freed += p.stat().st_size
                    p.unlink(missing_ok=True)
    snap_dir = resolve_path(cfg, "snapshots_dir") / job_id
    if snap_dir.exists() and snap_dir.is_dir():
        for f in snap_dir.rglob("*"):
            if f.is_file():
                freed += f.stat().st_size
        shutil.rmtree(snap_dir, ignore_errors=True)

    # Also unlink any explicit annotated video / report paths stored on the job row
    job = db.get(ProcessingJob, job_id)
    if job:
        for attr in ("excel_report_path", "annotated_video_path"):
            raw = getattr(job, attr, None)
            if raw:
                rp = Path(raw)
                if rp.is_file():
                    freed += rp.stat().st_size
                    rp.unlink(missing_ok=True)
        db.delete(job)
        db.commit()
    return freed


def purge_expired_runs(db: Session, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Enforce retention policy:
    - Manually stopped / cancelled runs: deleted same day (date < today or >= manual_stop_retention_hours).
    - Interrupted / partial / failed runs: deleted within interrupted_retention_days (default 10 days).
    - Complete and currently running jobs, and hours that belong to a survey day, are never deleted.
    """
    cfg = cfg or load_config()
    hyg = cfg.get("hygiene", {})
    interrupted_days = float(hyg.get("interrupted_retention_days", 10))
    manual_hours = float(hyg.get("manual_stop_retention_hours", 24))
    now = datetime.utcnow()

    in_survey = {v for (v,) in db.execute(select(SurveyVideo.job_id).where(SurveyVideo.job_id.is_not(None))).all()}
    jobs = [j for j in db.execute(select(ProcessingJob)).scalars().all() if j.id not in in_survey]  # a survey keeps its hours
    purged_ids: List[str] = []
    freed_total = 0
    for j in jobs:
        st = (j.status or "").upper()
        if st in ("RUNNING", "COMPLETE"):
            continue
        ts = j.finished_at or j.started_at
        if not ts:
            continue
        age_hours = (now - ts).total_seconds() / 3600.0
        is_manual = st in ("MANUALLY_STOPPED", "CANCELLED", "STOPPED_BY_USER")
        is_interrupted = any(tok in st for tok in ("PARTIAL", "INTERRUPT", "FAIL", "CORRUPT"))
        should_purge = (
            (is_manual and (ts.date() < now.date() or age_hours >= manual_hours))
            or (is_interrupted and age_hours >= interrupted_days * 24.0)
        )
        if should_purge:
            freed_total += purge_run_by_id(db, j.id, cfg)
            purged_ids.append(j.id)
    return {"purged_count": len(purged_ids), "purged_ids": purged_ids, "freed_mb": round(freed_total / (1024 ** 2), 2)}


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    direction_from: Optional[str] = None
    direction_to: Optional[str] = None
    direction_verified: Optional[bool] = None
    road_zone_json: Optional[list] = None
    counting_lines_json: Optional[list] = None
    ocr_roi_json: Optional[list] = None


class LineSetup(BaseModel):
    lines: list
    road_zone: list
    approve: bool = False


class ReviewUpdate(BaseModel):
    reviewer: str = "operator"
    vehicle_category: Optional[str] = None
    axle_count: Optional[int] = None
    direction: Optional[str] = None
    toll_exempt_status: Optional[str] = None
    review_state: str = "CONFIRMED"
    reason: str = ""


def _job_to_dict(j: ProcessingJob, counts_map: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    rep_dir = resolve_path(load_config(), "reports_dir")
    return {
        "id": j.id, "video_id": j.video_id, "camera_id": j.camera_id,
        "status": j.status, "visibility_mode": j.visibility_mode,
        "progress_pct": j.progress_pct, "message": j.message, "device": j.device,
        "processed_frames": j.processed_frames, "processing_seconds": j.processing_seconds,
        "processing_fps": j.processing_fps, "time_verified": j.time_verified, "time_source": j.time_source,
        "direction_from": j.direction_from, "direction_to": j.direction_to,
        "direction_swapped": j.direction_swapped,
        "excel_report_available": bool(j.excel_report_path and Path(j.excel_report_path).exists()),
        "annotated_video_available": bool(j.annotated_video_path and Path(j.annotated_video_path).exists()),
        "has_thumb_original": (rep_dir / f"{j.id}_thumb_original.jpg").exists(),
        "has_thumb_detected": (rep_dir / f"{j.id}_thumb_detected.jpg").exists(),
        "skipped_ranges": j.skipped_ranges_json or [], "error_message": j.error_message,
        "total_events": (counts_map or {}).get(j.id, 0),
        "started_at": j.started_at.isoformat() if j.started_at else None,
        "finished_at": j.finished_at.isoformat() if j.finished_at else None,
    }


def _vehicle_counts(db: Session) -> Dict[str, int]:
    """Vehicles per run, without the ones the user rejected."""
    q = select(VehicleEvent.job_id, func.count(VehicleEvent.id)).where(VehicleEvent.review_state != "REJECTED").group_by(VehicleEvent.job_id)
    return {jid: cnt for jid, cnt in db.execute(q).all()}


def _timeline(job: Optional[ProcessingJob], events: List[VehicleEvent], db: Session) -> Dict[str, Any]:
    """Vehicles per minute of the video, for the one-hour chart."""
    if not job:
        return {"start_iso": None, "done_minutes": 0, "minutes": []}
    minutes = minute_counts((e.elapsed_sec or 0.0, e.direction) for e in events)
    vr = db.get(VideoRecord, job.video_id) if job.video_id else None
    skip = max(1, int(load_config().get("video", {}).get("frame_skip", 1)))
    watched = (job.processed_frames or 0) * skip / max(float((vr.fps if vr else 0) or 25.0), 1.0) / 60.0
    if vr and vr.duration_sec and job.status == "COMPLETE":  # frame_skip may have changed since this run
        watched = vr.duration_sec / 60.0
    start = None
    if job.time_verified and events and events[0].crossed_timestamp_iso:
        start = (datetime.fromisoformat(events[0].crossed_timestamp_iso) - timedelta(seconds=events[0].elapsed_sec or 0.0)).replace(microsecond=0).isoformat()
    return {"start_iso": start, "done_minutes": round(max(watched, minutes[-1][0] + 1 if minutes else 0), 2), "minutes": minutes}


def _event_to_dict(e: VehicleEvent) -> Dict[str, Any]:
    return {
        "id": e.id, "job_id": e.job_id, "video_idx": e.video_idx, "video_name": e.video_name,
        "track_id": e.track_id, "raw_class": e.raw_class, "vehicle_category": e.vehicle_category,
        "axle_count": e.axle_count, "axle_status": e.axle_status, "axle_source": e.axle_source,
        "direction": e.direction, "is_uturn": e.is_uturn, "uturn_note": e.uturn_note,
        "toll_exempt_status": e.toll_exempt_status, "review_state": e.review_state,
        "confidence": e.confidence, "crossed_frame": e.crossed_frame, "elapsed_sec": e.elapsed_sec,
        "crossed_timestamp_iso": e.crossed_timestamp_iso, "interval_key": e.interval_key,
        "has_snapshot": bool(e.snapshot_path and Path(e.snapshot_path).exists()),
        "evidence_detail": e.evidence_detail,
    }


@router.get("/health")
def health(db: Session = Depends(get_db)) -> Dict[str, Any]:
    db.execute(select(func.count(Site.id))).scalar()
    return {"status": "ok", "database": "sqlite_wal_connected", "mode": "recorded_cctv_only"}


@router.get("/overview")
def overview(job_id: Optional[str] = Query(None), db: Session = Depends(get_db)) -> Dict[str, Any]:
    jobs = db.execute(select(ProcessingJob).order_by(ProcessingJob.started_at.desc())).scalars().all()
    active_job = next((j for j in jobs if j.id == job_id), jobs[0] if jobs else None)
    target_id = active_job.id if active_job else None

    q = select(VehicleEvent)
    if target_id:
        q = q.where(VehicleEvent.job_id == target_id)
    events = db.execute(q).scalars().all() if target_id else []

    by_state = Counter(e.review_state for e in events)
    events = [e for e in events if e.review_state != "REJECTED"]  # rejected ones are not vehicles; keep them out of every total
    by_dir = Counter(e.direction for e in events)
    by_cat = Counter(e.vehicle_category for e in events)
    by_axle = Counter(str(e.axle_count) if e.axle_count else e.axle_status for e in events if e.axle_status != "N/A")
    by_iv: Dict[str, Dict[str, int]] = defaultdict(lambda: {"forward": 0, "reverse": 0, "total": 0})
    for e in events:
        k = (e.interval_key or "unknown")[:16].replace("T", " ")
        by_iv[k][e.direction if e.direction in ("forward", "reverse") else "forward"] += 1
        by_iv[k]["total"] += 1

    trends = [{"interval": k, **v} for k, v in sorted(by_iv.items())]
    counts_map = _vehicle_counts(db)
    warnings = db.execute(select(ProcessingError).order_by(ProcessingError.created_at.desc()).limit(10)).scalars().all()

    return {
        "active_job": _job_to_dict(active_job, counts_map) if active_job else None,
        "available_jobs": [_job_to_dict(j, counts_map) for j in jobs[:20]],
        "kpis": {
            "total_vehicles": len(events),
            "confirmed": by_state.get("CONFIRMED", 0),
            "review_required": by_state.get("REVIEW_REQUIRED", 0),
            "unknown": by_state.get("UNKNOWN", 0),
            "rejected": by_state.get("REJECTED", 0),
            "forward": by_dir.get("forward", 0),
            "reverse": by_dir.get("reverse", 0),
            "uturns": sum(1 for e in events if e.is_uturn),
            "axle_verified": sum(1 for e in events if e.axle_count is not None),
            "axle_unverified": sum(1 for e in events if e.axle_status == "Unverified"),
        },
        "category_distribution": [{"name": k, "value": v} for k, v in by_cat.most_common()],
        "axle_distribution": [{"name": k, "value": v} for k, v in by_axle.most_common()],
        "direction_distribution": [
            {"name": active_job.direction_from + " → " + active_job.direction_to if active_job else "Forward", "value": by_dir.get("forward", 0)},
            {"name": active_job.direction_to + " → " + active_job.direction_from if active_job else "Reverse", "value": by_dir.get("reverse", 0)},
        ],
        "interval_trends": trends,
        "timeline": _timeline(active_job, events, db),
        "warnings": [{"id": w.id, "job_id": w.job_id, "stage": w.stage, "severity": w.severity, "message": w.message} for w in warnings],
        "cameras_count": db.execute(select(func.count(Camera.id))).scalar() or 0,
        "videos_count": db.execute(select(func.count(VideoRecord.id))).scalar() or 0,
        "datasets_count": db.execute(select(func.count(DatasetVersion.id))).scalar() or 0,
    }


@router.get("/sites")
def list_sites(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    return [{"id": s.id, "code": s.code, "name": s.name, "project_name": s.project_name, "location": s.location, "chainage": s.chainage, "timezone": s.timezone} for s in db.execute(select(Site)).scalars().all()]


@router.get("/cameras")
def list_cameras(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    cams = db.execute(select(Camera)).scalars().all()
    return [{
        "id": c.id, "site_id": c.site_id, "code": c.code, "name": c.name, "resolution": c.resolution,
        "fps": c.fps, "viewing_angle": c.viewing_angle, "mounting_position": c.mounting_position,
        "anamorphic_factor": c.anamorphic_factor, "direction_from": c.direction_from, "direction_to": c.direction_to,
        "direction_verified": c.direction_verified, "calibration_version": c.calibration_version,
        "road_zone_json": c.road_zone_json, "counting_lines_json": c.counting_lines_json, "ocr_roi_json": c.ocr_roi_json,
    } for c in cams]


@router.patch("/cameras/{camera_id}")
def update_camera(camera_id: int, body: CameraUpdate, db: Session = Depends(get_db)) -> Dict[str, Any]:
    cam = db.get(Camera, camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found.")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(cam, k, v)
    cam.calibration_version += 1
    db.commit()
    return {"id": cam.id, "calibration_version": cam.calibration_version, "direction_from": cam.direction_from, "direction_to": cam.direction_to}


@router.get("/videos")
def list_videos(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    vids = db.execute(select(VideoRecord).order_by(VideoRecord.created_at.desc())).scalars().all()
    return [{
        "id": v.id, "camera_id": v.camera_id, "filename": v.filename,
        "size_mb": round(v.file_size_bytes / (1024 ** 2), 1), "duration_sec": v.duration_sec,
        "fps": v.fps, "total_frames": v.total_frames, "resolution": f"{v.width}x{v.height}",
        "recorded_start_iso": v.recorded_start_iso, "ocr_verified": v.ocr_verified,
        "exists_on_disk": Path(v.source_path).exists(), "sha256_head": v.sha256_head,
    } for v in vids]


@router.post("/videos/upload")
async def upload_recorded_video(file: UploadFile = File(...), db: Session = Depends(get_db)) -> Dict[str, Any]:
    cfg = load_config()
    dest_dir = resolve_path(cfg, "data_dir") / "uploads" / uuid.uuid4().hex[:8]
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "recording.dav").name
    dest = dest_dir / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, length=4 * 1024 * 1024)
    cam = db.execute(select(Camera)).scalars().first()
    vr = VideoRecord(camera_id=cam.id if cam else None, filename=safe_name, source_path=str(dest), file_size_bytes=dest.stat().st_size)
    db.add(vr)
    db.commit()
    db.refresh(vr)
    return {"id": vr.id, "filename": vr.filename, "size_mb": round(vr.file_size_bytes / (1024 ** 2), 1)}


@router.get("/videos/{video_id}/frame/{frame_idx}")
def extract_video_frame(video_id: int, frame_idx: int, db: Session = Depends(get_db)) -> StreamingResponse:
    vr = db.get(VideoRecord, video_id)
    if not vr or not Path(vr.source_path).exists():
        raise HTTPException(status_code=404, detail="Video not found on disk.")
    cfg = load_config()
    play_path = Path(vr.remuxed_path) if vr.remuxed_path and Path(vr.remuxed_path).exists() else None
    if play_path is None:
        ready, info = prepare_video_for_opencv(Path(vr.source_path), resolve_path(cfg, "data_dir") / "converted_cache", float(cfg["video"].get("default_fps_fallback", 25.0)))
        play_path = ready
        vr.remuxed_path = str(ready)
        vr.fps, vr.total_frames, vr.width, vr.height = float(info["fps"]), int(info["total_frames"]), int(info["width"]), int(info["height"])
        vr.duration_sec = round(vr.total_frames / max(vr.fps, 1e-6), 2)
        db.commit()

    cap = cv2.VideoCapture(str(play_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=404, detail="Frame unreadable.")
    ok_j, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_j:
        raise HTTPException(status_code=500, detail="Frame encode failed.")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg")


def run_job(
    job_id: str, *, survey_meta: Dict[str, str], visibility_mode: str = "auto", start_dt: Optional[datetime] = None,
    approval: Optional[LineApproval] = None, pipe: Optional[TrafficCountingPipeline] = None, layout: Optional[Dict[str, Any]] = None,
    resume: Optional[Dict[str, Any]] = None, can_continue: bool = False,
) -> Dict[str, Any]:
    """Count one video and save its vehicles. Used for single uploads and for the videos of a day folder.

    `layout`: road area and lines found in an earlier video of the same camera.
    `can_continue`: a stopped video is kept as PAUSED without saving its vehicles yet, to go on later with `resume`.
    Returns {"status": "done" | "paused" | "failed", "result": {...}, "error": "..."}.
    """
    cancel_ev = CANCEL_FLAGS_V1.setdefault(job_id, threading.Event())
    wdb = SessionLocal()
    wcfg = load_config()
    wcfg.setdefault("video", {})["save_annotated_video"] = False  # keep Excel, events and pictures, not a second video file
    uploads_root = (resolve_path(wcfg, "data_dir") / "uploads").resolve()
    cache_root = (resolve_path(wcfg, "data_dir") / "converted_cache").resolve()
    out: Dict[str, Any] = {"status": "failed", "result": {}, "error": ""}
    vr_id = None
    try:
        job0 = wdb.get(ProcessingJob, job_id)
        vr_id = job0.video_id
        source = wdb.get(VideoRecord, vr_id).source_path

        def _cb(pct: float, msg: str) -> None:
            if cancel_ev.is_set() or job_id in MANUAL_STOP_JOBS_V1:
                return
            wj = wdb.get(ProcessingJob, job_id)
            if wj:
                wj.progress_pct, wj.message = pct, msg
                wdb.commit()

        smeta_in = dict(survey_meta)
        if smeta_in.get("direction_from") and smeta_in.get("direction_to"):
            smeta_in["direction_label"] = f"{smeta_in['direction_from']} to {smeta_in['direction_to']}"
        known: Dict[str, Any] = {}
        if layout and layout.get("counting_lines"):
            lines = [(tuple(a), tuple(b)) for a, b in layout["counting_lines"]]
            main = lines[len(lines) // 2]
            known = dict(
                counting_lines=lines, line_start=main[0], line_end=main[1], direction=layout.get("direction") or "both", skip_auto_setup=True,
                road_zone=[tuple(p) for p in layout["road_zone"]] if layout.get("road_zone") else None,
                ocr_roi=tuple(layout["ocr_roi"]) if layout.get("ocr_roi") else None)
        res = (pipe or TrafficCountingPipeline(wcfg)).process_videos(
            [source], manual_start_dt=start_dt, run_id=job_id, progress_cb=_cb, cancel_event=cancel_ev,
            visibility_mode=visibility_mode, survey_metadata=smeta_in, resume_checkpoint=resume,
            preview_cb=lambda jb: LIVE_FRAMES_V1.__setitem__(job_id, jb),
            counts_cb=lambda snap: LIVE_COUNTS_V1.__setitem__(job_id, snap), approval=approval, **known,
        )
        out["result"] = res
        stopped = str(res.get("run_status", "")).startswith("Partial / Interrupted")
        wj = wdb.get(ProcessingJob, job_id)
        if wj:
            res_smeta = res.get("survey_metadata") or {}
            wj.visibility_mode = str(res.get("visibility_mode") or wj.visibility_mode)
            wj.direction_from = str(res_smeta.get("direction_from") or wj.direction_from)
            wj.direction_to = str(res_smeta.get("direction_to") or wj.direction_to)
            raw_status = str(res.get("run_status", "COMPLETE")).upper().replace(" ", "_")
            if stopped and can_continue:
                wj.status, wj.message = "PAUSED", "Paused. It goes on from here later."
            elif job_id in MANUAL_STOP_JOBS_V1 and "PARTIAL" in raw_status:
                wj.status = "MANUALLY_STOPPED"
                wj.message = f"Manually stopped (scheduled same-day cleanup): {res.get('total_vehicles')} vehicles"
            else:
                wj.status = raw_status
                wj.message = f"{res.get('run_status')}: {res.get('total_vehicles')} vehicles"
            if not (stopped and can_continue):
                wj.progress_pct = 100.0
                wj.finished_at = datetime.utcnow()
            wj.device, wj.processed_frames = str(res.get("device", "")), int(res.get("processed_frames", 0))
            wj.processing_seconds, wj.processing_fps = float(res.get("processing_seconds", 0.0)), float(res.get("processing_fps", 0.0))
            wj.time_verified, wj.time_source = bool(res.get("time_verified", False)), str(res.get("time_source", ""))
            wj.excel_report_path = res.get("excel_report")
            wj.annotated_video_path = None
        if not (stopped and can_continue):
            st_data = json.loads(Path(res["state_file"]).read_text(encoding="utf-8"))
            for rec in st_data.get("all_counted", []):
                ws_raw = str(rec.get("wheel_status", "N/A"))
                is_ut = bool(rec.get("is_uturn", False))
                wdb.add(VehicleEvent(
                    job_id=job_id, video_idx=int(rec.get("video_idx", 0)), video_name=str(rec.get("video", "")),
                    track_id=int(rec.get("track_id", 0)), raw_class=str(rec.get("raw_class", "")),
                    vehicle_category=str(rec.get("category", "")),
                    axle_count=int(ws_raw) if ws_raw.isdigit() else None, axle_status=ws_raw,
                    axle_source=str(rec.get("commercial_clf_detail", "")),
                    direction=str(rec.get("direction", "forward")), is_uturn=is_ut, uturn_note=str(rec.get("uturn_note", "")),
                    review_state="REVIEW_REQUIRED" if (is_ut or ws_raw == "Unverified") else "CONFIRMED",
                    confidence=round(1.0 - float(rec.get("doubt", 1.0)), 3),
                    crossed_frame=int(rec.get("crossed_frame", 0)), elapsed_sec=float(rec.get("elapsed_sec", 0.0)),
                    crossed_timestamp_iso=str(rec.get("crossed_timestamp_iso", "")), interval_key=str(rec.get("interval_key", "")),
                    snapshot_path=rec.get("snapshot_path") or None, evidence_detail=str(rec.get("commercial_clf_detail", "")),
                ))
        wdb.commit()
        out["status"] = "paused" if stopped and can_continue else "done"
    except Exception as exc:
        wdb.rollback()
        out["error"] = str(exc)
        wj = wdb.get(ProcessingJob, job_id)
        if wj:
            wj.status, wj.error_message, wj.message, wj.finished_at = "FAILED", str(exc), f"Error: {exc}", datetime.utcnow()
            wdb.commit()
    finally:
        # Automatically remove uploaded video copy & remux cache (never delete originals outside data/uploads)
        try:
            wvr = wdb.get(VideoRecord, vr_id) if vr_id and out["status"] != "paused" else None
            if wvr:
                if wvr.source_path and not can_continue:
                    sp = Path(wvr.source_path).resolve()
                    if sp.is_file() and uploads_root in sp.parents:
                        sp.unlink(missing_ok=True)
                        if sp.parent != uploads_root and sp.parent.exists() and not any(sp.parent.iterdir()):
                            sp.parent.rmdir()
                if wvr.remuxed_path:
                    rp = Path(wvr.remuxed_path).resolve()
                    if rp.is_file() and cache_root in rp.parents:
                        rp.unlink(missing_ok=True)
                    wvr.remuxed_path = None
                wdb.commit()
        except Exception:
            pass
        LIVE_FRAMES_V1.pop(job_id, None)
        LIVE_COUNTS_V1.pop(job_id, None)
        CANCEL_FLAGS_V1.pop(job_id, None)
        LINE_APPROVALS_V1.pop(job_id, None)
        MANUAL_STOP_JOBS_V1.discard(job_id)
        try:
            purge_expired_runs(wdb, wcfg)
        except Exception:
            pass
        wdb.close()
    return out


@router.post("/jobs")
def create_processing_job(
    video_id: int = Form(...),
    visibility_mode: str = Form("auto"),
    direction_from: str = Form(""),
    direction_to: str = Form(""),
    manual_start_dt: Optional[str] = Form(None),
    ask_lines: bool = Form(False),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    vr = db.get(VideoRecord, video_id)
    if not vr or not Path(vr.source_path).exists():
        raise HTTPException(status_code=404, detail="Recorded video not found.")
    df_init = direction_from.strip() or "Origin"
    dt_init = direction_to.strip() or "Destination"
    try:
        parsed_dt = datetime.fromisoformat(manual_start_dt.strip()) if manual_start_dt and manual_start_dt.strip() else None
    except ValueError:
        raise HTTPException(status_code=422, detail="Write the start time like 2026-04-21 19:00, or leave it empty.")
    if db.execute(select(SurveyVideo.id).where(SurveyVideo.status == "RUNNING")).first():
        raise HTTPException(status_code=409, detail="A day folder is being counted now. Pause it first, or wait until it is finished.")
    job_id = f"run_{uuid.uuid4().hex[:10]}"
    job = ProcessingJob(
        id=job_id, video_id=vr.id, camera_id=vr.camera_id, status="RUNNING",
        visibility_mode=visibility_mode, direction_from=df_init, direction_to=dt_init,
        message="Starting recorded-video pipeline...",
    )
    db.add(job)
    db.commit()
    cancel_ev = threading.Event()
    CANCEL_FLAGS_V1[job_id] = cancel_ev
    approval = LineApproval(float(load_config().get("automation", {}).get("approval_timeout_seconds", 60))) if ask_lines else None
    if approval:
        LINE_APPROVALS_V1[job_id] = approval

    smeta = {k: v for k, v in (("direction_from", direction_from.strip()), ("direction_to", direction_to.strip())) if v}
    threading.Thread(target=run_job, args=(job_id,), daemon=True, kwargs=dict(
        survey_meta=smeta, visibility_mode=visibility_mode, start_dt=parsed_dt, approval=approval)).start()
    return {"id": job_id, "status": "RUNNING"}


@router.get("/jobs/{job_id}/line-setup")
def get_line_setup(job_id: str) -> Dict[str, Any]:
    """The detected road area and counting lines while the run waits for the user, else {"waiting": false}."""
    a = LINE_APPROVALS_V1.get(job_id)
    return a.view() if a else {"waiting": False, "stage": "counting"}


@router.get("/jobs/{job_id}/line-setup/picture")
def get_line_setup_picture(job_id: str) -> StreamingResponse:
    a = LINE_APPROVALS_V1.get(job_id)
    if not a or not a.picture:
        raise HTTPException(status_code=404, detail="No picture available.")
    return StreamingResponse(io.BytesIO(a.picture), media_type="image/jpeg")


@router.post("/jobs/{job_id}/line-setup")
def save_line_setup(job_id: str, body: LineSetup) -> Dict[str, Any]:
    a = LINE_APPROVALS_V1.get(job_id)
    try:
        if not a or not a.touch(body.lines, body.road_zone, body.approve):
            raise HTTPException(status_code=409, detail="Counting has already started.")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return a.view()


@router.get("/jobs")
def list_jobs(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    try:
        purge_expired_runs(db, load_config())
    except Exception:
        pass
    counts_map = _vehicle_counts(db)
    return [_job_to_dict(j, counts_map) for j in db.execute(select(ProcessingJob).order_by(ProcessingJob.started_at.desc())).scalars().all()]


@router.post("/jobs/{job_id}/cancel")
def cancel_v1_job(job_id: str, db: Session = Depends(get_db)) -> Dict[str, str]:
    sv = db.execute(select(SurveyVideo).where(SurveyVideo.job_id == job_id, SurveyVideo.status == "RUNNING")).scalar_one_or_none()
    if sv:  # one hour of a day folder: pause the day, nothing that was counted is lost
        db.get(SurveyDay, sv.day_id).status = "PAUSED"
        db.commit()
        if ev := CANCEL_FLAGS_V1.get(job_id):
            ev.set()
        return {"status": "PAUSED", "retention": "kept"}
    MANUAL_STOP_JOBS_V1.add(job_id)
    if ev := CANCEL_FLAGS_V1.get(job_id):
        ev.set()
    LIVE_FRAMES_V1.pop(job_id, None)
    # Flip DB status immediately so the UI reacts in <100ms instead of waiting for GPU batch exit
    job = db.get(ProcessingJob, job_id)
    if job and (job.status or "").upper() == "RUNNING":
        job.status = "MANUALLY_STOPPED"
        job.message = "Cancelled by user (stopping immediately; scheduled same-day cleanup)."
        job.finished_at = datetime.utcnow()
        db.commit()
    return {"status": "MANUALLY_STOPPED", "retention": "same_day_cleanup"}


def _not_in_survey(job_id: str, db: Session) -> None:
    sv = db.execute(select(SurveyVideo).where(SurveyVideo.job_id == job_id)).scalars().first()
    if sv:
        raise HTTPException(status_code=409, detail=f"This video belongs to Day {db.get(SurveyDay, sv.day_id).day_no} of a survey. Change it on that day's page.")


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if (job.status or "").upper() == "RUNNING":
        raise HTTPException(status_code=409, detail="Stop the running job before deleting it.")
    _not_in_survey(job_id, db)
    freed = purge_run_by_id(db, job_id, load_config())
    return {"deleted": job_id, "freed_mb": round(freed / (1024 ** 2), 2)}


@router.get("/jobs/{job_id}/thumbnail/{kind}")
def get_job_thumbnail(job_id: str, kind: str) -> FileResponse:
    if kind not in ("original", "detected"):
        raise HTTPException(status_code=400, detail="Thumbnail kind must be 'original' or 'detected'.")
    p = resolve_path(load_config(), "reports_dir") / f"{job_id}_thumb_{kind}.jpg"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found.")
    return FileResponse(str(p), media_type="image/jpeg")


@router.get("/jobs/{job_id}/preview-stream")
def job_preview_stream(job_id: str) -> StreamingResponse:
    async def _gen():  # async: a waiting stream holds no server thread, and it ends with the run
        last = None
        while job_id in CANCEL_FLAGS_V1:
            frame = LIVE_FRAMES_V1.get(job_id)
            if frame is not None and frame is not last:
                last = frame
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            await asyncio.sleep(0.2)
    return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/jobs/{job_id}/live-counts")
def job_live_counts(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job_id in LIVE_COUNTS_V1:
        snap = dict(LIVE_COUNTS_V1[job_id])
        snap["status"] = job.status
        snap["progress_pct"] = job.progress_pct
        snap["message"] = job.message
        return snap
    # Fallback to persisted SQLite events once job finishes (or before first vehicle crosses)
    events = db.execute(select(VehicleEvent).where(VehicleEvent.job_id == job_id)).scalars().all()
    non_rej = [e for e in events if e.review_state != "REJECTED"]
    fwd = [e for e in non_rej if str(e.direction).lower() == "forward"]
    rev = [e for e in non_rej if str(e.direction).lower() == "reverse"]
    return {
        "job_id": job_id,
        "status": job.status,
        "progress_pct": job.progress_pct,
        "message": job.message,
        "direction_from": job.direction_from,
        "direction_to": job.direction_to,
        "total": len(non_rej),
        "forward_total": len(fwd),
        "reverse_total": len(rev),
        "uturns": sum(1 for e in non_rej if e.is_uturn),
        "by_forward": dict(Counter(e.vehicle_category for e in fwd).most_common()),
        "by_reverse": dict(Counter(e.vehicle_category for e in rev).most_common()),
        "by_total": dict(Counter(e.vehicle_category for e in non_rej).most_common()),
        "current_frame": job.processed_frames,
    }


@router.post("/jobs/{job_id}/swap-directions")
def swap_job_dirs(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    _not_in_survey(job_id, db)
    _sync_excel(job_id, db)  # saved reviews first, then the swap turns everything around
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    for e in db.execute(select(VehicleEvent).where(VehicleEvent.job_id == job_id)).scalars().all():
        e.direction = "reverse" if e.direction == "forward" else "forward"
    job.direction_from, job.direction_to = job.direction_to, job.direction_from
    job.direction_swapped = not job.direction_swapped
    db.commit()
    try:
        swap_run_directions(load_config(), job_id)
    except FileNotFoundError:
        pass
    return {"id": job.id, "direction_from": job.direction_from, "direction_to": job.direction_to}


@router.get("/events")
def list_events(
    job_id: Optional[str] = Query(None),
    review_state: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    axle_only: bool = Query(False),
    unverified_axle_only: bool = Query(False),
    uturn_only: bool = Query(False),
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    q = select(VehicleEvent)
    if job_id:
        q = q.where(VehicleEvent.job_id == job_id)
    if review_state:
        q = q.where(VehicleEvent.review_state == review_state)
    if category:
        q = q.where(VehicleEvent.vehicle_category == category)
    if axle_only:
        q = q.where(VehicleEvent.axle_status != "N/A")
    if unverified_axle_only:
        q = q.where(VehicleEvent.axle_status == "Unverified", VehicleEvent.review_state != "REJECTED")
    if uturn_only:
        q = q.where(VehicleEvent.is_uturn == True)  # noqa: E712
    if search:
        q = q.where(VehicleEvent.vehicle_category.ilike(f"%{search}%") | VehicleEvent.raw_class.ilike(f"%{search}%"))

    total = db.execute(select(func.count()).select_from(q.subquery())).scalar() or 0
    rows = db.execute(q.order_by(VehicleEvent.crossed_frame.asc()).offset((page - 1) * page_size).limit(page_size)).scalars().all()
    items = [{**_event_to_dict(r), "side_pictures": len(_side_views(r)) if r.axle_status != "N/A" else 0} for r in rows]
    return {"total": total, "page": page, "page_size": page_size, "items": items}


@router.get("/events/{event_id}/snapshot")
def get_event_snapshot(event_id: int, db: Session = Depends(get_db)) -> FileResponse:
    e = db.get(VehicleEvent, event_id)
    if not e or not e.snapshot_path or not Path(e.snapshot_path).exists():
        raise HTTPException(status_code=404, detail="Snapshot not available.")
    return FileResponse(e.snapshot_path, media_type="image/jpeg")


def _side_views(e: VehicleEvent) -> List[Path]:
    """More pictures of a lorry, taken at different places on the road."""
    folder = resolve_path(load_config(), "snapshots_dir") / e.job_id
    return sorted(folder.glob(f"side_id{e.track_id}_*.jpg")) if folder.exists() else []


@router.get("/events/{event_id}/pictures/{n}")
def get_event_picture(event_id: int, n: int, db: Session = Depends(get_db)) -> FileResponse:
    e = db.get(VehicleEvent, event_id)
    views = _side_views(e) if e else []
    if not 0 <= n < len(views):
        raise HTTPException(status_code=404, detail="Picture not available.")
    return FileResponse(views[n], media_type="image/jpeg")


def _sync_excel(job_id: str, db: Session) -> None:
    """Rebuild the run's Excel file when reviews were saved after it was last written."""
    job = db.get(ProcessingJob, job_id)
    if not job or not job.excel_report_path or (job.status or "").upper() == "RUNNING":
        return
    p = Path(job.excel_report_path)
    last = db.execute(select(func.max(ManualReviewLog.created_at)).join(VehicleEvent, VehicleEvent.id == ManualReviewLog.event_id)
                      .where(VehicleEvent.job_id == job_id)).scalar()
    if last is None or (p.exists() and datetime.utcfromtimestamp(p.stat().st_mtime) > last):
        return
    ids = select(ManualReviewLog.event_id)
    evs = db.execute(select(VehicleEvent).where(VehicleEvent.job_id == job_id, VehicleEvent.id.in_(ids))).scalars().all()
    apply_reviews_to_report(load_config(), job_id, [{
        "video_idx": e.video_idx, "track_id": e.track_id, "crossed_frame": e.crossed_frame, "category": e.vehicle_category,
        "direction": e.direction, "wheel_status": e.axle_status, "rejected": e.review_state == "REJECTED"} for e in evs])


@router.get("/vehicle-types")
def list_vehicle_types() -> List[str]:
    return SURVEY_COL_ORDER


@router.patch("/reviews/{event_id}")
def submit_review(event_id: int, body: ReviewUpdate, db: Session = Depends(get_db)) -> Dict[str, Any]:
    e = db.get(VehicleEvent, event_id)
    if not e:
        raise HTTPException(status_code=404, detail="Event not found.")
    for field, new_val in [
        ("vehicle_category", body.vehicle_category),
        ("axle_count", body.axle_count),
        ("direction", body.direction),
        ("toll_exempt_status", body.toll_exempt_status),
        ("review_state", body.review_state),
    ]:
        if new_val is not None and str(getattr(e, field)) != str(new_val):
            db.add(ManualReviewLog(event_id=e.id, reviewer=body.reviewer, field_changed=field, old_value=str(getattr(e, field)), new_value=str(new_val), reason=body.reason))
            setattr(e, field, new_val)
            if field == "axle_count":
                e.axle_status = str(new_val)
    if body.vehicle_category is not None:
        if body.vehicle_category not in SURVEY_COL_ORDER:
            db.rollback()
            raise HTTPException(status_code=400, detail="Unknown vehicle type.")
        axles = {"2-Axle Truck": 2, "3-Axle Truck": 3}.get(body.vehicle_category)
        e.axle_count, e.axle_status = axles, str(axles) if axles else "N/A"
        if body.vehicle_category.startswith("Toll Exempted"):
            e.toll_exempt_status = "EXEMPT"
    db.commit()
    return _event_to_dict(e)


@router.get("/reviews/audit")
def list_review_audit(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    logs = db.execute(select(ManualReviewLog).order_by(ManualReviewLog.created_at.desc()).limit(100)).scalars().all()
    return [{"id": l.id, "event_id": l.event_id, "reviewer": l.reviewer, "field_changed": l.field_changed, "old_value": l.old_value, "new_value": l.new_value, "reason": l.reason, "created_at": l.created_at.isoformat()} for l in logs]


@router.get("/reports/{job_id}/reconcile")
def reconcile_report(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    events = db.execute(select(VehicleEvent).where(VehicleEvent.job_id == job_id)).scalars().all()
    non_rejected = [e for e in events if e.review_state != "REJECTED"]
    fwd_evs = [e for e in non_rejected if str(e.direction).lower() == "forward"]
    rev_evs = [e for e in non_rejected if str(e.direction).lower() == "reverse"]
    by_cat = Counter(e.vehicle_category for e in non_rejected)
    by_fwd = Counter(e.vehicle_category for e in fwd_evs)
    by_rev = Counter(e.vehicle_category for e in rev_evs)
    return {
        "job_id": job_id,
        "direction_from": job.direction_from,
        "direction_to": job.direction_to,
        "canonical_event_total": len(non_rejected),
        "rejected_total": len(events) - len(non_rejected),
        "forward_total": len(fwd_evs),
        "reverse_total": len(rev_evs),
        "reconciled": len(non_rejected) == (len(fwd_evs) + len(rev_evs)),
        "by_category_forward": dict(by_fwd.most_common()),
        "by_category_reverse": dict(by_rev.most_common()),
        "by_category": dict(by_cat.most_common()),
        "excel_exists": bool(job.excel_report_path and Path(job.excel_report_path).exists()),
    }


@router.get("/reports/{job_id}/csv")
def export_canonical_csv(job_id: str, db: Session = Depends(get_db)) -> StreamingResponse:
    events = db.execute(select(VehicleEvent).where(VehicleEvent.job_id == job_id).order_by(VehicleEvent.crossed_frame.asc())).scalars().all()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["event_id", "job_id", "track_id", "direction", "is_uturn", "vehicle_category", "raw_class", "axle_count", "axle_status", "toll_exempt_status", "review_state", "crossed_frame", "elapsed_sec", "crossed_timestamp_iso", "interval_key", "evidence_detail"])
    for e in events:
        w.writerow([e.id, e.job_id, e.track_id, e.direction, e.is_uturn, e.vehicle_category, e.raw_class, e.axle_count or "", e.axle_status, e.toll_exempt_status, e.review_state, e.crossed_frame, e.elapsed_sec, e.crossed_timestamp_iso, e.interval_key, e.evidence_detail])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={job_id}_canonical_events.csv"})


@router.get("/reports/{job_id}/excel")
def download_job_excel(job_id: str, db: Session = Depends(get_db)) -> FileResponse:
    _sync_excel(job_id, db)
    job = db.get(ProcessingJob, job_id)
    if not job or not job.excel_report_path or not Path(job.excel_report_path).exists():
        raise HTTPException(status_code=404, detail="Excel report not available.")
    return FileResponse(job.excel_report_path, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", filename=Path(job.excel_report_path).name)


@router.post("/reports/{job_id}/append-daily")
def append_job_daily(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    _sync_excel(job_id, db)
    return append_run_to_daily_sheet(load_config(), job_id)


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    ds = db.execute(select(DatasetVersion).order_by(DatasetVersion.id.asc())).scalars().all()
    return [{"id": d.id, "name": d.name, "source_path": d.source_path, "task_type": d.task_type, "image_count": d.image_count, "annotation_count": d.annotation_count, "license_status": d.license_status, "stats_json": d.stats_json} for d in ds]


@router.get("/models")
def list_models(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    ms = db.execute(select(ModelVersion).order_by(ModelVersion.role.asc(), ModelVersion.id.asc())).scalars().all()
    return [{"id": m.id, "name": m.name, "architecture": m.architecture, "role": m.role, "version": m.version, "sha256": m.sha256, "dataset_name": m.dataset_name, "status": m.status, "license": m.license, "metrics_json": m.metrics_json, "notes": m.notes, "checkpoint_exists": bool(m.checkpoint_path and Path(m.checkpoint_path).exists())} for m in ms]


@router.post("/models/{model_id}/promote")
def promote_model(model_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    m = db.get(ModelVersion, model_id)
    if not m:
        raise HTTPException(status_code=404, detail="Model not found.")
    if not m.checkpoint_path or not Path(m.checkpoint_path).exists():
        raise HTTPException(status_code=400, detail="Cannot promote model without verified checkpoint on disk.")
    for other in db.execute(select(ModelVersion).where(ModelVersion.role == m.role, ModelVersion.status == "ACTIVE")).scalars().all():
        other.status = "ARCHIVED"
    m.status = "ACTIVE"
    db.commit()
    return {"id": m.id, "name": m.name, "status": m.status}


@router.get("/system")
def system_health(db: Session = Depends(get_db)) -> Dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage("C:\\")
    gpu_info: Dict[str, Any] = {"available": False}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "available": True, "name": props.name,
                "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
                "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
                "vram_reserved_gb": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 3),
            }
    except Exception:
        pass
    return {
        "api_status": "healthy",
        "database_status": "connected (SQLite WAL)",
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "ram_total_gb": round(vm.total / (1024 ** 3), 1),
        "ram_used_gb": round(vm.used / (1024 ** 3), 1),
        "ram_free_gb": round(vm.available / (1024 ** 3), 1),
        "disk_total_gb": round(disk.total / (1024 ** 3), 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 1),
        "gpu": gpu_info,
        "rfdetr_large_preflight": check_rfdetr_large_feasibility(),
        "jobs_running": db.execute(select(func.count(ProcessingJob.id)).where(ProcessingJob.status == "RUNNING")).scalar() or 0,
        "jobs_total": db.execute(select(func.count(ProcessingJob.id))).scalar() or 0,
    }


@router.get("/settings")
def get_settings() -> Dict[str, Any]:
    c = load_config()
    return {
        "survey_metadata": c.get("survey_metadata", {}),
        "video": c.get("video", {}),
        "tracking": c.get("tracking", {}),
        "wheel_detection": c.get("wheel_detection", {}),
        "intervals": c.get("intervals", {}),
        "commercial_classifier": {k: v for k, v in c.get("commercial_classifier", {}).items() if k != "label_mapping"},
    }
