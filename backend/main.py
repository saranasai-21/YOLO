"""Clean, compact FastAPI web server for Traffic CCTV Vehicle Counting."""

from __future__ import annotations

import atexit
import base64
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.surveys import router as surveys_router
from backend.app.api.v1 import router as v1_router
from backend.app.database.bootstrap import init_db_and_seed

from backend.auto_setup import detect_initial_setup
from backend.commercial_classifier import CommercialVehicleClassifier
from backend.config_loader import ensure_output_dirs, load_config, resolve_path
from backend.detector import RTDETRv2Detector
from backend.ocr_timestamp import TimestampOCR, parse_filename_datetime
from backend.pipeline import TrafficCountingPipeline, append_run_to_daily_sheet, regenerate_report_with_start_time, swap_run_directions
from backend.preflight import run_preflight_checks
from backend.video_utils import list_local_videos, prepare_video_for_opencv
from backend.wheel_detector import WheelPositionDetector
from backend.wheel_studio import clear_studio_data, delete_crop, extract_crops_from_videos, list_studio_crops, save_crop_labels, train_wheel_detector_from_ui

cfg = load_config()
ensure_output_dirs(cfg)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
UPLOAD_DIR = resolve_path(cfg, "data_dir") / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ATCC Traffic Intelligence Platform", version="4.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(v1_router)
app.include_router(surveys_router)
DIST_DIR = FRONTEND_DIR / "dist"
if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")
app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


@app.on_event("startup")
def _startup_init_db() -> None:
    try:
        init_db_and_seed()
        from backend.app.api.v1 import purge_expired_runs
        from backend.app.database.session import SessionLocal
        with SessionLocal() as _sdb:
            purge_expired_runs(_sdb, load_config())
        from backend.survey_days import RUNNER
        RUNNER.recover()  # a day that was being counted when the app was closed goes on
    except Exception:
        logging.getLogger(__name__).exception("Start-up check failed")

JOBS: Dict[str, Dict[str, Any]] = {}
STUDIO_JOBS: Dict[str, Dict[str, Any]] = {}
LIVE_FRAMES: Dict[str, bytes] = {}
CANCEL_EVENTS: Dict[str, threading.Event] = {}
SESSIONS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_SHARED: Dict[str, Any] = {"det": None, "ocr": None}


def _shared() -> tuple[RTDETRv2Detector, TimestampOCR]:
    with _LOCK:
        cur = load_config()
        if _SHARED["det"] is None:
            _SHARED["det"] = RTDETRv2Detector(cur)
        if _SHARED["ocr"] is None:
            _SHARED["ocr"] = TimestampOCR(cur)
        return _SHARED["det"], _SHARED["ocr"]


def _spawn_job(store: Dict[str, Dict[str, Any]], job_id: str, init_msg: str, fn: Callable[[Callable[[float, str], None]], Any], run_id: Optional[str] = None) -> None:
    store[job_id] = {"run_id": run_id, "status": "running", "progress": 0.0, "message": init_msg, "result": None, "error": None}

    def _run() -> None:
        try:
            def _cb(pct: float, msg: str) -> None:
                store[job_id]["progress"], store[job_id]["message"] = pct, msg
            res = fn(_cb)
            store[job_id].update(status="completed", progress=100.0, result=res)
            if isinstance(res, dict) and "total_vehicles" in res:
                store[job_id]["message"] = f"{res.get('run_status', 'Complete')}: {res['total_vehicles']} vehicles"
        except Exception as exc:
            store[job_id].update(status="failed", error=str(exc), message=f"Error: {exc}")
            if run_id:
                partial = resolve_path(load_config(), "reports_dir") / f"{run_id}_vehicle_counts.xlsx"
                if partial.exists():
                    store[job_id]["result"] = {"run_id": run_id, "excel_report": str(partial), "run_status": "Failed (Partial Results Saved)"}

    threading.Thread(target=_run, daemon=True).start()


def _create_session(video_paths: List[str]) -> Dict[str, Any]:
    cur = load_config()
    pre = run_preflight_checks(cur, video_paths)
    if not pre["ok"]:
        raise HTTPException(status_code=400, detail="; ".join(f"{c['name']}: {c['detail']} — Fix: {c['fix']}" for c in pre["checks"] if c["status"] == "error"))
    ready, info = prepare_video_for_opencv(Path(video_paths[0]), resolve_path(cur, "data_dir") / "converted_cache", float(cur["video"].get("default_fps_fallback", 25.0)))
    cap = cv2.VideoCapture(str(ready))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=400, detail="Could not read first frame.")
    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok_enc:
        raise HTTPException(status_code=500, detail="Failed to encode preview frame.")
    sid = uuid.uuid4().hex[:10]
    fn_dt = parse_filename_datetime(Path(video_paths[0]).name)
    SESSIONS[sid] = {
        "video_paths": [str(ready)] + video_paths[1:], "orig_paths": video_paths,
        "width": int(info["width"]), "height": int(info["height"]), "fps": float(info["fps"]),
        "filename_datetime_iso": fn_dt.strftime("%Y-%m-%dT%H:%M:%S") if fn_dt else None, "preflight": pre,
    }
    return {
        "session_id": sid, "videos": [Path(p).name for p in video_paths],
        "width": int(info["width"]), "height": int(info["height"]), "fps": round(float(info["fps"]), 2),
        "first_frame_b64": f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}",
        "filename_datetime_iso": SESSIONS[sid]["filename_datetime_iso"], "preflight": pre,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    built = DIST_DIR / "index.html"
    return FileResponse(str(built if built.exists() else (FRONTEND_DIR / "index.html")))


@app.get("/api/config")
def get_config_summary() -> Dict[str, Any]:
    c = load_config()
    wc, sm = c.get("wheel_detection", {}), c.get("survey_metadata", {})
    return {
        "interval_minutes": c["intervals"]["minutes"],
        "preview_timeout_seconds": c.get("automation", {}).get("preview_timeout_seconds", 15),
        "checkpoint_interval_frames": c.get("reliability", {}).get("checkpoint_interval_frames", 250),
        "wheel_confidence": wc.get("confidence_threshold", 0.65),
        "wheel_weights_exist": resolve_path(c, "wheel_model_weights").exists(),
        "wheel_zero_shot_enabled": bool(wc.get("zero_shot", {}).get("enabled", True)),
        "wheel_zero_shot_model": wc.get("zero_shot", {}).get("model_id", "IDEA-Research/grounding-dino-tiny"),
        "commercial_clf_ready": resolve_path(c, c.get("commercial_classifier", {}).get("weights_path", "models/roadworks_classifier.pt")).exists(),
        "hourly_template_exists": resolve_path(c, "survey_template").exists(),
        "daily_template_exists": resolve_path(c, "daily_template").exists(),
        "default_direction_from": sm.get("direction_from", "Origin"),
        "default_direction_to": sm.get("direction_to", "Destination"),
        "frame_skip": c["video"]["frame_skip"], "hf_repo_id": c["model"]["hf_repo_id"],
        "variant": c["model"]["variant"], "excel_columns": c["excel"]["columns"], "class_mapping": c["class_mapping"],
    }


@app.get("/api/model-metrics")
def get_active_model_metrics() -> Dict[str, Any]:
    m = CommercialVehicleClassifier(load_config()).get_metrics()
    return {"available": True, "metrics": m} if m else {"available": False, "message": "No trained classifier metrics found."}


@app.get("/api/model-metrics/confusion-matrix")
def get_confusion_matrix_png() -> FileResponse:
    m = CommercialVehicleClassifier(load_config()).get_metrics()
    p = Path(m["confusion_matrix_png"]) if m and m.get("confusion_matrix_png") else None
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Confusion matrix PNG unavailable.")
    return FileResponse(str(p), media_type="image/png", filename=p.name)


@app.get("/api/training-status")
def get_live_training_status() -> Dict[str, Any]:
    p = resolve_path(load_config(), "models_dir") / "training_live_status.json"
    if not p.exists():
        return {"available": False, "status": "idle"}
    return {"available": True, **json.loads(p.read_text(encoding="utf-8"))}


@app.get("/api/wheel-metrics")
def get_wheel_detector_metrics() -> Dict[str, Any]:
    wd = WheelPositionDetector(load_config())
    metrics = wd.get_metrics()
    msg = (
        "Trained custom Stage-2 wheel/axle detector is active." if wd.active_backend == "trained"
        else f"Automatic zero-shot axle detection active ({wd.zs_model_id}, Apache-2.0)." if wd.active_backend == "grounding_dino"
        else "No wheel detector backend active."
    )
    return {
        "weights_exist": wd.weights_path.exists(), "ready": wd.is_ready, "backend": wd.active_backend,
        "zero_shot_model": wd.zs_model_id if wd.zs_enabled else None, "unverified_label": wd.unverified_label,
        "confidence_threshold": wd.active_conf_threshold, "metrics_available": metrics is not None,
        "metrics": metrics, "message": msg,
    }


@app.get("/api/checkpoints")
def list_checkpoints() -> Dict[str, Any]:
    ckpt_dir, items = resolve_path(load_config(), "checkpoints_dir"), []
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                items.append({"run_id": d.get("run_id", p.stem), "video_idx": d.get("video_idx", 0), "last_frame_idx": d.get("last_frame_idx", 0), "counted_so_far": len(d.get("all_counted", [])), "videos": [Path(v).name for v in d.get("video_paths", [])]})
            except Exception:
                pass
    return {"checkpoints": items}


@app.post("/api/upload")
async def upload_videos(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No video files uploaded.")
    sess_dir = UPLOAD_DIR / uuid.uuid4().hex[:10]
    sess_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        dest = sess_dir / Path(f.filename or "video.mp4").name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out, length=4 * 1024 * 1024)
        saved.append(str(dest))
    return _create_session(saved)


@app.post("/api/load-local")
def load_local_path(local_path: str = Form(...)) -> Dict[str, Any]:
    try:
        return _create_session([str(p) for p in list_local_videos(local_path)])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/auto-detect")
def auto_detect_endpoint(session_id: str = Form(...)) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    det, ocr = _shared()
    res = detect_initial_setup(load_config(), sess["video_paths"][0], float(sess["fps"]), det, ocr)
    res["filename_datetime_iso"] = sess.get("filename_datetime_iso")
    return res


@app.post("/api/test-ocr")
def test_ocr_endpoint(session_id: str = Form(...), roi_x1: float = Form(...), roi_y1: float = Form(...), roi_x2: float = Form(...), roi_y2: float = Form(...)) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    _, ocr = _shared()
    res = ocr.auto_locate_and_verify_start_time(sess["video_paths"][0], fps=float(sess["fps"]), user_roi=(int(roi_x1), int(roi_y1), int(roi_x2), int(roi_y2)))
    return {
        "readable": bool(res.get("verified")),
        "parsed_datetime_iso": res["start_dt"].strftime("%Y-%m-%dT%H:%M:%S") if res.get("start_dt") else None,
        "agreement_count": int(res.get("agreement_count", 0)),
        "readings": res.get("readings", []),
        "suggested_from_filename": sess.get("filename_datetime_iso"),
    }


@app.post("/api/process")
def start_processing(
    session_id: str = Form(...),
    line_x1: Optional[float] = Form(None), line_y1: Optional[float] = Form(None),
    line_x2: Optional[float] = Form(None), line_y2: Optional[float] = Form(None),
    direction: Optional[str] = Form(None),
    roi_x1: Optional[float] = Form(None), roi_y1: Optional[float] = Form(None),
    roi_x2: Optional[float] = Form(None), roi_y2: Optional[float] = Form(None),
    road_zone_json: Optional[str] = Form(None), manual_start_dt: Optional[str] = Form(None),
    skip_auto_setup: bool = Form(False),
    project_name: Optional[str] = Form(None), location: Optional[str] = Form(None),
    chainage: Optional[str] = Form(None), direction_from: Optional[str] = Form(None),
    direction_to: Optional[str] = Form(None), direction_label: Optional[str] = Form(None),
    weather: Optional[str] = Form(None),
    visibility_mode: str = Form("normal"),
) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    ls = (float(line_x1), float(line_y1)) if None not in (line_x1, line_y1) else None
    le = (float(line_x2), float(line_y2)) if None not in (line_x2, line_y2) else None
    roi = (int(roi_x1), int(roi_y1), int(roi_x2), int(roi_y2)) if None not in (roi_x1, roi_y1, roi_x2, roi_y2) else None
    zone = None
    if road_zone_json and road_zone_json.strip():
        try:
            pts = json.loads(road_zone_json)
            zone = [(float(p[0]), float(p[1])) for p in pts] if isinstance(pts, list) and len(pts) >= 3 else None
        except Exception:
            zone = None
    manual_dt = datetime.fromisoformat(manual_start_dt.strip()) if manual_start_dt and manual_start_dt.strip() else None

    smeta = {k: v.strip() for k, v in {"project_name": project_name, "location": location, "chainage": chainage, "direction_from": direction_from, "direction_to": direction_to, "weather": weather}.items() if v and v.strip()}
    if smeta.get("direction_from") and smeta.get("direction_to"):
        smeta["direction_label"] = f"{smeta['direction_from']} to {smeta['direction_to']}"
    elif direction_label and direction_label.strip():
        smeta["direction_label"] = direction_label.strip()

    job_id = uuid.uuid4().hex[:10]
    run_id = f"run_{job_id}"
    cancel_ev = threading.Event()
    CANCEL_EVENTS[job_id] = cancel_ev
    _spawn_job(JOBS, job_id, "Initializing RT-DETRv2 & Stage-2 pipeline...", lambda cb: TrafficCountingPipeline(load_config()).process_videos(
        video_paths=sess["orig_paths"], line_start=ls, line_end=le, direction=direction or None,
        ocr_roi=roi, road_zone=zone, manual_start_dt=manual_dt, run_id=run_id,
        progress_cb=cb, cancel_event=cancel_ev, skip_auto_setup=skip_auto_setup, survey_metadata=smeta,
        visibility_mode=visibility_mode,
        preview_cb=lambda jb: LIVE_FRAMES.__setitem__(job_id, jb),
    ), run_id=run_id)
    return {"job_id": job_id, "run_id": run_id}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, str]:
    ev = CANCEL_EVENTS.get(job_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Job not found.")
    ev.set()
    return {"status": "cancelling", "message": "Stopping gracefully and saving partial Excel..."}


@app.post("/api/resume/{run_id}")
def resume_run(run_id: str) -> Dict[str, Any]:
    ckpt_path = resolve_path(load_config(), "checkpoints_dir") / f"{run_id}.json"
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"No checkpoint found for {run_id}.")
    ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
    job_id = uuid.uuid4().hex[:10]
    cancel_ev = threading.Event()
    CANCEL_EVENTS[job_id] = cancel_ev
    _spawn_job(JOBS, job_id, f"Resuming {run_id}...", lambda cb: TrafficCountingPipeline(load_config()).process_videos(
        video_paths=ck["video_paths"],
        line_start=tuple(ck["line_start"]) if ck.get("line_start") else None,
        line_end=tuple(ck["line_end"]) if ck.get("line_end") else None,
        direction=ck.get("direction"), ocr_roi=tuple(ck["ocr_roi"]) if ck.get("ocr_roi") else None,
        road_zone=[tuple(p) for p in ck["road_zone"]] if ck.get("road_zone") else None,
        counting_lines=[(tuple(a), tuple(b)) for a, b in ck["counting_lines"]] if ck.get("counting_lines") else None,
        run_id=run_id, progress_cb=cb, cancel_event=cancel_ev, resume_checkpoint=ck, skip_auto_setup=True,
    ), run_id=run_id)
    return {"job_id": job_id, "run_id": run_id}


@app.post("/api/runs/{run_id}/regenerate")
def regenerate_report(run_id: str, start_dt: str = Form(...)) -> Dict[str, Any]:
    return regenerate_report_with_start_time(load_config(), run_id, datetime.fromisoformat(start_dt.strip()))


@app.post("/api/runs/{run_id}/swap-directions")
def swap_directions_endpoint(run_id: str) -> Dict[str, Any]:
    return swap_run_directions(load_config(), run_id)


@app.post("/api/runs/{run_id}/append-daily")
def append_daily_endpoint(run_id: str) -> Dict[str, Any]:
    return append_run_to_daily_sheet(load_config(), run_id)


@app.get("/api/download-daily")
def download_daily_excel() -> FileResponse:
    p = resolve_path(load_config(), "daily_template")
    if not p.exists():
        raise HTTPException(status_code=404, detail="Daily Data.xlsx not found.")
    return FileResponse(str(p), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", filename=p.name)


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}/live-stream")
def live_verification_stream(job_id: str) -> StreamingResponse:
    """MJPEG live stream of annotated frames while a counting job is running."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")

    def _gen():
        last_sent = None
        while True:
            frame = LIVE_FRAMES.get(job_id)
            if frame is not None and frame is not last_sent:
                last_sent = frame
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            status = JOBS.get(job_id, {}).get("status")
            if status not in ("running", None) and frame is last_sent:
                break
            time.sleep(0.15)

    return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/download/{job_id}/excel")
def download_excel(job_id: str) -> FileResponse:
    p = Path(JOBS.get(job_id, {}).get("result", {}).get("excel_report", ""))
    if not p.exists():
        raise HTTPException(status_code=404, detail="Excel report not available.")
    return FileResponse(str(p), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", filename=p.name)


@app.get("/api/download/{job_id}/video")
def download_video(job_id: str) -> FileResponse:
    vids = JOBS.get(job_id, {}).get("result", {}).get("annotated_videos", [])
    if not vids or not Path(vids[0]).exists():
        raise HTTPException(status_code=404, detail="Annotated video not available.")
    return FileResponse(str(vids[0]), media_type="video/mp4", filename=Path(vids[0]).name)


# --- Optional Browser Stage-2 Axle / Wheel Detector Studio ---
@app.post("/api/wheel-studio/extract")
def studio_extract(session_id: str = Form(...), every_n_frames: int = Form(10), max_crops: int = Form(120)) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Upload or load a video first.")
    jid = f"ws_ext_{uuid.uuid4().hex[:8]}"
    _spawn_job(STUDIO_JOBS, jid, "Extracting side-view crops...", lambda cb: extract_crops_from_videos(load_config(), sess["orig_paths"], _shared()[0], max(1, every_n_frames), max(10, min(500, max_crops)), cb))
    return {"job_id": jid}


@app.get("/api/wheel-studio/crops")
def studio_list() -> Dict[str, Any]:
    return list_studio_crops(load_config())


@app.get("/api/wheel-studio/crop/{filename}")
def studio_crop(filename: str) -> FileResponse:
    p = resolve_path(load_config(), "lorry_frames_dir") / Path(filename).name
    if Path(filename).name != filename or not p.exists():
        raise HTTPException(status_code=404, detail="Crop not found.")
    return FileResponse(str(p))


@app.post("/api/wheel-studio/crops/{filename}/labels")
def studio_save(filename: str, boxes_json: str = Form(...)) -> Dict[str, Any]:
    return save_crop_labels(load_config(), filename, json.loads(boxes_json))


@app.delete("/api/wheel-studio/crops/{filename}")
def studio_delete(filename: str) -> Dict[str, Any]:
    return delete_crop(load_config(), filename)


@app.post("/api/wheel-studio/clear")
def studio_clear() -> Dict[str, Any]:
    return clear_studio_data(load_config())


@app.post("/api/wheel-studio/train")
def studio_train(epochs: int = Form(25)) -> Dict[str, Any]:
    jid = f"ws_trn_{uuid.uuid4().hex[:8]}"
    _spawn_job(STUDIO_JOBS, jid, "Training Stage-2 wheel detector...", lambda cb: train_wheel_detector_from_ui(load_config(), epochs, cb))
    return {"job_id": jid}


@app.get("/api/wheel-studio/jobs/{job_id}")
def studio_status(job_id: str) -> Dict[str, Any]:
    if job_id not in STUDIO_JOBS:
        raise HTTPException(status_code=404, detail="Studio job not found.")
    return STUDIO_JOBS[job_id]


if __name__ == "__main__":
    import socket
    import sys

    import uvicorn

    # A second copy would take over the videos that the first one is counting
    with socket.socket() as _probe:
        try:
            _probe.bind((str(cfg.get("server", {}).get("host", "127.0.0.1")), int(cfg.get("server", {}).get("port", 8000))))
        except OSError:
            print("The app is already open. Use the window that is already running.")
            sys.exit(0)

    def _cleanup() -> None:
        if cache := os.environ.get("YOLO_RUNTIME_CACHE_DIR"):
            shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(resolve_path(cfg, "data_dir") / "converted_cache", ignore_errors=True)

    atexit.register(_cleanup)
    sc = cfg.get("server", {})
    try:
        uvicorn.run("backend.main:app", host=str(sc.get("host", "127.0.0.1")), port=int(sc.get("port", 8000)), reload=False)
    finally:
        _cleanup()
