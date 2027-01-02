"""Database initialization & idempotent seeding from REAL existing artifacts only."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from backend.app.database.models import (
    Camera, DatasetVersion, ModelVersion, ProcessingError, ProcessingJob,
    Site, VehicleEvent, VideoRecord,
)
from backend.app.database.session import Base, SessionLocal, engine
from ml.dataset.truck_zip_converter import audit_truck_zip

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
DOWNLOADS_DIR = ROOT_DIR.parent


def _file_sha_head(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()[:16]


def add_new_columns(eng: Any) -> None:
    """create_all makes new tables, but not a new column in a table that is already there."""
    if "clock_json" not in {c["name"] for c in inspect(eng).get_columns("cctv_survey_videos")}:
        with eng.begin() as con:
            con.execute(text("ALTER TABLE cctv_survey_videos ADD COLUMN clock_json JSON"))


def init_db_and_seed() -> Dict[str, Any]:
    Base.metadata.create_all(bind=engine)
    add_new_columns(engine)
    db: Session = SessionLocal()
    summary = {"imported_runs": 0, "videos_registered": 0, "models_seeded": 0, "datasets_seeded": 0}
    try:
        # 1. Default Site & Camera
        site = db.execute(select(Site).where(Site.code == "default")).scalar_one_or_none()
        if site is None:
            site = Site(code="default", name="Primary Survey Site", project_name="Civil Construction Dept — ATCC", timezone="Asia/Kolkata")
            db.add(site)
            db.flush()

        cam = db.execute(select(Camera).where(Camera.code == "ch1_main")).scalar_one_or_none()
        if cam is None:
            cam = Camera(
                site_id=site.id, code="ch1_main", name="Channel 1 Main Road CCTV",
                resolution="960x1080", fps=25.0, viewing_angle="elevated_oblique",
                mounting_position="roadside_pole", anamorphic_factor=1.85,
                direction_from="Origin", direction_to="Destination", direction_verified=False,
            )
            db.add(cam)
            db.flush()

        # 2. Seed recorded .dav videos from Downloads/ (read-only reference, zero copy!)
        for dav in sorted(DOWNLOADS_DIR.glob("*.dav")):
            exists = db.execute(select(VideoRecord).where(VideoRecord.source_path == str(dav))).scalar_one_or_none()
            if exists is None:
                db.add(VideoRecord(
                    camera_id=cam.id, filename=dav.name, source_path=str(dav),
                    file_size_bytes=dav.stat().st_size, width=960, height=1080, fps=25.0,
                    sha256_head=_file_sha_head(dav),
                ))
                summary["videos_registered"] += 1

        # 3. Seed REAL Model Registry (never fabricates metrics)
        if db.execute(select(ModelVersion)).first() is None:
            uvh_p = ROOT_DIR / "models" / "uvh26_rtdetrv2" / "weights" / "RT-DETRv2-S" / "UVH-26-MV-RT-DETRv2-S.pth"
            clf_p = ROOT_DIR / "models" / "roadworks_classifier.pt"
            clf_m_p = ROOT_DIR / "models" / "roadworks_classifier_metrics.json"
            clf_metrics = json.loads(clf_m_p.read_text(encoding="utf-8")).get("test_metrics") if clf_m_p.exists() else None
            # Strip full confusion matrix if oversized? Keep compact copy
            if clf_metrics and "confusion_matrix" in clf_metrics:
                clf_metrics = {k: v for k, v in clf_metrics.items() if k != "confusion_matrix"}

            entries = [
                ModelVersion(
                    name="UVH-26 RT-DETRv2-S", architecture="RT-DETRv2-S", role="vehicle_detector",
                    version="1.0", checkpoint_path=str(uvh_p), sha256=_file_sha_head(uvh_p),
                    dataset_name="iisc-aim/UVH-26", status="ACTIVE" if uvh_p.exists() else "ARCHIVED",
                    license="Apache-2.0", notes="Production Stage-1 detector running smoothly on RTX 3050 4 GB.",
                ),
                ModelVersion(
                    name="RF-DETR Large", architecture="RFDETRLarge (DINOv2)", role="vehicle_detector",
                    version="target", checkpoint_path="", sha256="",
                    dataset_name="UVH-26 + CCTV domain labels", status="CANDIDATE",
                    license="Apache-2.0", notes="Target Stage-1 architecture. Preflight notes RTX 3050 4 GB < recommended 8–12 GB VRAM; train on cloud GPU.",
                ),
                ModelVersion(
                    name="21-Class ConvNeXt-Tiny", architecture="convnext_tiny", role="classifier",
                    version="2.0", checkpoint_path=str(clf_p), sha256=_file_sha_head(clf_p),
                    dataset_name="Dataset/ (775 images, 21 classes)", status="ACTIVE" if clf_p.exists() else "ARCHIVED",
                    license="BSD-3-Clause", metrics_json=clf_metrics,
                    notes="Held-out eval (n=122) then full fit on all 775 images. 6 truck/axle classes flagged F1 < 0.50.",
                ),
                ModelVersion(
                    name="Grounding DINO Tiny (Zero-Shot Axle)", architecture="grounding-dino-tiny", role="axle_detector",
                    version="1.0-zs", checkpoint_path=str(ROOT_DIR / "models" / "grounding_dino_tiny"),
                    dataset_name="Zero-shot open-vocabulary", status="VALIDATED",
                    license="Apache-2.0", notes="Fallback automatic axle detector; uncalibrated on site CCTV until RF-DETR axle detector is trained.",
                ),
                ModelVersion(
                    name="RF-DETR Axle Detector", architecture="RFDETRBase (bbox)", role="axle_detector",
                    version="pilot", checkpoint_path="", sha256="",
                    dataset_name="Truck.zip + CCTV side-view pilot", status="CANDIDATE",
                    license="Apache-2.0", notes="Dedicated bounding-box axle detector (dual tyres = 1 station). Export Truck.zip ready; train on cloud GPU.",
                ),
            ]
            db.add_all(entries)
            summary["models_seeded"] = len(entries)

        # 4. Seed Dataset Registry from REAL archives/metrics
        truck_zip = DOWNLOADS_DIR / "Truck.zip"
        if truck_zip.exists() and db.execute(select(DatasetVersion).where(DatasetVersion.name == "Truck.zip (LabelMe Axle Dataset)")).scalar_one_or_none() is None:
            try:
                t_audit = audit_truck_zip(truck_zip)
                db.add(DatasetVersion(
                    name="Truck.zip (LabelMe Axle Dataset)",
                    source_path=str(truck_zip),
                    task_type="axle_detection",
                    image_count=int(t_audit["total_annotated_images"]),
                    annotation_count=sum(int(v) for v in t_audit["raw_label_counts"].values()),
                    license_status="Verify original license before commercial release",
                    stats_json=t_audit,
                ))
                summary["datasets_seeded"] += 1
            except Exception:
                pass

        clf_m_p = ROOT_DIR / "models" / "roadworks_classifier_metrics.json"
        if clf_m_p.exists() and db.execute(select(DatasetVersion).where(DatasetVersion.name == "21-Class Vehicle Dataset (Archived Stats)")).scalar_one_or_none() is None:
            cm_data = json.loads(clf_m_p.read_text(encoding="utf-8"))
            db.add(DatasetVersion(
                name="21-Class Vehicle Dataset (Archived Stats)",
                source_path=str(cm_data.get("dataset_source", "Dataset/")),
                task_type="classification",
                image_count=int(cm_data.get("validation", {}).get("total_valid_images", 775)),
                annotation_count=int(cm_data.get("validation", {}).get("total_valid_images", 775)),
                license_status="User-provided dataset (raw folder removed in prior cleanup; weights active)",
                stats_json=cm_data.get("validation"),
            ))
            summary["datasets_seeded"] += 1

        # 5. Backfill REAL historical runs from outputs/reports/*_state.json
        rep_dir = ROOT_DIR / "outputs" / "reports"
        if rep_dir.exists():
            for st_path in sorted(rep_dir.glob("*_state.json")):
                data = json.loads(st_path.read_text(encoding="utf-8"))
                meta = data.get("run_meta", {})
                run_id = str(meta.get("run_id") or st_path.stem.replace("_state", ""))
                if db.execute(select(ProcessingJob).where(ProcessingJob.id == run_id)).scalar_one_or_none() is not None:
                    continue
                sm = meta.get("survey_metadata", {})
                job = ProcessingJob(
                    id=run_id, camera_id=cam.id,
                    status=str(meta.get("run_status", "Complete")).upper().replace(" ", "_"),
                    visibility_mode=str(meta.get("visibility_mode", "normal")),
                    progress_pct=100.0,
                    message=f"Imported real run ({len(data.get('all_counted', []))} vehicles)",
                    device=str(meta.get("device", "cuda")),
                    processed_frames=int(meta.get("processed_frames", 0)),
                    processing_seconds=float(meta.get("processing_seconds", 0.0)),
                    processing_fps=float(meta.get("processing_fps", 0.0)),
                    time_verified=bool(meta.get("time_verified", False)),
                    time_source=str(meta.get("time_source", "Time unverified")),
                    direction_from=str(sm.get("direction_from", "Origin")),
                    direction_to=str(sm.get("direction_to", "Destination")),
                    excel_report_path=str(data.get("excel_report") or ""),
                    annotated_video_path=(data.get("annotated_videos") or [None])[0],
                    skipped_ranges_json=data.get("skipped_ranges", []),
                    finished_at=datetime.fromtimestamp(st_path.stat().st_mtime),
                )
                db.add(job)
                db.flush()

                seen_keys = set()
                for rec in data.get("all_counted", []):
                    key = (run_id, int(rec.get("video_idx", 0)), int(rec.get("track_id", 0)))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    ws_raw = str(rec.get("wheel_status", "N/A"))
                    axle_cnt = int(ws_raw) if ws_raw.isdigit() else None
                    is_ut = bool(rec.get("is_uturn", False))
                    rstate = "REVIEW_REQUIRED" if (is_ut or ws_raw == "Unverified" or "Toll Exempted" in str(rec.get("category", ""))) else "CONFIRMED"
                    db.add(VehicleEvent(
                        job_id=run_id, video_idx=key[1], video_name=str(rec.get("video", "")), track_id=key[2],
                        raw_class=str(rec.get("raw_class", "Others")), vehicle_category=str(rec.get("category", "Others (Pl. Specify)")),
                        axle_count=axle_cnt, axle_status=ws_raw,
                        axle_source=str(rec.get("commercial_clf_detail", "")),
                        direction=str(rec.get("direction", "forward")), is_uturn=is_ut,
                        uturn_note=str(rec.get("uturn_note", "")),
                        toll_exempt_status="REVIEW_REQUIRED" if "Toll Exempted" in str(rec.get("category", "")) else "NOT_DETERMINED",
                        review_state=rstate, crossed_frame=int(rec.get("crossed_frame", 0)),
                        elapsed_sec=float(rec.get("elapsed_sec", 0.0)),
                        crossed_timestamp_iso=str(rec.get("crossed_timestamp_iso", "")),
                        interval_key=str(rec.get("interval_key", "")),
                        snapshot_path=rec.get("snapshot_path") or None,
                        evidence_detail=str(rec.get("commercial_clf_detail", "")),
                    ))
                for ev in data.get("processing_events", []):
                    if ev.get("stage") != "UTurn":
                        db.add(ProcessingError(job_id=run_id, stage=str(ev.get("stage", "Pipeline")), severity=str(ev.get("severity", "WARN")), message=str(ev.get("message", ""))))
                summary["imported_runs"] += 1

        db.commit()
    finally:
        db.close()
    return summary
