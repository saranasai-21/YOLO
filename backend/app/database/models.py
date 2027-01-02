"""Canonical SQLAlchemy models for ATCC Traffic Intelligence Platform."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.session import Base


class Site(Base):
    __tablename__ = "cctv_sites"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    project_name: Mapped[str] = mapped_column(String(255), default="")
    location: Mapped[str] = mapped_column(String(255), default="")
    chainage: Mapped[str] = mapped_column(String(100), default="")
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Camera(Base):
    __tablename__ = "cctv_cameras"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    site_id: Mapped[int] = mapped_column(ForeignKey("cctv_sites.id"), index=True)
    code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    resolution: Mapped[str] = mapped_column(String(40), default="960x1080")
    fps: Mapped[float] = mapped_column(Float, default=25.0)
    viewing_angle: Mapped[str] = mapped_column(String(64), default="elevated_oblique")
    mounting_position: Mapped[str] = mapped_column(String(120), default="roadside_pole")
    anamorphic_factor: Mapped[float] = mapped_column(Float, default=1.85)
    direction_from: Mapped[str] = mapped_column(String(120), default="Origin")
    direction_to: Mapped[str] = mapped_column(String(120), default="Destination")
    direction_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    calibration_version: Mapped[int] = mapped_column(Integer, default=1)
    road_zone_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    counting_lines_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    ocr_roi_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class VideoRecord(Base):
    __tablename__ = "cctv_videos"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[Optional[int]] = mapped_column(ForeignKey("cctv_cameras.id"), nullable=True, index=True)
    filename: Mapped[str] = mapped_column(String(255), index=True)
    source_path: Mapped[str] = mapped_column(Text)
    remuxed_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    fps: Mapped[float] = mapped_column(Float, default=25.0)
    total_frames: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    recorded_start_iso: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    ocr_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    sha256_head: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ProcessingJob(Base):
    __tablename__ = "cctv_processing_jobs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    video_id: Mapped[Optional[int]] = mapped_column(ForeignKey("cctv_videos.id"), nullable=True, index=True)
    camera_id: Mapped[Optional[int]] = mapped_column(ForeignKey("cctv_cameras.id"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(48), default="QUEUED", index=True)
    visibility_mode: Mapped[str] = mapped_column(String(24), default="normal")
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    device: Mapped[str] = mapped_column(String(32), default="cuda")
    processed_frames: Mapped[int] = mapped_column(Integer, default=0)
    processing_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    processing_fps: Mapped[float] = mapped_column(Float, default=0.0)
    time_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    time_source: Mapped[str] = mapped_column(String(120), default="Time unverified")
    direction_from: Mapped[str] = mapped_column(String(120), default="Origin")
    direction_to: Mapped[str] = mapped_column(String(120), default="Destination")
    direction_swapped: Mapped[bool] = mapped_column(Boolean, default=False)
    excel_report_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    csv_report_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    annotated_video_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    skipped_ranges_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class VehicleEvent(Base):
    """Canonical source of truth — strictly deduplicated per (job_id, track_id)."""
    __tablename__ = "cctv_vehicle_events"
    __table_args__ = (
        UniqueConstraint("job_id", "video_idx", "track_id", name="uq_job_video_track"),
        Index("ix_events_job_interval", "job_id", "interval_key"),
        Index("ix_events_review_state", "review_state"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("cctv_processing_jobs.id", ondelete="CASCADE"), index=True)
    video_idx: Mapped[int] = mapped_column(Integer, default=0)
    video_name: Mapped[str] = mapped_column(String(255), default="")
    track_id: Mapped[int] = mapped_column(Integer)
    raw_class: Mapped[str] = mapped_column(String(80), default="Others")
    vehicle_category: Mapped[str] = mapped_column(String(120), index=True)
    axle_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    axle_status: Mapped[str] = mapped_column(String(48), default="N/A")
    axle_source: Mapped[str] = mapped_column(String(120), default="")
    direction: Mapped[str] = mapped_column(String(16), default="forward", index=True)
    is_uturn: Mapped[bool] = mapped_column(Boolean, default=False)
    uturn_note: Mapped[str] = mapped_column(String(255), default="")
    toll_exempt_status: Mapped[str] = mapped_column(String(48), default="NOT_DETERMINED")
    review_state: Mapped[str] = mapped_column(String(24), default="CONFIRMED")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    crossed_frame: Mapped[int] = mapped_column(Integer, default=0)
    elapsed_sec: Mapped[float] = mapped_column(Float, default=0.0)
    crossed_timestamp_iso: Mapped[str] = mapped_column(String(64), default="")
    interval_key: Mapped[str] = mapped_column(String(64), default="")
    snapshot_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence_detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ManualReviewLog(Base):
    """Immutable human-correction audit trail preserving original model predictions."""
    __tablename__ = "cctv_manual_reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("cctv_vehicle_events.id", ondelete="CASCADE"), index=True)
    reviewer: Mapped[str] = mapped_column(String(120), default="operator")
    field_changed: Mapped[str] = mapped_column(String(64))
    old_value: Mapped[str] = mapped_column(Text, default="")
    new_value: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TimestampCorrection(Base):
    __tablename__ = "cctv_timestamp_corrections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("cctv_processing_jobs.id", ondelete="CASCADE"), index=True)
    original_start_iso: Mapped[str] = mapped_column(String(64), default="")
    corrected_start_iso: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class DatasetVersion(Base):
    __tablename__ = "cctv_dataset_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), unique=True)
    source_path: Mapped[str] = mapped_column(Text)
    task_type: Mapped[str] = mapped_column(String(48), default="classification")
    image_count: Mapped[int] = mapped_column(Integer, default=0)
    annotation_count: Mapped[int] = mapped_column(Integer, default=0)
    license_status: Mapped[str] = mapped_column(String(160), default="Verify before commercial release")
    stats_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ModelVersion(Base):
    __tablename__ = "cctv_model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160))
    architecture: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(48), index=True)  # vehicle_detector / axle_detector / classifier
    version: Mapped[str] = mapped_column(String(64), default="v1")
    checkpoint_path: Mapped[str] = mapped_column(Text, default="")
    sha256: Mapped[str] = mapped_column(String(80), default="")
    dataset_name: Mapped[str] = mapped_column(String(160), default="")
    status: Mapped[str] = mapped_column(String(24), default="CANDIDATE")  # ACTIVE / CANDIDATE / VALIDATED / ARCHIVED
    license: Mapped[str] = mapped_column(String(120), default="")
    metrics_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ProcessingError(Base):
    __tablename__ = "cctv_processing_errors"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[Optional[str]] = mapped_column(ForeignKey("cctv_processing_jobs.id", ondelete="CASCADE"), nullable=True, index=True)
    stage: Mapped[str] = mapped_column(String(80))
    severity: Mapped[str] = mapped_column(String(24), default="WARN")
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Survey(Base):
    """One survey place, usually 7 days of recordings from the same camera."""
    __tablename__ = "cctv_surveys"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160))
    project_name: Mapped[str] = mapped_column(String(255), default="")
    location: Mapped[str] = mapped_column(String(255), default="")
    chainage: Mapped[str] = mapped_column(String(100), default="")
    direction_from: Mapped[str] = mapped_column(String(120), default="")
    direction_to: Mapped[str] = mapped_column(String(120), default="")
    days_planned: Mapped[int] = mapped_column(Integer, default=7)
    layout_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # road and lines the user last approved
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class SurveyDay(Base):
    """One day folder. READY -> RUNNING (or PAUSED) -> REVIEW -> DONE"""
    __tablename__ = "cctv_survey_days"
    __table_args__ = (UniqueConstraint("survey_id", "day_no", name="uq_survey_day"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    survey_id: Mapped[int] = mapped_column(ForeignKey("cctv_surveys.id", ondelete="CASCADE"), index=True)
    day_no: Mapped[int] = mapped_column(Integer)
    folder: Mapped[str] = mapped_column(Text, default="")
    weather: Mapped[str] = mapped_column(String(40), default="")
    status: Mapped[str] = mapped_column(String(24), default="READY", index=True)
    layout_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)   # road and lines used by all videos of the day
    review_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)   # {"ids": [...], "flagged": n}
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class SurveyVideo(Base):
    """One recording of a day. WAITING -> RUNNING -> DONE or FAILED; SKIPPED when the user leaves it out."""
    __tablename__ = "cctv_survey_videos"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    day_id: Mapped[int] = mapped_column(ForeignKey("cctv_survey_days.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    source_path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    start_iso: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    time_source: Mapped[str] = mapped_column(String(16), default="")  # name, clock (read from the picture) or user
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    clock_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)  # power breaks: [[second in the file, seconds the clock jumped in all], ...]
    status: Mapped[str] = mapped_column(String(16), default="WAITING", index=True)
    message: Mapped[str] = mapped_column(Text, default="")
    job_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
