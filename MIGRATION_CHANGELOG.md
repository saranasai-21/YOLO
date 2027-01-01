# Migration Changelog (Pre-v4 -> Integrated ATCC Vehicle Intelligence Platform)

## Recovery Baseline
- **Timestamp:** 2026-12-31
- **Source backup:** `artifacts/backups/pre_v4_source/` (full copy of `frontend/`, `backend/`, `scripts/`, `config.yaml`, `requirements.txt`, `run_app.bat`, `run_app.ps1`, `README.md`)
- **Protected file hashes:** `artifacts/backups/migration_baseline.json` (10 original templates, model checkpoints, `.dav` videos, `Truck.zip`)
- **Previous Python freeze:** `artifacts/backups/pip_freeze_pre_v4.txt` (93 packages)
- **Zero original `.dav` videos, `Truck.zip`, Excel templates, or model weights deleted or modified.**

## Root Cause Found: `run_0e69a67a29` False-Positive U-Turns (226 / 1,102 = 20.5%)
- Old `_reconnect()` stitched lost departing tracks to newly entering opposite-direction vehicles within `95px / 20 frames` with NO velocity/heading compatibility check.
- Bounding-box bottom-edge clipping / occlusion shifted centroids backward `> 28px` across 1–2 frames, triggering instant `~163°` fake U-turns even on Buses & Trucks.
- Fixed in `ml/tracking/tracker.py`: heading-compatible ID reconnection, EMA trajectory smoothing, minimum sustained reversal duration (`>= 4` consecutive forward frames then `>= 4` consecutive reversed frames), minimum net reversal distance, and `REVIEW_REQUIRED` flagging for ambiguous turns.

## Added / Upgraded Modules
- `ml/dataset/truck_zip_converter.py`: LabelMe `Truck.zip` parser (`727` images, `Truck`/`Axle`/`Tandem`/`Tridem`) with spatial deduplication preventing double-counting group boxes and constituent axles.
- `ml/tracking/tracker.py`: Tightened ByteTrack + 3-line crossing + heading-aware reconnection + smoothed U-turn detection.
- `ml/vehicle_detection/rfdetr_detector.py`: Apache-2.0 RF-DETR Large wrapper with honest local RTX 3050 4 GB VRAM preflight (never silently downsizes).
- `ml/axle_detection/rfdetr_axle_detector.py` & `ml/axle_geometry/geometry.py`: Separate RF-DETR axle-box detector + vehicle-relative oblique-camera axle station clustering.
- `backend/app/database/`: SQLAlchemy 2.x + SQLite WAL persistence + Alembic migration (`cctv_sites`, `cctv_cameras`, `cctv_videos`, `cctv_processing_jobs`, `cctv_vehicle_tracks`, `cctv_vehicle_events`, `cctv_axle_observations`, `cctv_manual_reviews`, `cctv_timestamp_corrections`, `cctv_dataset_versions`, `cctv_model_versions`, `cctv_processing_errors`, `cctv_checkpoints`).
- `backend/app/api/v1.py`: Full `/api/cctv-traffic/v1/` REST + SSE API + recorded-video range streaming & frame stepping + canonical CSV & preserved `Hourly Data.xlsx` / `Daily Data.xlsx` export & reconciliation.
- `frontend/`: Complete React + TypeScript + Vite + Tailwind + Recharts + TanStack Query + Lucide 14-view dark-first enterprise control-centre UI (recorded CCTV exclusively, zero RTSP, zero fake metrics).
- `backend/tracker.py`: Upgraded in place to reuse `ml/tracking/tracker.py` (`detect_sustained_uturn`, EMA trajectory smoothing, velocity-predicted heading-aware reconnection `55px / 10f`, and `review_state` tagging) while keeping full backward compatibility with `backend/pipeline.py`.
- `alembic.ini`, `backend/app/database/migrations/env.py`, `script.py.mako`: Added Alembic migration configuration bound to `backend.app.database.migrations_meta.target_metadata`.
- `tests/test_platform_v4.py`: Added automated pytest suite covering `Truck.zip` deduplication, sustained U-turn rejection/detection, dual-tyre axle station clustering, honest RF-DETR Large preflight, SQLite dedup constraints & audit logs, and `/api/cctv-traffic/v1/*` API reconciliation.
- `README.md`: Updated with v4 architecture, run commands, 14 views, test command, and honest hardware/model/licensing limitations.

## Verification Status (2026-12-31)
- **Frontend build:** `tsc --noEmit && vite build` exited `0` (`dist/assets/index-CUJznE3Y.js`, `2045` modules).
- **Database seed:** `artifacts/db/cctv_traffic.db` (SQLite WAL) — `4` videos, `3` jobs, `2,806` canonical events, `5` models, `2` datasets.
- **Original data preserved:** Zero original `.dav` files, `Truck.zip`, `Hourly Data.xlsx`, `Daily Data.xlsx`, or active model checkpoints deleted or overwritten.
