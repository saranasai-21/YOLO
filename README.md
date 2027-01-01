# ATCC Indian CCTV Vehicle Intelligence Platform (v4)

Enterprise-grade **recorded CCTV** traffic counting, classification, axle analysis, manual review, and auditable Excel reporting platform (`Hourly Data.xlsx` + `Daily Data.xlsx`).

> **Scope note:** This platform processes **recorded CCTV video files exclusively** (`.dav`, `.mp4`, `.avi`, `.mkv`, `.mov`). It contains no RTSP or live-camera streaming features.

## Architecture
- **`frontend/`**: React 18 + TypeScript + Vite + Tailwind CSS + Recharts + TanStack Query + Lucide Icons (**14 backend-connected views**, dark-first enterprise control centre with optional light theme toggle).
- **`backend/`**: FastAPI (`/api/cctv-traffic/v1/*`) + SQLAlchemy 2.x + SQLite WAL (`artifacts/db/cctv_traffic.db`) + Alembic migrations (`alembic.ini`, `backend/app/database/migrations/`) + background video-processing workers.
- **`ml/`**:
  - `ml/vehicle_detection/rfdetr_detector.py` — `RF-DETR Large` (Apache-2.0) wrapper with honest local RTX 3050 4 GB VRAM preflight (**never silently downsizes**).
  - `ml/axle_detection/rfdetr_axle_detector.py` & `ml/axle_geometry/geometry.py` — separate bounding-box-first axle detector + vehicle-relative dual-tyre station clustering + temporal consensus.
  - `ml/tracking/tracker.py` — hardened ByteTrack tracker (`HardenedVehicleTracker` & `detect_sustained_uturn`) with velocity-predicted heading-aware ID reconnection (`55px / 10f`) and EMA-smoothed sustained reversal check (wired into `backend/tracker.py` to fix the `226 / 1,102` = `20.5%` false-positive U-turn bug).
  - `ml/dataset/truck_zip_converter.py` — read-only `Truck.zip` LabelMe auditor & YOLO exporter with strict `Axle` vs `Tandem`/`Tridem` double-count prevention.
- **Preserved Production Baselines:**
  - `models/uvh26_rtdetrv2/` (`iisc-aim/UVH-26` RT-DETRv2-S, Apache-2.0)
  - `models/roadworks_classifier.pt` (21-class ConvNeXt-Tiny, BSD-3-Clause)
  - `models/grounding_dino_tiny/` (Grounding DINO Tiny, Apache-2.0)
- **Recovery Snapshot:** Full pre-v4 source backup at `artifacts/backups/pre_v4_source/`, SHA-256 baseline at `artifacts/backups/migration_baseline.json`, and Python freeze at `artifacts/backups/pip_freeze_pre_v4.txt`.

## Running the Platform
### 1. Start Backend + Built React Control Centre
Double-click `run_app.bat` or run:
```powershell
cd "$env:USERPROFILE\Downloads\YOLO"
.\run_app.ps1
```
Open **`http://127.0.0.1:8000`** in your browser. All runtime caches, bytecode, and temporary logs are automatically cleaned on exit.

### 2. Frontend Development / Rebuild (optional)
```powershell
cd "$env:USERPROFILE\Downloads\YOLO\frontend"
npm install
npm run build
```

### 3. Run Automated Verification Tests
```powershell
cd "$env:USERPROFILE\Downloads\YOLO"
.\.venv\Scripts\python.exe -m pytest tests/test_platform_v4.py -v
```

## 14 Integrated Views
1. **Overview** — Genuine SQLite KPIs, 15-min area trends, category donut, axle bars, direction split, warnings
2. **Video Library** — Upload `.dav`/`.mp4` recordings, metadata, SHA-256, disk check
3. **Video Processing** — Recorded-file frame scrubber (`-10/-1/+1/+10`), overlay toggles, `normal`/`foggy` modes, Start/Cancel job
4. **Camera Calibration** — Interactive HTML5 canvas on real frame to adjust 3 counting lines, OCR ROI, From/To
5. **Detection & Tracking** — Paginated canonical deduplicated vehicle events (`unique (job_id, video_idx, track_id)`)
6. **Axle Analysis** — Commercial/axle-applicable vehicles, snapshot evidence, temporal consensus
7. **Manual Review** — Queue + audit-logged correction form + immutable history table
8. **Traffic Analytics** — Category horizontal comparison + interval directional flow
9. **Hourly & Daily Reports** — Canonical reconciliation check, Hourly Excel download, CSV download, `Append to Daily Data.xlsx`, `Swap Directions`
10. **Dataset Management** — `Truck.zip` LabelMe deduplication stats & archived 21-class dataset coverage
11. **Model Registry** — Checkpoints, SHA-256, licenses, statuses (`ACTIVE`/`CANDIDATE`/`VALIDATED`/`ARCHIVED`), manual promotion only
12. **Processing Jobs** — Job history, live progress bars, swap directions, cancel
13. **System Health** — Real CPU/RAM/disk/GPU/VRAM + **RF-DETR Large 4 GB VRAM preflight**
14. **Settings** — Active `config.yaml` thresholds and metadata

## Model Weights & Dataset Placement
Model weights (`*.pt`, `*.pth`, `*.safetensors`, totaling `~1.16 GB`) and raw datasets/recordings are intentionally excluded from Git to stay within GitHub's `100 MB` file limit and free LFS quota. Place them locally at:

| Asset | Local Path | Source |
|---|---|---|
| `UVH-26` RT-DETRv2-S (`307.7 MB`) | `models/uvh26_rtdetrv2/weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth` | Auto-downloaded from Hugging Face `iisc-aim/UVH-26` (Apache-2.0) |
| `Grounding DINO Tiny` (`657.4 MB`) | `models/grounding_dino_tiny/` | Auto-downloaded from Hugging Face `IDEA-Research/grounding-dino-tiny` (Apache-2.0) |
| `RF-DETR Small` Axle Detector (`121.6 MB`) | `models/rfdetr_axle_best.pth` | Train via `python -m ml.training.train_rfdetr_axle` (metrics & confusion matrix tracked in `models/`) |
| 21-Class ConvNeXt-Tiny (`106.3 MB`) | `models/roadworks_classifier.pt` | Train via `scripts/train_dataset_21.py` |
| Axle COCO Dataset (`500 MB`) | `data/truck_axle_coco/` | Generate via `python -m ml.dataset.prepare_truck_coco` from `Downloads\Truck` |

To publish trained weights as a GitHub Release attachment instead of LFS:
```powershell
gh release create v4.0-weights models/rfdetr_axle_best.pth models/roadworks_classifier.pt --title "Trained Weights v4.0" --notes "ATCC axle & vehicle classifier checkpoints"
```

## Known Limitations (Honest Status)
- **Local GPU VRAM:** NVIDIA RTX 3050 Laptop GPU (`4.0 GB` VRAM) is below the recommended `8–12 GB+` VRAM for full-resolution `RF-DETR Large` inference/training. Use a cloud NVIDIA GPU for `RF-DETR Large` training or explicitly approve any architecture change.
- **Auxiliary Dataset Licensing:** Verify original `Truck.zip` Image Dataset license terms prior to commercial deployment.
- **Historical 21-Class ConvNeXt-Tiny Metrics:** Test accuracy `63.93%` (`n=122`); `6/21` truck/axle classes scored `< 0.50` F1 and require additional labelled CCTV samples before confirmation without human review.
- **No Fabricated Accuracy:** Existing `run_0e69a67a29` counts (`1,102` vehicles) were produced by the legacy tracker (`226` flagged U-turns) before the `ml/tracking/tracker.py` hardening; re-running footage with the updated tracker is required to measure the updated U-turn rate.
