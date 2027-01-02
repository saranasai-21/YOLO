"""Automated verification suite for the ATCC Indian CCTV Traffic Intelligence Platform v4."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.app.database.models import ManualReviewLog, ProcessingJob, Site, VehicleEvent
from backend.app.database.session import Base
from backend.main import app
from ml.axle_geometry.geometry import aggregate_track_axles, cluster_axle_stations
from ml.dataset.truck_zip_converter import audit_truck_zip, deduplicate_axle_annotations
from ml.tracking.tracker import detect_sustained_uturn
from ml.vehicle_detection.rfdetr_detector import check_rfdetr_large_feasibility


def test_truck_zip_deduplicate_axle_prevents_double_counting() -> None:
    # Two constituent Axle boxes inside one Tandem group box -> MUST count as 2 (NOT 4!)
    axles = [(100.0, 200.0, 140.0, 260.0), (150.0, 200.0, 190.0, 260.0)]
    tandems = [(95.0, 195.0, 195.0, 265.0)]
    kept, count, stats = deduplicate_axle_annotations(axles, tandems, [])
    assert len(kept) == 2
    assert count == 2
    assert stats["suppressed_group_annotations"] == 1
    assert stats["fallback_unexpanded_groups"] == 0


def test_truck_zip_fallback_when_no_constituent_axles() -> None:
    # Only a Tridem group box without constituent Axle boxes -> count as 3
    kept, count, stats = deduplicate_axle_annotations([], [], [(200.0, 200.0, 360.0, 270.0)])
    assert len(kept) == 0
    assert count == 3
    assert stats["fallback_unexpanded_groups"] == 1


def test_truck_zip_real_archive_audit_if_present() -> None:
    zp = Path(r"C:\Users\Sarana Sai Bagadi\Downloads\Truck.zip")
    if not zp.exists():
        pytest.skip("Truck.zip not present on host")
    report = audit_truck_zip(zp)
    assert report["total_annotated_images"] == 727
    assert report["suppressed_group_overlaps"] > 0


def test_sustained_uturn_rejects_jitter_and_single_frame_snap() -> None:
    ref_s, ref_e = (0.0, 300.0), (960.0, 300.0)
    # Single-frame bounding-box clipping snap at end of straight trajectory
    straight_snap = [(100.0 + i * 10.0, 200.0 + i * 10.0) for i in range(10)] + [(110.0, 210.0)]
    is_ut, _, _, _ = detect_sustained_uturn(straight_snap, ref_s, ref_e)
    assert is_ut is False

    # Short jitter back and forth
    jitter = [(200.0, 300.0 + (4.0 if i % 2 == 0 else -4.0)) for i in range(14)]
    is_ut2, _, _, _ = detect_sustained_uturn(jitter, ref_s, ref_e)
    assert is_ut2 is False


def test_sustained_uturn_detects_genuine_reversal() -> None:
    ref_s, ref_e = (0.0, 300.0), (960.0, 300.0)
    leg1 = [(200.0, 100.0 + i * 15.0) for i in range(7)]  # down to y=190
    leg2 = [(230.0, 190.0 - i * 15.0) for i in range(1, 8)]  # back up to y=85
    is_ut, final_dir, ang, _ = detect_sustained_uturn(leg1 + leg2, ref_s, ref_e)
    assert is_ut is True
    assert ang >= 135.0
    # For line (0,300)->(960,300), signed distance is (300 - y), so moving up (190->85) increases s -> "forward"
    assert final_dir == "forward"


def test_axle_geometry_clusters_dual_tyres_and_aggregates_honestly() -> None:
    # Dual tyres close together (x=100 & x=112) collapse into 1 station; rear axle at x=300 -> 2 stations total
    boxes = np.array([
        [90, 180, 110, 230],
        [102, 182, 122, 232],
        [290, 180, 330, 235],
    ], dtype=np.float32)
    stations = cluster_axle_stations(boxes, crop_w=420, crop_h=260)
    assert len(stations) == 2

    # Roof box / windshield false positive (cy < 0.42 * crop_h) must be ignored
    noisy = np.vstack([boxes, np.array([[150, 10, 210, 50]], dtype=np.float32)])
    assert len(cluster_axle_stations(noisy, crop_w=420, crop_h=260)) == 2

    # Disagreement across frames -> REVIEW_REQUIRED
    dis = aggregate_track_axles([
        {"station_count": 2, "confidence": 0.8},
        {"station_count": 3, "confidence": 0.8},
    ])
    assert dis["review_state"] == "REVIEW_REQUIRED"

    # Clear agreement -> CONFIRMED
    ok = aggregate_track_axles([
        {"station_count": 3, "confidence": 0.85},
        {"station_count": 3, "confidence": 0.78},
        {"station_count": 3, "confidence": 0.90},
    ])
    assert ok["review_state"] == "CONFIRMED"
    assert ok["axle_count"] == 3
    assert ok["axle_category"] == "3-Axle Truck"


def test_rfdetr_large_preflight_honest_on_local_gpu() -> None:
    pf = check_rfdetr_large_feasibility()
    assert "RF-DETR Large" in pf["architecture"]
    assert "recommended_vram_gb" in pf
    if pf["vram_gb"] < 8.0:
        assert pf["fits_local_gpu_comfortably"] is False
        assert "APPROVAL" in pf["status"] or "CLOUD" in pf["status"]


def test_canonical_event_unique_constraint_and_audit_trail(tmp_path: Path) -> None:
    db_file = tmp_path / "test_dedup.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", future=True)
    Base.metadata.create_all(eng)
    Session = sessionmaker(bind=eng, future=True)

    with Session() as db:
        db.add(Site(code="S1", name="Test Site"))
        db.add(ProcessingJob(id="job_t1", status="COMPLETE"))
        db.commit()

        ev1 = VehicleEvent(job_id="job_t1", video_idx=0, track_id=42, vehicle_category="Bus", direction="forward")
        db.add(ev1)
        db.commit()

        # Duplicate physical track crossing in same job+video must raise IntegrityError
        db.add(VehicleEvent(job_id="job_t1", video_idx=0, track_id=42, vehicle_category="Bus", direction="forward"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        db.add(ManualReviewLog(event_id=ev1.id, reviewer="qa", field_changed="vehicle_category", old_value="Bus", new_value="Minibus", reason="check"))
        db.commit()
        assert db.query(ManualReviewLog).count() == 1


def test_v1_api_endpoints_and_reconciliation() -> None:
    with TestClient(app) as client:
        assert client.get("/api/cctv-traffic/v1/health").status_code == 200
        ov = client.get("/api/cctv-traffic/v1/overview")
        assert ov.status_code == 200
        ov_j = ov.json()
        assert "kpis" in ov_j

        assert client.get("/api/cctv-traffic/v1/sites").status_code == 200
        assert client.get("/api/cctv-traffic/v1/cameras").status_code == 200
        assert client.get("/api/cctv-traffic/v1/videos").status_code == 200
        assert client.get("/api/cctv-traffic/v1/datasets").status_code == 200
        assert client.get("/api/cctv-traffic/v1/models").status_code == 200
        assert client.get("/api/cctv-traffic/v1/system").status_code == 200
        assert client.get("/api/cctv-traffic/v1/settings").status_code == 200
        assert client.get("/api/cctv-traffic/v1/reviews/audit").status_code == 200

        active = ov_j.get("active_job")
        if active:
            jid = active["id"]
            rec = client.get(f"/api/cctv-traffic/v1/reports/{jid}/reconcile")
            assert rec.status_code == 200
            assert rec.json()["reconciled"] is True

            csv_r = client.get(f"/api/cctv-traffic/v1/reports/{jid}/csv")
            assert csv_r.status_code == 200
            assert "event_id,job_id,track_id" in csv_r.text

            evs = client.get(f"/api/cctv-traffic/v1/events?job_id={jid}&page_size=5")
            assert evs.status_code == 200
            assert evs.json()["total"] == active["total_events"] + ov_j["kpis"]["rejected"]  # totals leave out rejected ones
