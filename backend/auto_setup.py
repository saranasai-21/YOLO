"""Automatic setup detector from an initial sample of CCTV video.

Derives automatically without requiring user input:
1. Active Road Zone polygon (from moving vehicle footprints, excluding parked cars)
2. Travel direction(s) ("positive", "negative", or "both")
3. Counting Line placed perpendicular to dominant traffic flow
4. Burned-in Timestamp OCR region & multi-frame reconciled start date/time
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.detector import RTDETRv2Detector
from backend.ocr_timestamp import TimestampOCR, parse_filename_datetime
from backend.video_utils import PrefetchCapture
from backend.tracker import Point, VehicleTracker, signed_distance_to_line

logger = logging.getLogger(__name__)


def _clip_line_to_bbox(
    center: Tuple[float, float],
    tangent: Tuple[float, float],
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> Tuple[Point, Point]:
    """Intersect line center + t*tangent with rectangle [xmin, xmax] x [ymin, ymax]."""
    cx, cy = center
    tx, ty = tangent
    ts: List[float] = []
    if abs(tx) > 1e-6:
        for xb in (xmin, xmax):
            t = (xb - cx) / tx
            y = cy + t * ty
            if ymin - 1e-3 <= y <= ymax + 1e-3:
                ts.append(t)
    if abs(ty) > 1e-6:
        for yb in (ymin, ymax):
            t = (yb - cy) / ty
            x = cx + t * tx
            if xmin - 1e-3 <= x <= xmax + 1e-3:
                ts.append(t)
    if len(ts) < 2:
        return (xmin, cy), (xmax, cy)
    t_min, t_max = min(ts), max(ts)
    return (
        (float(np.clip(cx + t_min * tx, xmin, xmax)), float(np.clip(cy + t_min * ty, ymin, ymax))),
        (float(np.clip(cx + t_max * tx, xmin, xmax)), float(np.clip(cy + t_max * ty, ymin, ymax))),
    )


def detect_initial_setup(
    cfg: Dict[str, Any],
    video_path: str | Path,
    fps: float,
    detector: RTDETRv2Detector,
    ocr: TimestampOCR,
    user_ocr_roi: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Inspect initial video sample to derive road polygon, line, direction, and OCR timestamp."""
    acfg = cfg.get("automation", {})
    tcfg = cfg.get("tracking", {})
    sample_seconds = float(acfg.get("sample_seconds", 10.0))
    step = max(1, int(acfg.get("sample_step_frames", 5)))
    min_tracks = int(acfg.get("min_moving_tracks_for_road", 2))
    pad_px = float(acfg.get("road_padding_px", 45.0))
    fallback_y_ratio = float(acfg.get("fallback_line_y_ratio", 0.55))
    min_disp = float(tcfg.get("min_displacement_px", 35.0))

    cap = PrefetchCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for auto-setup: {video_path}")
    ok, first_frame = cap.read()

    if first_frame is None:
        cap.release()
        raise ValueError(f"No readable frames in {video_path}")

    h, w = first_frame.shape[:2]

    temp_tracker = VehicleTracker(
        cfg,
        line_start=(0.0, h * fallback_y_ratio),
        line_end=(float(w), h * fallback_y_ratio),
        direction="both",
        fps=max(1.0, fps / step),
        road_zone=None,
        min_consecutive_frames=1,
    )

    track_footprints: Dict[int, List[Tuple[float, float]]] = {}

    def _run_sample_slice(pairs: List[Tuple[int, np.ndarray]]) -> None:
        if not pairs:
            return
        dets = detector.detect_batch([f for _, f in pairs])
        for (f_idx, _), det in zip(pairs, dets):
            active, _ = temp_tracker.update(det, f_idx)
            for st in active:
                if st.last_bbox is not None:
                    x1, y1, x2, y2 = st.last_bbox
                    track_footprints.setdefault(st.track_id, []).extend([
                        (float(x1), float(y2)),
                        (float(x2), float(y2)),
                        (float((x1 + x2) * 0.5), float((y1 + y2) * 0.5)),
                    ])

    # Watch until enough vehicles have driven through the whole view. On a quiet road the first seconds only
    # show vehicles far away, and the road would then be taken for a small patch in the distance.
    through_px = float(acfg.get("through_vehicle_ratio", 0.35)) * float(np.hypot(w, h))
    min_through = int(acfg.get("min_through_vehicles", 2))
    max_seconds = max(sample_seconds, float(acfg.get("max_sample_seconds", 180.0)))
    chunk = max(1, int(round(5.0 * max(fps, 1.0) / step)))  # five seconds at a time
    moving_tracks: List[Any] = []
    through: List[Any] = []
    pairs: List[Tuple[int, np.ndarray]] = [(0, first_frame)]
    idx, more = 1, True
    while more:
        ok, frame = cap.read()
        more = ok and frame is not None and idx < max_seconds * max(fps, 1.0)
        if more and idx % step == 0:
            pairs.append((idx, frame))
        idx += 1
        if len(pairs) < chunk and more:
            continue
        _run_sample_slice(pairs)
        pairs = []
        moving_tracks = [
            st for st in temp_tracker.tracks.values()
            if st.displacement_px() >= min_disp and st.first_centroid and st.last_centroid
        ]
        through = [st for st in moving_tracks if st.displacement_px() >= through_px]
        if idx >= sample_seconds * fps and len(moving_tracks) >= min_tracks and len(through) >= min_through:
            break
    cap.release()
    logger.info("Auto-setup watched %.0f s: %d moving, %d through the view", idx / max(fps, 1.0), len(moving_tracks), len(through))

    if len(moving_tracks) >= min_tracks:
        # 1. Build active road zone convex hull from moving vehicle footprints only (skips parked cars)
        pts: List[Tuple[float, float]] = []
        vecs: List[Tuple[float, float]] = []
        # Headlight glare and shaking leaves only move a little; leave them out once real trips were seen
        trips = [st for st in moving_tracks if st.displacement_px() >= 0.5 * through_px] if len(through) >= min_through else moving_tracks
        for st in trips:
            pts.extend(track_footprints.get(st.track_id, []))
            dx = st.last_centroid[0] - st.first_centroid[0]
            dy = st.last_centroid[1] - st.first_centroid[1]
            vecs.append((dx, dy))

        # Expand hull generously AND project the lower edge down to the bottom of the frame
        # so the foreground road (often missed during a 10s sample) is never sliced off!
        eff_pad = max(pad_px, 110.0)
        pts_arr = np.array(pts, dtype=np.float32)
        hull = cv2.convexHull(pts_arr).reshape(-1, 2)
        center = np.mean(hull, axis=0)
        expanded: List[Point] = []
        for px, py in hull:
            vx, vy = px - center[0], py - center[1]
            norm = float(np.hypot(vx, vy)) or 1.0
            nx = float(np.clip(px + (vx / norm) * eff_pad, 0.0, float(w)))
            ny = float(np.clip(py + (vy / norm) * eff_pad, 0.0, float(h)))
            # Lower-half road boundary extends all the way down to bottom frame edge
            if py >= center[1] + (h * 0.05):
                ny = float(h - 4.0)
            expanded.append((round(nx, 1), round(ny, 1)))
        padded_hull = [
            (round(float(p[0]), 1), round(float(p[1]), 1))
            for p in cv2.convexHull(np.array(expanded, dtype=np.float32)).reshape(-1, 2)
        ]

        if not through:  # only distant traffic seen: the near road is unknown, so do not cut anything off
            mx, my = w * 0.02, h * 0.12
            padded_hull = [(mx, my), (w - mx, my), (w - mx, h - 4.0), (mx, h - 4.0)]

        # 2. True road centerline axis via PCA on footprint points (much stabler than 2-point vectors)
        centered = pts_arr - center
        _, _, vt_pts = np.linalg.svd(centered, full_matrices=False)
        flow = vt_pts[0].astype(np.float32)
        # Fallback to velocity vectors only if footprint cloud is nearly isotropic
        if len(vecs) > 0:
            vecs_arr = np.array(vecs, dtype=np.float32)
            norms = np.linalg.norm(vecs_arr, axis=1, keepdims=True)
            unit_vecs = vecs_arr / np.maximum(norms, 1e-6)
            mean_projs = float(np.mean(unit_vecs @ flow))
            if mean_projs < 0:
                flow = -flow

        # ALWAYS count BOTH directions during auto-setup — never drop oncoming traffic!
        direction = "both"

        # 3. Anchor the RED middle counting line at the EXACT geometric midpoint of the road zone
        #    along the road axis (not at the entering end of the frame!)
        tangent = (-float(flow[1]), float(flow[0]))
        hull_arr = np.array(padded_hull, dtype=np.float32)
        along_projs = hull_arr @ flow
        mid_along = 0.5 * (float(along_projs.min()) + float(along_projs.max()))
        perp_vec = np.array(tangent, dtype=np.float32)
        perp_projs = hull_arr @ perp_vec
        mid_perp = 0.5 * (float(perp_projs.min()) + float(perp_projs.max()))
        road_mid = (
            float(flow[0] * mid_along + perp_vec[0] * mid_perp),
            float(flow[1] * mid_along + perp_vec[1] * mid_perp),
        )
        # Blend gently toward frame center vertically if the initial 10s sample only covered the top/entry half
        if road_mid[1] < h * 0.35 or road_mid[1] > h * 0.78:
            road_mid = (
                float(0.45 * road_mid[0] + 0.55 * (w * 0.5)),
                float(0.45 * road_mid[1] + 0.55 * (h * 0.52)),
            )

        xs = [p[0] for p in padded_hull]
        ys = [p[1] for p in padded_hull]
        line_start, line_end = _clip_line_to_bbox(
            road_mid,
            tangent,
            max(0.0, min(xs) - 40.0),
            max(0.0, min(ys) - 40.0),
            min(float(w), max(xs) + 40.0),
            min(float(h), max(ys) + 40.0),
        )

        setup_mode = f"auto_from_{len(moving_tracks)}_moving_vehicles"
        road_zone = padded_hull
        flow_vec = (round(float(flow[0]), 3), round(float(flow[1]), 3))
    else:
        # Empty road or very sparse traffic: safe full-frame fallback
        margin_x = round(w * 0.05, 1)
        margin_y = round(h * 0.15, 1)
        road_zone = [
            (margin_x, margin_y),
            (round(w - margin_x, 1), margin_y),
            (round(w - margin_x, 1), round(h - 5.0, 1)),
            (margin_x, round(h - 5.0, 1)),
        ]
        line_y = round(h * fallback_y_ratio, 1)
        line_start = (margin_x, line_y)
        line_end = (round(w - margin_x, 1), line_y)
        direction = "both"
        flow_vec = (0.0, 1.0)
        setup_mode = "empty_road_fallback"

    # 4. Auto-locate & verify burned-in timestamp across multiple frames
    ocr_info = ocr.auto_locate_and_verify_start_time(str(video_path), fps=fps, user_roi=user_ocr_roi)
    fn_dt = parse_filename_datetime(Path(video_path).name)

    return {
        "setup_mode": setup_mode,
        "moving_tracks_detected": len(moving_tracks),
        "through_vehicles": len(through),
        "watched_seconds": round(idx / max(fps, 1.0), 1),
        "road_zone": road_zone,
        "line_start": [round(line_start[0], 1), round(line_start[1], 1)],
        "line_end": [round(line_end[0], 1), round(line_end[1], 1)],
        "direction": direction,
        "flow_vector": list(flow_vec),
        "ocr_roi": list(ocr_info["roi"]) if ocr_info.get("roi") else None,
        "ocr_verified": bool(ocr_info.get("verified")),
        "ocr_start_dt_iso": ocr_info["start_dt"].strftime("%Y-%m-%dT%H:%M:%S") if ocr_info.get("start_dt") else None,
        "ocr_agreement_count": int(ocr_info.get("agreement_count", 0)),
        "ocr_readings": ocr_info.get("readings", []),
        "filename_datetime_iso": fn_dt.strftime("%Y-%m-%dT%H:%M:%S") if fn_dt else None,
        "width": w,
        "height": h,
        "fps": fps,
    }
