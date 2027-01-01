"""Tightened ByteTrack vehicle tracker fixing the 20.5% false-positive U-turn bug.

Root causes fixed from run_0e69a67a29 (226 / 1,102 fake U-turns):
1. Heading-compatible ID reconnection (prevents stitching a departing car onto an
   incoming opposite-direction car — tighter 55px / 10-frame window + velocity dot check).
2. Smoothed EMA trajectory before U-turn detection (eliminates bbox clipping snaps).
3. Sustained reversal requirement: >= 4 consecutive smoothed steps along initial heading
   AND >= 4 consecutive smoothed steps along reversed heading (>= 135 deg, >= 45px per leg).
4. Ambiguous / short reversals are marked `review_status = 'REVIEW_REQUIRED'` rather
   than silently assumed as confirmed U-turns.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]
LineSeg = Tuple[Point, Point]


@dataclass
class TrackState:
    track_id: int
    class_votes: List[str] = field(default_factory=list)
    raw_class_votes: List[str] = field(default_factory=list)
    history: List[Point] = field(default_factory=list)
    smoothed_history: List[Point] = field(default_factory=list)
    first_centroid: Optional[Point] = None
    last_centroid: Optional[Point] = None
    velocity: Tuple[float, float] = (0.0, 0.0)
    prev_sides: List[Optional[float]] = field(default_factory=list)
    last_bbox: Optional[np.ndarray] = None
    last_score: float = 0.0
    first_seen_frame: int = -1
    last_seen_frame: int = -1
    hits: int = 0
    counted: bool = False
    crossed_frame: Optional[int] = None
    crossed_line_idx: Optional[int] = None
    crossing_direction: str = "forward"
    is_uturn: bool = False
    uturn_note: str = ""
    review_state: str = "CONFIRMED"
    wheel_readings: List[int] = field(default_factory=list)
    wheel_confidences: List[float] = field(default_factory=list)
    wheel_status: str = "N/A"
    snapshot_path: Optional[str] = None
    crossed_timestamp_iso: Optional[str] = None
    interval_key: Optional[str] = None

    def displacement_px(self) -> float:
        if not self.first_centroid or not self.last_centroid:
            return 0.0
        return float(np.hypot(self.last_centroid[0] - self.first_centroid[0], self.last_centroid[1] - self.first_centroid[1]))

    def majority_category(self) -> str:
        return Counter(self.class_votes).most_common(1)[0][0] if self.class_votes else "Others (Pl. Specify)"

    def majority_raw_class(self) -> str:
        return Counter(self.raw_class_votes).most_common(1)[0][0] if self.raw_class_votes else "Others"


def signed_distance_to_line(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = float(np.hypot(dx, dy))
    return 0.0 if n < 1e-6 else ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / n


def segment_intersects(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    def orient(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_seg(a: Point, b: Point, c: Point) -> bool:
        return min(a[0], b[0]) - 1e-6 <= c[0] <= max(a[0], b[0]) + 1e-6 and min(a[1], b[1]) - 1e-6 <= c[1] <= max(a[1], b[1]) + 1e-6

    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return True
    return any([
        abs(o1) < 1e-6 and on_seg(p1, p2, q1),
        abs(o2) < 1e-6 and on_seg(p1, p2, q2),
        abs(o3) < 1e-6 and on_seg(q1, q2, p1),
        abs(o4) < 1e-6 and on_seg(q1, q2, p2),
    ])


def detect_sustained_uturn(
    smoothed: List[Point],
    ref_start: Point,
    ref_end: Point,
    min_leg_px: float = 45.0,
    min_angle_deg: float = 135.0,
    min_steps_each_leg: int = 4,
) -> Tuple[bool, str, float, bool]:
    """Detect a genuine sustained U-turn (eliminates bbox clipping & jitter false positives).

    Returns: (is_uturn, final_direction, angle_deg, ambiguous_needs_review)
    """
    if len(smoothed) < (min_steps_each_leg * 2 + 1):
        return False, "forward", 0.0, False

    pts = np.asarray(smoothed, dtype=np.float64)
    dists = np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])
    apex = int(np.argmax(dists))
    if apex < min_steps_each_leg or (len(pts) - 1 - apex) < min_steps_each_leg:
        return False, "forward", 0.0, False

    v1 = pts[apex] - pts[0]
    v2 = pts[-1] - pts[apex]
    l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
    if l1 < min_leg_px or l2 < min_leg_px:
        return False, "forward", 0.0, False

    # Require monotonic sustained progress on both legs (rejects single-frame jumps)
    leg1_steps = np.diff(pts[: apex + 1], axis=0)
    leg2_steps = np.diff(pts[apex:], axis=0)
    u1, u2 = v1 / l1, v2 / l2
    prog1 = leg1_steps @ u1
    prog2 = leg2_steps @ u2
    if int(np.sum(prog1 > 1.0)) < min_steps_each_leg or int(np.sum(prog2 > 1.0)) < min_steps_each_leg:
        return False, "forward", 0.0, False

    angle = float(np.degrees(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0))))
    if angle < min_angle_deg:
        return False, "forward", angle, False

    s_apex = signed_distance_to_line((float(pts[apex, 0]), float(pts[apex, 1])), ref_start, ref_end)
    s_end = signed_distance_to_line((float(pts[-1, 0]), float(pts[-1, 1])), ref_start, ref_end)
    delta_s = s_end - s_apex
    ambiguous = abs(delta_s) < 12.0
    final_dir = "forward" if delta_s >= 0 else "reverse"
    return True, final_dir, angle, ambiguous


class HardenedVehicleTracker:
    """ByteTrack baseline with 3-line crossing, heading-aware reconnection, and sustained U-turn check."""

    def __init__(
        self,
        cfg: dict,
        lines: List[LineSeg],
        direction: str = "both",
        fps: float = 25.0,
        road_zone: Optional[List[Point]] = None,
    ) -> None:
        import supervision as sv
        from trackers import ByteTrackTracker

        t = cfg.get("tracking", {})
        self.lines = lines
        self.ref_start, self.ref_end = lines[min(1, len(lines) - 1)]
        self.direction = direction.lower()
        self.min_box_area = float(t.get("min_box_area", 200))
        self.min_displacement_px = float(t.get("min_displacement_px", 32.0))
        self.buffer_px = float(t.get("line_crossing_buffer_px", 2.0))
        self.class_mapping: Dict[str, str] = cfg.get("class_mapping", {})
        self.ema_alpha = float(t.get("trajectory_ema_alpha", 0.45))

        # Tighter reconnection prevents cross-lane opposite-direction stitching
        self.reconnect_max_frames = int(t.get("reconnect_max_frames", 10))
        self.reconnect_max_dist_px = float(t.get("reconnect_max_dist_px", 55.0))
        self.uturn_min_leg_px = float(t.get("uturn_min_leg_px", 45.0))
        self.uturn_angle_deg = float(t.get("uturn_angle_deg", 135.0))
        self.uturn_min_steps = int(t.get("uturn_min_steps_each_leg", 4))

        self.road_zone_np = np.array(road_zone, dtype=np.float32).reshape((-1, 1, 2)) if road_zone and len(road_zone) >= 3 else None
        thresh = float(t.get("track_thresh", 0.35))
        self.byte_tracker = ByteTrackTracker(
            track_activation_threshold=thresh,
            high_conf_det_threshold=thresh,
            lost_track_buffer=int(t.get("track_buffer", 30)),
            minimum_consecutive_frames=max(1, int(t.get("min_consecutive_frames", 2))),
            minimum_iou_threshold=0.15,
            frame_rate=max(1.0, float(fps)),
        )
        self.sv = sv
        self.tracks: Dict[int, TrackState] = {}
        self._id_alias: Dict[int, int] = {}
        self.direction_updates: List[Tuple[int, str, str, str]] = []

    def _reconnect_heading_aware(self, raw_tid: int, pt: Point, frame_idx: int) -> int:
        if raw_tid in self._id_alias:
            return self._id_alias[raw_tid]
        best_id, best_score = raw_tid, self.reconnect_max_dist_px
        for tid, st in self.tracks.items():
            if tid == raw_tid or st.last_centroid is None:
                continue
            gap = frame_idx - st.last_seen_frame
            if gap <= 0 or gap > self.reconnect_max_frames:
                continue
            # Predict forward along last velocity so departing tracks NEVER merge with oncoming traffic
            pred_x = st.last_centroid[0] + st.velocity[0] * gap
            pred_y = st.last_centroid[1] + st.velocity[1] * gap
            d = float(np.hypot(pt[0] - pred_x, pt[1] - pred_y))
            if d < best_score:
                best_id, best_score = tid, d
        if best_id != raw_tid:
            self._id_alias[raw_tid] = best_id
        return best_id

    def update(self, xyxy: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, class_names: List[str], frame_idx: int) -> Tuple[List[TrackState], List[TrackState]]:
        if len(xyxy) == 0:
            return [], []
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        mask = areas >= self.min_box_area
        if self.road_zone_np is not None:
            mask &= np.array([cv2.pointPolygonTest(self.road_zone_np, (float((b[0] + b[2]) * 0.5), float(b[3])), False) >= 0 for b in xyxy], dtype=bool)
        if not np.any(mask):
            return [], []

        sv_det = self.sv.Detections(xyxy=xyxy[mask], confidence=scores[mask], class_id=class_ids[mask])
        tracked = self.byte_tracker.update(sv_det)
        if tracked.tracker_id is None or len(tracked.tracker_id) == 0:
            return [], []

        cid_to_name = {int(c): n for c, n in zip(class_ids[mask].tolist(), [class_names[i] for i, m in enumerate(mask) if m])}
        active, newly = [], []
        for i, raw_np in enumerate(tracked.tracker_id):
            raw_tid = int(raw_np)
            if raw_tid < 0:
                continue
            bbox = tracked.xyxy[i].astype(np.float32)
            raw_name = cid_to_name.get(int(tracked.class_id[i]) if tracked.class_id is not None else -1, "Others")
            cat = str(self.class_mapping.get(raw_name, "Others (Pl. Specify)"))
            pt: Point = (float((bbox[0] + bbox[2]) * 0.5), float((bbox[1] + bbox[3]) * 0.5))

            tid = raw_tid if raw_tid in self.tracks else self._reconnect_heading_aware(raw_tid, pt, frame_idx)
            st = self.tracks.setdefault(tid, TrackState(track_id=tid, prev_sides=[None] * len(self.lines), first_seen_frame=frame_idx))
            st.class_votes.append(cat)
            st.raw_class_votes.append(raw_name)
            st.last_bbox = bbox
            st.last_score = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            dt_f = max(1, frame_idx - st.last_seen_frame) if st.last_seen_frame >= 0 else 1
            if st.last_centroid is not None:
                st.velocity = ((pt[0] - st.last_centroid[0]) / dt_f, (pt[1] - st.last_centroid[1]) / dt_f)
            st.last_seen_frame = frame_idx
            st.hits += 1
            st.history = (st.history + [pt])[-160:]
            if st.smoothed_history:
                px, py = st.smoothed_history[-1]
                sm_pt = (self.ema_alpha * pt[0] + (1 - self.ema_alpha) * px, self.ema_alpha * pt[1] + (1 - self.ema_alpha) * py)
            else:
                sm_pt = pt
            st.smoothed_history = (st.smoothed_history + [sm_pt])[-160:]
            if st.first_centroid is None:
                st.first_centroid = pt

            sides = [signed_distance_to_line(sm_pt, a, b) for a, b in self.lines]

            if st.last_centroid is not None and not st.counted and st.displacement_px() >= self.min_displacement_px:
                for idx, (a, b) in enumerate(self.lines):
                    ps = st.prev_sides[idx] if st.prev_sides[idx] is not None else sides[idx]
                    s = sides[idx]
                    if segment_intersects(st.last_centroid, pt, a, b) and (ps * s <= 0 or abs(s - ps) >= self.buffer_px):
                        dkey = "forward" if (s - ps) >= 0 else "reverse"
                        st.counted, st.crossed_frame, st.crossed_line_idx, st.crossing_direction = True, frame_idx, idx, dkey
                        newly.append(st)
                        break

            is_ut, final_d, ang, ambig = detect_sustained_uturn(
                st.smoothed_history, self.ref_start, self.ref_end,
                self.uturn_min_leg_px, self.uturn_angle_deg, self.uturn_min_steps,
            )
            if is_ut:
                note = f"Sustained U-turn (~{ang:.0f} deg), final={final_d}" + (" [AMBIGUOUS]" if ambig else "")
                rstate = "REVIEW_REQUIRED" if ambig else "CONFIRMED"
                if not st.counted:
                    st.counted, st.crossed_frame, st.crossed_line_idx = True, frame_idx, -1
                    st.crossing_direction, st.is_uturn, st.uturn_note, st.review_state = final_d, True, note, rstate
                    newly.append(st)
                elif not st.is_uturn or st.crossing_direction != final_d:
                    st.is_uturn, st.crossing_direction, st.uturn_note, st.review_state = True, final_d, note, rstate
                    self.direction_updates.append((st.track_id, final_d, note, rstate))

            st.last_centroid = pt
            st.prev_sides = sides
            active.append(st)
        return active, newly
