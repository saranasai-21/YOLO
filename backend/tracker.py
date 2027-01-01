"""Clean ByteTrack vehicle tracker with 3 counting lines, ID reconnection & U-turn counting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.detector import DetectionResult
from ml.tracking.tracker import detect_sustained_uturn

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

    def total_path_px(self) -> float:
        if len(self.history) < 2:
            return 0.0
        pts = np.asarray(self.history, dtype=np.float64)
        return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())

    def majority_category(self, min_hits: int = 1) -> str:
        return Counter(self.class_votes).most_common(1)[0][0] if self.class_votes else "Other"

    def majority_raw_class(self) -> str:
        return Counter(self.raw_class_votes).most_common(1)[0][0] if self.raw_class_votes else "Other"


def signed_distance_to_line(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = float(np.hypot(dx, dy))
    return 0.0 if norm < 1e-6 else ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / norm


def segment_intersects(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    def orient(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_seg(a: Point, b: Point, c: Point) -> bool:
        return (
            min(a[0], b[0]) - 1e-6 <= c[0] <= max(a[0], b[0]) + 1e-6
            and min(a[1], b[1]) - 1e-6 <= c[1] <= max(a[1], b[1]) + 1e-6
        )

    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return True
    return (
        (abs(o1) < 1e-6 and on_seg(p1, p2, q1)) or (abs(o2) < 1e-6 and on_seg(p1, p2, q2))
        or (abs(o3) < 1e-6 and on_seg(q1, q2, p1)) or (abs(o4) < 1e-6 and on_seg(q1, q2, p2))
    )


def build_three_counting_lines(
    start: Point,
    end: Point,
    road_zone: Optional[List[Point]] = None,
    ratios: Tuple[float, float, float] = (0.22, 0.50, 0.78),
) -> List[LineSeg]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = float(np.hypot(dx, dy))
    if length < 1e-3:
        return [(start, end)]
    tx, ty = dx / length, dy / length
    nx, ny = -ty, tx
    mx, my = (start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5

    if road_zone and len(road_zone) >= 3:
        n_vals = [(x - mx) * nx + (y - my) * ny for x, y in road_zone]
        t_vals = [(x - mx) * tx + (y - my) * ty for x, y in road_zone]
        n0, n1 = min(n_vals), max(n_vals)
        # Extend lines generously beyond both edges of the road polygon so no edge-lane vehicle slips around
        t0, t1 = min(t_vals) - 80.0, max(t_vals) + 80.0
        if (n1 - n0) >= 60.0 and (t1 - t0) >= 40.0:
            return [
                (
                    (mx + nx * (n0 + r * (n1 - n0)) + tx * t0, my + ny * (n0 + r * (n1 - n0)) + ty * t0),
                    (mx + nx * (n0 + r * (n1 - n0)) + tx * t1, my + ny * (n0 + r * (n1 - n0)) + ty * t1),
                )
                for r in ratios
            ]
    return [((start[0] + nx * off, start[1] + ny * off), (end[0] + nx * off, end[1] + ny * off)) for off in (-120.0, 0.0, 120.0)]


def detect_uturn_in_history(
    history: List[Point],
    ref_start: Point,
    ref_end: Point,
    min_leg_px: float = 28.0,
    min_angle_deg: float = 120.0,
    min_hits: int = 4,
) -> Tuple[bool, str, float]:
    """Detect if a track reversed heading (even before reaching any counting line)."""
    if len(history) < min_hits:
        return False, "forward", 0.0
    pts = np.asarray(history, dtype=np.float64)
    apex = int(np.argmax(np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])))
    if apex <= 0 or apex >= len(pts) - 1:
        return False, "forward", 0.0
    v1, v2 = pts[apex] - pts[0], pts[-1] - pts[apex]
    l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
    if l1 < min_leg_px or l2 < min_leg_px:
        return False, "forward", 0.0
    angle = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))))
    if angle < min_angle_deg:
        return False, "forward", angle
    s_apex = signed_distance_to_line((float(pts[apex, 0]), float(pts[apex, 1])), ref_start, ref_end)
    s_end = signed_distance_to_line((float(pts[-1, 0]), float(pts[-1, 1])), ref_start, ref_end)
    return True, ("forward" if (s_end - s_apex) >= 0 else "reverse"), angle


class VehicleTracker:
    """ByteTrack + 3 counting lines + ID reconnection + early-entry U-turn counting."""

    def __init__(
        self,
        cfg: dict,
        line_start: Point,
        line_end: Point,
        direction: str,
        fps: float,
        road_zone: Optional[List[Point]] = None,
        min_consecutive_frames: Optional[int] = None,
        counting_lines: Optional[List[LineSeg]] = None,
    ) -> None:
        import supervision as sv
        from trackers import ByteTrackTracker

        t = cfg["tracking"]
        self.line_start, self.line_end = line_start, line_end
        self.direction = direction.lower()
        self.min_box_area = float(t.get("min_box_area", 200))
        self.min_hits_for_vote = int(t.get("min_track_hits_for_vote", 2))
        self.min_displacement_px = float(t.get("min_displacement_px", 30.0))
        self.buffer_px = float(t.get("line_crossing_buffer_px", 2.0))
        self.class_mapping: Dict[str, str] = cfg.get("class_mapping", {})

        ratios = tuple(float(x) for x in t.get("three_line_ratios", [0.22, 0.50, 0.78]))
        if counting_lines:
            self.lines = list(counting_lines)
        elif t.get("use_three_lines", True):
            self.lines = build_three_counting_lines(line_start, line_end, road_zone, ratios if len(ratios) == 3 else (0.22, 0.50, 0.78))
        else:
            self.lines = [(line_start, line_end)]

        self.enable_uturn = bool(t.get("enable_uturn_counting", True))
        self.uturn_min_leg_px = float(t.get("uturn_min_leg_px", 45.0))
        self.uturn_angle_deg = float(t.get("uturn_angle_deg", 135.0))
        self.uturn_min_steps = int(t.get("uturn_min_steps_each_leg", 4))
        self.ema_alpha = float(t.get("trajectory_ema_alpha", 0.45))
        self.reconnect_max_frames = int(t.get("reconnect_max_frames", 10))
        self.reconnect_max_dist_px = float(t.get("reconnect_max_dist_px", 55.0))
        self.road_zone_np = np.array(road_zone, dtype=np.float32).reshape((-1, 1, 2)) if road_zone and len(road_zone) >= 3 else None

        thresh = float(t.get("track_thresh", 0.35))
        match_t = float(t.get("match_thresh", 0.80))
        min_consec = min_consecutive_frames if min_consecutive_frames is not None else int(t.get("min_consecutive_frames", 2))
        self.byte_tracker = ByteTrackTracker(
            track_activation_threshold=thresh,
            high_conf_det_threshold=thresh,
            lost_track_buffer=int(t.get("track_buffer", 30)),
            minimum_consecutive_frames=max(1, min_consec),
            minimum_iou_threshold=match_t if match_t <= 0.5 else 0.15,
            frame_rate=max(1.0, float(fps)),
        )
        self.sv = sv
        self.tracks: Dict[int, TrackState] = {}
        self._id_alias: Dict[int, int] = {}
        self.direction_updates: List[Tuple[int, str, str]] = []

    def _in_zone(self, box: np.ndarray) -> bool:
        if self.road_zone_np is None:
            return True
        # Check bottom-left/center/right with 45px outer tolerance so wide trucks & edge bikes are never clipped
        x1, x2, y2 = float(box[0]), float(box[2]), float(box[3])
        bw = x2 - x1
        for px in (x1 + bw * 0.2, x1 + bw * 0.5, x2 - bw * 0.2):
            if cv2.pointPolygonTest(self.road_zone_np, (px, y2), True) >= -45.0:
                return True
        return False

    def _reconnect(self, raw_tid: int, pt: Point, frame_idx: int) -> int:
        if raw_tid in self._id_alias:
            return self._id_alias[raw_tid]
        best_id, best_d = raw_tid, self.reconnect_max_dist_px
        for tid, st in self.tracks.items():
            if tid == raw_tid or st.last_centroid is None:
                continue
            gap = frame_idx - st.last_seen_frame
            if 0 < gap <= self.reconnect_max_frames:
                # Predict forward along last velocity so departing cars do not merge with oncoming traffic
                pred_x = st.last_centroid[0] + st.velocity[0] * gap
                pred_y = st.last_centroid[1] + st.velocity[1] * gap
                d = float(np.hypot(pt[0] - pred_x, pt[1] - pred_y))
                if d < best_d:
                    best_id, best_d = tid, d
        if best_id != raw_tid:
            self._id_alias[raw_tid] = best_id
        return best_id

    def _allowed(self, dir_key: str) -> bool:
        return self.direction == "both" or (self.direction == "positive" and dir_key == "forward") or (self.direction == "negative" and dir_key == "reverse")

    def update(self, det: DetectionResult, frame_idx: int) -> Tuple[List[TrackState], List[TrackState]]:
        if len(det.xyxy) == 0:
            return [], []
        areas = (det.xyxy[:, 2] - det.xyxy[:, 0]) * (det.xyxy[:, 3] - det.xyxy[:, 1])
        mask = areas >= self.min_box_area
        if self.road_zone_np is not None:
            mask &= np.array([self._in_zone(b) for b in det.xyxy], dtype=bool)
        if not np.any(mask):
            return [], []

        sv_det = self.sv.Detections(xyxy=det.xyxy[mask], confidence=det.scores[mask], class_id=det.class_ids[mask])
        tracked = self.byte_tracker.update(sv_det)
        if tracked.tracker_id is None or len(tracked.tracker_id) == 0:
            return [], []

        cid_to_name = {int(c): n for c, n in zip(det.class_ids[mask].tolist(), [det.class_names[i] for i, m in enumerate(mask) if m])}
        active, newly_counted = [], []

        for i, raw_tid_np in enumerate(tracked.tracker_id):
            raw_tid = int(raw_tid_np)
            if raw_tid < 0:
                continue
            bbox = tracked.xyxy[i].astype(np.float32)
            raw_name = cid_to_name.get(int(tracked.class_id[i]) if tracked.class_id is not None else -1, "Other")
            cat = str(self.class_mapping.get(raw_name, self.class_mapping.get("Other", "Other")))
            pt: Point = (float((bbox[0] + bbox[2]) * 0.5), float((bbox[1] + bbox[3]) * 0.5))

            tid = raw_tid if raw_tid in self.tracks else self._reconnect(raw_tid, pt, frame_idx)
            st = self.tracks.setdefault(tid, TrackState(track_id=tid, prev_sides=[None] * len(self.lines)))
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
                sm_pt: Point = (self.ema_alpha * pt[0] + (1.0 - self.ema_alpha) * px, self.ema_alpha * pt[1] + (1.0 - self.ema_alpha) * py)
            else:
                sm_pt = pt
            st.smoothed_history = (st.smoothed_history + [sm_pt])[-160:]
            if st.first_centroid is None:
                st.first_centroid = pt

            # Use consistent RAW centroids for line-crossing checks so EMA lag never misses fast vehicles;
            # smoothed_history stays dedicated to sustained U-turn detection!
            sides = [signed_distance_to_line(pt, a, b) for a, b in self.lines]

            # 1) First line crossed counts the vehicle once
            if st.last_centroid is not None and not st.counted:
                moving = st.displacement_px() >= self.min_displacement_px or st.total_path_px() >= self.min_displacement_px * 1.35
                if moving:
                    for idx, (a, b) in enumerate(self.lines):
                        prev_s = st.prev_sides[idx] if st.prev_sides[idx] is not None else sides[idx]
                        s = sides[idx]
                        hit = segment_intersects(st.last_centroid, pt, a, b)
                        crossed = (prev_s * s <= 0) or (abs(s - prev_s) >= self.buffer_px and (prev_s < 0 <= s or prev_s > 0 >= s))
                        if hit and crossed:
                            dir_key = "forward" if (s - prev_s) >= 0 else "reverse"
                            if self._allowed(dir_key):
                                st.counted, st.crossed_frame, st.crossed_line_idx, st.crossing_direction = True, frame_idx, idx, dir_key
                                newly_counted.append(st)
                                break
                    # Safety catch: vehicle clearly drove across the frame (>= 95px & >= 4 hits) without clipping a line
                    if not st.counted and st.hits >= 4 and st.displacement_px() >= 95.0 and st.first_centroid is not None:
                        s0 = signed_distance_to_line(st.first_centroid, self.line_start, self.line_end)
                        s1 = signed_distance_to_line(pt, self.line_start, self.line_end)
                        if abs(s1 - s0) >= 35.0:
                            dir_key = "forward" if (s1 - s0) >= 0 else "reverse"
                            if self._allowed(dir_key):
                                st.counted, st.crossed_frame, st.crossed_line_idx, st.crossing_direction = True, frame_idx, 1, dir_key
                                newly_counted.append(st)

            # 2) Sustained smoothed U-turn detection (fixes 20.5% false-positive rate)
            if self.enable_uturn and len(st.smoothed_history) >= (self.uturn_min_steps * 2 + 1):
                is_ut, final_dir, angle, ambig = detect_sustained_uturn(
                    st.smoothed_history, self.line_start, self.line_end,
                    self.uturn_min_leg_px, self.uturn_angle_deg, self.uturn_min_steps,
                )
                if is_ut:
                    note = f"Sustained U-turn (~{angle:.0f} deg), final={final_dir}" + (" [AMBIGUOUS]" if ambig else "")
                    st.review_state = "REVIEW_REQUIRED" if ambig else "CONFIRMED"
                    if not st.counted and self._allowed(final_dir):
                        st.counted, st.crossed_frame, st.crossed_line_idx = True, frame_idx, -1
                        st.crossing_direction, st.is_uturn, st.uturn_note = final_dir, True, note
                        newly_counted.append(st)
                    elif st.counted and (not st.is_uturn or st.crossing_direction != final_dir):
                        st.is_uturn, st.crossing_direction, st.uturn_note = True, final_dir, note
                        self.direction_updates.append((st.track_id, final_dir, note))

            st.last_centroid = pt
            st.prev_sides = sides
            active.append(st)

        return active, newly_counted
