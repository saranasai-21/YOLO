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

SMALL_TYPES = {"Two-wheeler", "Bicycle"}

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
    # Trip shape: largest box so far, then the smallest (farthest) point reached after it
    max_size: float = 0.0
    far_size: float = float("inf")
    far_point: Optional[Point] = None
    max_point: Optional[Point] = None
    pending_line: Optional[int] = None  # line crossed before the vehicle had clearly moved
    first_seen_frame: int = -1
    first_size: float = 0.0
    frames: List[int] = field(default_factory=list)  # frame numbers of the last 6 points
    continued: bool = False
    trail: List[Tuple[int, float]] = field(default_factory=list)  # (frame, box size) for each history point
    duplicate_of: Optional[int] = None  # same vehicle as this already counted track
    # Evidence for backend/type_decision.py
    label_weights: Dict[str, float] = field(default_factory=dict)
    best_quality: float = 0.0
    type_reads: List[Tuple[float, np.ndarray]] = field(default_factory=list)
    axle_reads: List[Tuple[float, int, float]] = field(default_factory=list)
    axle_runs: List[float] = field(default_factory=list)  # view quality of each axle check
    best_view: Optional[Tuple[np.ndarray, np.ndarray]] = None  # (picture, box inside it)
    faint_quality: float = 0.0  # clearest view while the detector was never sure of it
    side_views: Dict[int, Tuple[float, np.ndarray]] = field(default_factory=dict)  # lorries: clearest picture at each place on the road
    snapshot_path: Optional[str] = None
    crossed_timestamp_iso: Optional[str] = None
    interval_key: Optional[str] = None

    @property
    def last_span(self) -> int:
        return self.frames[-1] - self.frames[0] if self.frames else 1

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
        self.strict_uturn = bool(t.get("uturn_must_be_seen", True))
        self.fps = max(1.0, float(fps))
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
        self.split_far_tracks = bool(t.get("split_far_tracks", True))
        self._next_split_id = 100_001
        self.merge_hidden = bool(t.get("merge_hidden_tracks", True))
        self.merge_max_frames = int(round(float(t.get("merge_hidden_seconds", 2.0)) * max(1.0, float(fps))))
        self.ignore_parked = bool(t.get("ignore_parked_wobble", True))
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

    def _split_if_new_vehicle(self, raw_tid: int, st: TrackState, pt: Point, size: float) -> TrackState:
        """Start a new track when an oncoming vehicle takes over the ID of one that has driven off.

        Signature: the counted vehicle drove well away while shrinking to half its size or less, and
        the box now grows and comes back towards the camera. A box that only shrinks for a moment
        (vehicle half hidden) keeps moving the same way, and near U-turns never shrink that much.
        """
        if not (self.split_far_tracks and st.counted and st.far_point and st.max_point
                and st.far_size <= 0.5 * st.max_size and size >= 1.3 * st.far_size):
            return st
        away = np.subtract(st.far_point, st.max_point)
        dist = float(np.hypot(*away))
        if dist < 1.5 * st.max_size or float(np.subtract(pt, st.far_point) @ away) / dist > -25.0:
            return st
        tid, self._next_split_id = self._next_split_id, self._next_split_id + 1
        new = TrackState(track_id=tid, first_centroid=st.far_point, last_centroid=st.far_point,
                         prev_sides=[signed_distance_to_line(st.far_point, a, b) for a, b in self.lines])
        new.last_seen_frame = new.first_seen_frame = st.last_seen_frame
        new.history, new.smoothed_history, new.trail = [st.far_point], [st.far_point], [(st.last_seen_frame, st.far_size)]
        self.tracks[tid] = new
        self._id_alias[raw_tid] = tid
        return new

    def _find_counted_part(self, st: TrackState) -> Optional[TrackState]:
        """The already counted track this one continues, when a vehicle was hidden and came back with a new ID."""
        if not self.merge_hidden or len(st.history) < 2 or st.track_id > 100_000:
            return None
        start, moved = st.first_centroid, np.subtract(st.last_centroid, st.first_centroid)
        best, best_d = None, float("inf")
        for o in self.tracks.values():
            gap = st.first_seen_frame - o.last_seen_frame
            if o is st or not o.counted or o.continued or not 0 < gap <= self.merge_max_frames or len(o.history) < 6:
                continue
            steps = np.subtract(o.history[-1], o.history[-6])
            trip = np.subtract(o.last_centroid, o.first_centroid)
            # Same road direction for the whole trip, not just the last wobble at the far end
            if o.crossing_direction != st.crossing_direction or min(steps @ moved, trip @ moved, trip @ steps) <= 0:
                continue
            if (o.majority_raw_class() in SMALL_TYPES) != (st.majority_raw_class() in SMALL_TYPES):
                continue
            size = float(np.sqrt(np.prod(o.last_bbox[2:] - o.last_bbox[:2])))
            if not 0.5 <= st.first_size / max(size, 1.0) <= 2.0:
                continue
            pred = np.add(o.history[-1], steps / max(1, o.last_span) * gap)
            # Anywhere between the last position and the predicted one is a believable place to reappear
            a, ab = np.asarray(o.history[-1]), pred - np.asarray(o.history[-1])
            f = float(np.clip((np.subtract(start, a) @ ab) / max(float(ab @ ab), 1e-6), 0.0, 1.0))
            d = float(np.hypot(*(np.subtract(start, a) - f * ab)))
            if d < 0.8 * size + 10.0 and d < best_d:
                best, best_d = o, d
        return best

    def _uturn_seen(self, st: TrackState) -> bool:
        """True only when the camera shows the whole turn: same vehicle, never lost, near enough, out and back.

        A vehicle that leaves and returns later, an oncoming one that takes over the ID, and a box that
        jumps or is cut by the picture edge all fail at least one of these checks.
        """
        pts, frames = np.asarray(st.history), np.array([f for f, _ in st.trail])
        size = np.maximum(np.array([s for _, s in st.trail]), 1.0)
        if len(pts) != len(size) or len(pts) < 10:
            return False
        apex = int(np.hypot(*(pts - pts[0]).T).argmax())
        legs = float(np.hypot(*(pts[apex] - pts[0]))), float(np.hypot(*(pts[-1] - pts[apex])))
        if min(legs) < max(90.0, size[apex]) or size[apex] < max(45.0, 0.5 * size.max()):
            return False
        steps, grow = np.hypot(*np.diff(pts, axis=0).T), size[1:] / size[:-1]
        if np.diff(frames).max() > 0.5 * self.fps or (steps > np.maximum(25.0, 0.6 * size[1:])).any() or grow.max() > 1.6 or grow.min() < 0.6:
            return False
        turning = np.hypot(*(pts - pts[apex]).T) < 0.25 * min(legs)
        if np.ptp(frames[turning]) < 0.6 * self.fps:
            return False
        for a, b in self.lines:  # drove over a counting line and came back over the same one
            s0, s1, s2 = (signed_distance_to_line(tuple(pts[k]), a, b) for k in (0, apex, -1))
            if s0 * s1 < 0 and s1 * s2 < 0 and min(abs(s0), abs(s1), abs(s2)) >= 10.0:
                return True
        return False

    def _count(self, st: TrackState, frame_idx: int, line: int, dir_key: str, newly: List[TrackState]) -> None:
        st.counted, st.crossed_frame, st.crossed_line_idx, st.crossing_direction = True, frame_idx, line, dir_key
        part = self._find_counted_part(st)
        if part is not None:
            st.duplicate_of, part.continued = part.track_id, True
            if part.max_size > st.max_size:  # keep the whole trip's shape, so a later ID take-over is still seen
                st.max_size, st.max_point = part.max_size, part.max_point
        else:
            newly.append(st)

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

            tid = raw_tid if raw_tid in self.tracks and raw_tid not in self._id_alias else self._reconnect(raw_tid, pt, frame_idx)
            st = self.tracks.setdefault(tid, TrackState(track_id=tid, prev_sides=[None] * len(self.lines)))
            size = float(np.sqrt(max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))))
            st = self._split_if_new_vehicle(raw_tid, st, pt, size)
            if size > st.max_size:
                st.max_size, st.max_point, st.far_size, st.far_point = size, pt, size, pt
            elif size < st.far_size:
                st.far_size, st.far_point = size, pt
            st.class_votes.append(cat)
            st.raw_class_votes.append(raw_name)
            st.last_bbox = bbox
            st.last_score = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            dt_f = max(1, frame_idx - st.last_seen_frame) if st.last_seen_frame >= 0 else 1
            if st.last_centroid is not None:
                st.velocity = ((pt[0] - st.last_centroid[0]) / dt_f, (pt[1] - st.last_centroid[1]) / dt_f)
            st.last_seen_frame = frame_idx
            st.frames = (st.frames + [frame_idx])[-6:]
            if st.first_seen_frame < 0:
                st.first_seen_frame, st.first_size = frame_idx, size
            st.hits += 1
            st.history = (st.history + [pt])[-160:]
            st.trail = (st.trail + [(frame_idx, size)])[-160:]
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
                # A parked vehicle's box wobbles; it must really leave its place. A line crossed before
                # that is remembered and counted as soon as the vehicle has clearly moved.
                left_place = not self.ignore_parked or st.displacement_px() >= max(self.min_displacement_px, 0.6 * size)
                if st.pending_line is not None and left_place:
                    a, b = self.lines[st.pending_line]
                    s0 = signed_distance_to_line(st.first_centroid, a, b)
                    s1 = sides[st.pending_line]
                    dir_key = "forward" if s1 >= s0 else "reverse"
                    if s0 * s1 <= 0 and self._allowed(dir_key):
                        self._count(st, frame_idx, st.pending_line, dir_key, newly_counted)
                    st.pending_line = None
                if moving and not st.counted:
                    for idx, (a, b) in enumerate(self.lines):
                        prev_s = st.prev_sides[idx] if st.prev_sides[idx] is not None else sides[idx]
                        s = sides[idx]
                        hit = segment_intersects(st.last_centroid, pt, a, b)
                        crossed = (prev_s * s <= 0) or (abs(s - prev_s) >= self.buffer_px and (prev_s < 0 <= s or prev_s > 0 >= s))
                        if hit and crossed:
                            dir_key = "forward" if (s - prev_s) >= 0 else "reverse"
                            if self._allowed(dir_key):
                                if left_place:
                                    self._count(st, frame_idx, idx, dir_key, newly_counted)
                                else:
                                    st.pending_line = idx
                                break
                    # Safety catch: vehicle clearly drove across the frame (>= 95px & >= 4 hits) without clipping a line
                    if not st.counted and st.hits >= 4 and st.displacement_px() >= 95.0 and st.first_centroid is not None:
                        s0 = signed_distance_to_line(st.first_centroid, self.line_start, self.line_end)
                        s1 = signed_distance_to_line(pt, self.line_start, self.line_end)
                        if abs(s1 - s0) >= 35.0:
                            dir_key = "forward" if (s1 - s0) >= 0 else "reverse"
                            if self._allowed(dir_key):
                                self._count(st, frame_idx, 1, dir_key, newly_counted)

            # 2) Sustained smoothed U-turn detection (fixes 20.5% false-positive rate)
            driving_off = self.split_far_tracks and st.counted and st.far_size <= 0.5 * st.max_size
            if self.enable_uturn and not driving_off and len(st.smoothed_history) >= (self.uturn_min_steps * 2 + 1):
                is_ut, final_dir, angle, ambig = detect_sustained_uturn(
                    st.smoothed_history, self.line_start, self.line_end,
                    self.uturn_min_leg_px, self.uturn_angle_deg, self.uturn_min_steps,
                )
                if is_ut and (not self.strict_uturn or self._uturn_seen(st)):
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
