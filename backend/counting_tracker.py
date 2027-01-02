"""Counts each vehicle once, when it passes the main (red) counting line.

Every vehicle is followed by its movement (backend/motion_tracker.py). Two seconds after it passes the
line the whole trip so far is checked: it must really have driven along the road, it must not be a second
box on a vehicle that is already counted, and a "two-wheeler" that moves at walking pace is a person on foot.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.detector import DetectionResult
from backend.motion_tracker import MotionTracker
from backend.tracker import SMALL_TYPES, Point, TrackState, VehicleTracker

WAIT_S = 2.0          # time to look at the rest of the trip before the vehicle is counted
SAME_S = 0.8          # two passes closer than this are compared, they may be one vehicle
MAX_POINTS = 1500


@dataclass
class _Trip:
    """One drive in one direction. A track that turns round starts a new trip."""
    st: TrackState
    raw_id: int
    k: List[int] = field(default_factory=list)        # frame
    y: List[float] = field(default_factory=list)      # distance to the main line
    x: List[float] = field(default_factory=list)      # position along the main line
    size: List[float] = field(default_factory=list)
    box: List[np.ndarray] = field(default_factory=list)
    score: List[float] = field(default_factory=list)
    name: List[str] = field(default_factory=list)
    way: int = 0                                      # +1 / -1 once it clearly moves
    far: int = 0                                      # index of the farthest point that way
    passed: Optional[int] = None                      # frame where the main line was first crossed
    check_at: int = 0
    ended: bool = False
    done: bool = False
    when: float = 0.0                                 # frame it passed the line, once known
    before: Optional["_Trip"] = None                  # the trip before it turned round
    turn_checked: bool = False

    def add(self, k: int, y: float, x: float, size: float, box: np.ndarray, score: float, name: str) -> None:
        if self.passed is None and self.y and self.y[-1] * y <= 0:
            self.passed = k
        for lst, v in zip((self.k, self.y, self.x, self.size, self.box, self.score, self.name), (k, y, x, size, box, score, name)):
            lst.append(v)
            if len(lst) > MAX_POINTS:
                del lst[1]  # the start stays
        if len(self.k) >= MAX_POINTS:
            self.far = max(0, self.far - 1)

    def strength(self) -> float:
        return float(np.sort(self.score)[-3:].mean()) * min(len(self.k), 25)


class CountingTracker(VehicleTracker):
    def __init__(self, cfg: dict, line_start: Point, line_end: Point, direction: str, fps: float, frame_size: Optional[Tuple[int, int]] = None, **kw) -> None:
        super().__init__(cfg, line_start, line_end, direction, fps, **kw)
        t = cfg["tracking"]
        a, b = self.lines[len(self.lines) // 2]
        self.main_idx = len(self.lines) // 2
        self._a, d = np.asarray(a, float), np.subtract(b, a).astype(float)
        self.length = max(float(np.hypot(*d)), 1e-6)
        self._u = d / self.length
        self._n = np.array([self._u[1], -self._u[0]])  # same sign as signed_distance_to_line
        self.motion = MotionTracker(tuple(self._n), self.fps, start=float(t.get("start_confidence", 0.25)))
        self.min_trip = float(t.get("min_trip_share", 0.14)) * (float(np.hypot(*frame_size)) if frame_size else 1429.0)
        self.frame_size = tuple(frame_size) if frame_size else (1e9, 1e9)
        self.walk_speed = float(t.get("walking_speed", 1.2))        # own box sizes per second
        self.show_conf = float(t.get("track_thresh", 0.35))
        self.trips: Dict[int, _Trip] = {}                           # running, by motion track number
        self.old: List[_Trip] = []                                  # finished a moment ago
        self.step, self._prev_frame, self._next_id = None, None, 1
        self._big_speeds: Deque[Tuple[int, float]] = deque(maxlen=5)

    def first_id(self, n: int) -> None:
        self._next_id = max(self._next_id, n)

    # ---- following -------------------------------------------------------------------------------
    def _new_trip(self, raw_id: int, before: Optional[_Trip] = None) -> _Trip:
        trip = _Trip(TrackState(track_id=self._next_id), raw_id, before=before)
        self._next_id += 1
        if before is not None:  # it turned round at `far`: what came after belongs to the new trip
            i = before.far
            for f in ("k", "y", "x", "size", "box", "score", "name"):
                setattr(trip, f, getattr(before, f)[i:])
                setattr(before, f, getattr(before, f)[:i + 1])
            trip.way, trip.far, before.ended = -before.way, len(trip.k) - 1, True
            sign = np.flatnonzero(np.diff(np.sign(trip.y)))
            trip.passed = trip.k[sign[0] + 1] if len(sign) else None
            if before.passed is not None and before.passed > before.k[-1]:
                before.passed = None
            self.old.append(before)
            trip.st.raw_class_votes, trip.st.class_votes = list(trip.name), [str(self.class_mapping.get(n, "Other")) for n in trip.name]
            trip.st.hits, trip.st.first_seen_frame = len(trip.k), trip.k[0]
        self.trips[raw_id] = trip
        self.tracks[trip.st.track_id] = trip.st
        return trip

    def _turned(self, t: _Trip) -> bool:
        y, f = t.y, t.far
        limit = max(60.0, 0.7 * t.size[f])
        if t.way == 0:
            if abs(y[-1] - y[f]) > limit:
                t.way, t.far = (1 if y[-1] > y[f] else -1), len(y) - 1
        elif (y[-1] - y[f]) * t.way > 0:
            t.far = len(y) - 1
        elif (y[f] - y[-1]) * t.way > limit:
            return True
        return False

    def update(self, det: DetectionResult, frame_idx: int) -> Tuple[List[TrackState], List[TrackState]]:
        if self._prev_frame is not None:
            gap = frame_idx - self._prev_frame
            self.step = gap if self.step is None else min(self.step, max(1, gap))
        self._prev_frame = frame_idx
        box = np.asarray(det.xyxy, np.float32).reshape(-1, 4)
        keep = np.flatnonzero(np.prod(box[:, 2:] - box[:, :2], axis=1) >= self.min_box_area)
        box, score, names = box[keep], np.asarray(det.scores)[keep], [det.class_names[i] for i in keep]
        ids = self.motion.update(box, score, names, frame_idx)
        still = {t.tid for t in self.motion.tracks if t.still}
        active: List[TrackState] = []
        self.faint: List[TrackState] = []  # seen now, but never clearly so far: only a picture is kept
        for i in np.flatnonzero(ids >= 0):
            raw = int(ids[i])
            t = self.trips.get(raw) or self._new_trip(raw)
            pt = (box[i, :2] + box[i, 2:]) / 2.0
            size = float(np.sqrt(np.prod(box[i, 2:] - box[i, :2])))
            t.add(frame_idx, float((pt - self._a) @ self._n), float((pt - self._a) @ self._u), size, box[i], float(score[i]), names[i])
            if self._turned(t):
                t = self._new_trip(raw, before=t)
            st = t.st
            st.last_bbox, st.last_score, st.last_seen_frame = box[i], float(score[i]), frame_idx
            st.last_centroid = (float(pt[0]), float(pt[1]))
            if raw in still:
                continue  # parked: nothing new to learn
            st.hits += 1
            st.raw_class_votes.append(names[i])
            st.class_votes.append(str(self.class_mapping.get(names[i], self.class_mapping.get("Other", "Other"))))
            if score[i] >= self.show_conf and (st.hits >= 3 or st.counted):
                active.append(st)
            elif st.best_quality == 0.0 and not st.counted:
                self.faint.append(st)
        live = {t.tid for t in self.motion.tracks}
        for raw in [r for r in self.trips if r not in live]:
            t = self.trips.pop(raw)
            t.ended = True
            self.old.append(t)
        return active, self._decide(frame_idx)

    def finish(self) -> List[TrackState]:
        """End of the video: decide about the vehicles still in the picture."""
        for t in self.trips.values():
            t.ended = True
        self.old += list(self.trips.values())
        self.trips = {}
        return self._decide((self._prev_frame or 0) + int(60 * self.fps))

    # ---- deciding --------------------------------------------------------------------------------
    def _speed_at_line(self, k: np.ndarray, y: np.ndarray, size: np.ndarray) -> float:
        i = int(np.argmin(np.abs(y)))
        m = np.abs(k - k[i]) <= 0.4 * self.fps
        return 0.0 if m.sum() < 3 else float(abs(np.polyfit(k[m] - k[i], y[m], 1)[0]) * self.fps / np.median(size[m]))

    def _mostly_cut_off(self, t: _Trip) -> bool:
        b, (w, h) = np.asarray(t.box), self.frame_size
        return float(((b[:, 0] < 8) | (b[:, 1] < 8) | (b[:, 2] > w - 8) | (b[:, 3] > h - 8)).mean()) > 0.5

    def _walked_in(self, t: _Trip) -> bool:
        """A person coming in at the picture edge: the half-seen box jumps, so judge the speed over the whole way."""
        if len(t.k) < 5 or max(set(t.name), key=t.name.count) not in SMALL_TYPES or not self._mostly_cut_off(t):
            return False
        return abs(t.y[-1] - t.y[0]) * self.fps / (t.k[-1] - t.k[0]) < self.walk_speed * float(np.median(t.size))

    @staticmethod
    def _on_same_person(t: _Trip, person: _Trip) -> bool:
        """A second box on head and shoulders of somebody who walks."""
        common, i, j = np.intersect1d(t.k, person.k, return_indices=True)
        if len(common) < max(3, 0.25 * len(t.k)):
            return False
        a, b = np.asarray(t.box)[i], np.asarray(person.box)[j]
        inside = np.prod(np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None), axis=1)
        return float(np.median(inside / np.prod(a[:, 2:] - a[:, :2], axis=1))) > 0.6

    def _pass_time(self, t: _Trip) -> Optional[float]:
        """Frame at which the vehicle passed the main line, or None when this trip does not count."""
        k, y, size = np.asarray(t.k, float), np.asarray(t.y), np.asarray(t.size)
        net = float(y[-1] - y[0]) if len(y) else 0.0
        if len(k) < 5 or len(k) / (k[-1] - k[0] + 1) < 0.35 / (self.step or 1) or abs(net) < self.min_trip:
            return None
        if float(np.sort(t.score)[-3:].mean()) < 0.3:
            return None
        path, at = 0.0, y[0]
        for v, s in zip(y, size):
            if abs(v - at) > 0.2 * s:
                path, at = path + abs(v - at), v
        if abs(net) < 0.5 * path:
            return None
        small = max(set(t.name), key=t.name.count) in SMALL_TYPES
        speed, near = self._speed_at_line(k, y, size), float(np.abs(y).min())
        if small and speed < self.walk_speed and not self._traffic_jam(k[-1]):
            return None  # walking pace
        if small and not self._traffic_jam(k[-1]) and (self._walked_in(t) or any(self._on_same_person(t, o) for o in (*self.trips.values(), *self.old) if o is not t and self._walked_in(o))):
            return None
        cross = np.flatnonzero(y[1:] * y[:-1] <= 0)
        when = float(k[cross[len(cross) // 2]]) if len(cross) else None
        if when is None or near > 75.0:  # never seen right at the line
            if speed < (self.walk_speed if small else 0.7) or near > float(np.median(size)) + 40.0:
                return None
        if when is None:
            if not t.ended:
                return None
            way, m = np.sign(net), min(8, len(y) - 1)
            v1, v0 = (y[-1] - y[-1 - m]) / (k[-1] - k[-1 - m]), (y[m] - y[0]) / (k[m] - k[0])
            if v1 * way > 2 and -y[-1] * way > 0 and abs(y[-1] / v1) < self.fps:      # lost just before the line
                when = float(k[-1] - y[-1] / v1)
            elif v0 * way > 2 and y[0] * way > 0 and abs(y[0] / v0) < self.fps:       # first seen just after it
                when = float(k[0] - y[0] / v0)
            else:
                return None
        i = int(np.argmin(np.abs(y)))
        edge = 0.15 * self.length + 0.5 * size[i]
        if not -edge <= t.x[i] <= self.length + edge or not self._in_zone(t.box[i]):
            return None
        if not small:
            self._last_speed = speed
        return when

    def _traffic_jam(self, now: float) -> bool:
        """Cars crawl too, so a slow two-wheeler is no sign of a person on foot."""
        v = [s for k, s in self._big_speeds if abs(now - k) < 60 * self.fps]
        return len(v) >= 3 and float(np.median(v)) < 0.5

    def _same_vehicle(self, a: _Trip, b: _Trip) -> bool:
        if (a.y[-1] - a.y[0]) * (b.y[-1] - b.y[0]) < 0 or abs(a.when - b.when) > SAME_S * self.fps:
            return False
        common, i, j = np.intersect1d(a.k, b.k, return_indices=True)
        if len(common) >= 3:
            A, B = np.asarray(a.box)[i], np.asarray(b.box)[j]
            w = np.clip(np.minimum(A[:, 2], B[:, 2]) - np.maximum(A[:, 0], B[:, 0]), 0, None)
            h = np.clip(np.minimum(A[:, 3], B[:, 3]) - np.maximum(A[:, 1], B[:, 1]), 0, None)
            inside = w * h / np.minimum(np.prod(A[:, 2:] - A[:, :2], axis=1), np.prod(B[:, 2:] - B[:, :2], axis=1))
            clear = min(np.sort(a.score)[-3:].mean(), np.sort(b.score)[-3:].mean()) >= 0.7
            return float(np.median(inside)) > (0.85 if clear else 0.5)
        at = []  # never seen together: one may continue the other, so compare the place at the line
        for t in (a, b):
            o = np.argsort(t.y)
            at.append(float(np.interp(0.0, np.asarray(t.y)[o], np.asarray(t.x)[o])))
        return abs(at[0] - at[1]) < 0.6 * max(float(np.median(a.size)), float(np.median(b.size)))

    def _decide(self, now: int) -> List[TrackState]:
        newly: List[TrackState] = []
        everyone = self.old + list(self.trips.values())
        due = []
        for t in everyone:
            if t.done or not (t.ended or (t.passed is not None and now - t.passed >= WAIT_S * self.fps)) or now < t.check_at:
                continue
            t.check_at = now + int(self.fps)
            self._last_speed = None
            when = self._pass_time(t)
            if when is None:
                if t.ended:
                    t.done = True
                    if t.before is not None:
                        self._turn(t, now, newly)
                continue
            t.when, t.done = when, True
            due.append((t, self._last_speed))
        for t, speed in sorted(due, key=lambda d: d[0].when):
            if t.before is not None and self._turn(t, now, newly):
                continue
            twin = None
            for o in everyone:
                if o is t or o.st.duplicate_of is not None:
                    continue
                if not o.st.counted:  # also about to be counted: the clearer of the two stays
                    if o.passed is None or abs(o.passed - t.when) > SAME_S * self.fps or o.strength() <= t.strength():
                        continue
                    if not o.done:
                        when = self._pass_time(o)
                        if when is None:
                            continue
                        o.when = when
                    elif not any(o is d[0] for d in due):
                        continue
                if self._same_vehicle(t, o):
                    twin = o
                    break
            if twin is not None:
                t.st.duplicate_of = twin.st.track_id
                continue
            way = "forward" if t.y[-1] >= t.y[0] else "reverse"
            if not self._allowed(way):
                continue
            if speed is not None:
                self._big_speeds.append((int(t.when), speed))
            self._mark(t, int(round(t.when)), way, newly)
        self._forget(now)
        return sorted(newly, key=lambda s: s.crossed_frame or 0)

    def _mark(self, t: _Trip, frame: int, way: str, newly: List[TrackState]) -> None:
        st = t.st
        st.counted, st.crossed_frame, st.crossed_line_idx, st.crossing_direction = True, max(0, frame), self.main_idx, way
        t.when = t.when or float(frame)
        newly.append(st)

    def _turn(self, t: _Trip, now: int, newly: List[TrackState]) -> bool:
        """A vehicle whose whole turn was seen is one vehicle, counted as a U-turn."""
        if t.turn_checked or not self.enable_uturn or t.before is None:
            return False
        t.turn_checked, b = True, t.before
        k = b.k + t.k[1:]
        every = max(1, int(round(0.08 * self.fps / (self.step or 1))))
        boxes, sizes = (b.box + t.box[1:])[::every], (b.size + t.size[1:])[::every]
        probe = TrackState(track_id=-1)
        probe.history = [(float(q[0] + q[2]) / 2, float(q[1] + q[3]) / 2) for q in boxes]
        probe.trail = list(zip(k[::every], sizes))
        if not self._uturn_seen(probe):
            return False
        way = "forward" if t.y[-1] >= t.y[0] else "reverse"
        note = f"U-turn seen from start to end, final={way}"
        if b.st.counted:
            b.st.is_uturn, b.st.crossing_direction, b.st.uturn_note = True, way, note
            self.direction_updates.append((b.st.track_id, way, note))
            t.st.duplicate_of = b.st.track_id
        elif self._allowed(way):
            t.st.is_uturn, t.st.uturn_note = True, note
            self._mark(t, t.k[0], way, newly)
        return True

    def _forget(self, now: int) -> None:
        gone = [t for t in self.old if t.done and now - t.k[-1] > 4 * self.fps]
        if gone:
            self.old = [t for t in self.old if not any(t is g for g in gone)]
            for g in gone:
                self.tracks.pop(g.st.track_id, None)
        for t in self.trips.values():
            if t.before is not None and t.turn_checked:
                t.before = None
