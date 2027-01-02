"""Follows vehicles by how they move along the road, not by how much their boxes overlap.

At night a motorbike moves so far between two pictures that its boxes do not overlap, and glare makes the
detector unsure for many frames. Here a faint detection is still used when it is where a moving vehicle
should be next.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

SMALL = {"Two-wheeler", "Bicycle"}


def _overlap(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    w = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    return w * h / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - w * h, 1e-6)


@dataclass
class _Track:
    tid: int
    pos: np.ndarray
    size: float
    small: bool
    frame: int
    vel: np.ndarray
    box: np.ndarray
    anchor: np.ndarray  # where it was when it last really moved
    since: int  # frame of that moment
    hits: int = 1
    still: bool = False  # parked vehicle, or a sign the detector keeps mistaking for one


class MotionTracker:
    def __init__(self, road_dir: Tuple[float, float], fps: float, high: float = 0.35, start: float = 0.25, max_gap_s: float = 0.6, still_gap_s: float = 2.0, still_after_s: float = 1.5) -> None:
        d = np.asarray(road_dir, float)
        self.road = d / max(float(np.hypot(*d)), 1e-6)
        self.high, self.start = high, start
        self.max_gap, self.still_gap = max(2, round(max_gap_s * fps)), max(2, round(still_gap_s * fps))
        self.still_after = max(3, round(still_after_s * fps))
        self.per_frame = 25.0 / max(fps, 1.0)  # distances below are for 25 pictures a second
        self.tracks: List[_Track] = []
        self._next = 0

    def _costs(self, tracks: List[_Track], pos: np.ndarray, size: np.ndarray, small: np.ndarray, frame: int) -> np.ndarray:
        """How badly each box (column) fits each track (row)."""
        gap = np.array([frame - t.frame for t in tracks], float)
        vel, at = np.array([t.vel for t in tracks]), np.array([t.pos for t in tracks])
        tsize, tsmall = np.array([t.size for t in tracks]), np.array([t.small for t in tracks])
        known = np.array([t.hits >= 3 for t in tracks])
        speed = np.hypot(vel[:, 0], vel[:, 1])
        axis = np.where((known & (speed > 3.0))[:, None], vel / np.maximum(speed, 1e-6)[:, None], self.road)
        err = pos[None] - (at + vel * (gap * np.where(known, 1.0, 0.5))[:, None])[:, None]
        along = err[..., 0] * axis[:, :1] + err[..., 1] * axis[:, 1:]
        across = err[..., 1] * axis[:, :1] - err[..., 0] * axis[:, 1:]
        reach = 25.0 * self.per_frame * gap
        g_along = 0.35 * tsize + np.where(known, 0.5 * speed * gap + 8.0, reach)
        g_across = 0.25 * tsize + np.where(known, 0.2 * speed * gap + 6.0, 0.4 * reach)
        ratio = np.abs(np.log(np.maximum(size, 1.0)[None] / np.maximum(tsize, 1.0)[:, None]))
        return (along / g_along[:, None]) ** 2 + (across / g_across[:, None]) ** 2 + (ratio / 0.6) ** 2 + 0.4 * (small[None] != tsmall[:, None])

    def update(self, xyxy: np.ndarray, scores: np.ndarray, names: List[str], frame: int) -> np.ndarray:
        """Track number for every box, or -1 when it belongs to none."""
        ids = np.full(len(xyxy), -1, int)
        self.tracks = [t for t in self.tracks if frame - t.frame <= (5 * self.still_gap if t.still else self.still_gap if np.hypot(*t.vel) <= 1.0 else self.max_gap)]
        if not len(xyxy):
            return ids
        pos = (xyxy[:, :2] + xyxy[:, 2:]) / 2.0
        size = np.sqrt(np.maximum(1.0, np.prod(xyxy[:, 2:] - xyxy[:, :2], axis=1)))
        small = np.array([n in SMALL for n in names])
        free = list(self.tracks)
        # A standing vehicle keeps its own box first, so a passing one can never take it over
        still = [t for t in free if t.still]
        if still:
            C = 1.0 - np.stack([_overlap(t.box, xyxy) for t in still])
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] <= 0.4:
                    self._take(still[i], j, ids, pos, size, small, scores, xyxy, frame)
                    free.remove(still[i])
        for clear in (True, False):  # clear ones first
            wanted = np.flatnonzero((ids < 0) & ((scores >= self.high) == clear))
            if not free or not len(wanted):
                continue
            C = self._costs(free, pos[wanted], size[wanted], small[wanted], frame)
            for i, t in enumerate(free):
                if t.still:
                    C[i] += 9.0 * (_overlap(t.box, xyxy[wanted]) < 0.3)
            used = set()
            for i, j in zip(*linear_sum_assignment(np.minimum(C, 9.0))):
                if C[i, j] <= 2.5:
                    self._take(free[i], wanted[j], ids, pos, size, small, scores, xyxy, frame)
                    used.add(i)
            free = [t for i, t in enumerate(free) if i not in used]
        for k in np.flatnonzero((ids < 0) & (scores >= self.start)):
            self._next += 1
            self.tracks.append(_Track(self._next, pos[k], float(size[k]), bool(small[k]), frame, np.zeros(2), xyxy[k], pos[k], frame))
            ids[k] = self._next
        return ids

    def _take(self, t: _Track, k: int, ids: np.ndarray, pos: np.ndarray, size: np.ndarray, small: np.ndarray, scores: np.ndarray, xyxy: np.ndarray, frame: int) -> None:
        step = (pos[k] - t.pos) / (frame - t.frame)
        t.vel = step if t.hits == 1 else 0.6 * t.vel + 0.4 * step
        t.pos, t.size, t.box, t.frame, t.hits = pos[k], 0.5 * t.size + 0.5 * size[k], xyxy[k], frame, t.hits + 1
        t.small = bool(small[k]) if scores[k] >= self.high else t.small
        if np.hypot(*(pos[k] - t.anchor)) > 0.25 * t.size:
            t.anchor, t.since = pos[k], frame
        t.still = frame - t.since >= self.still_after
        ids[k] = t.tid
