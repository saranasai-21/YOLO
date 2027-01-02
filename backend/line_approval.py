"""Shows the detected road area and counting lines to the user before counting starts.

The run waits until the user approves. Every change the user makes restarts the waiting time; when nothing
happens for `approval_timeout_seconds`, the run starts by itself with the lines as they are on the screen.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]
Line = Tuple[Point, Point]
MAX_LINES = 3


def clip_line(line: Line, w: int, h: int) -> Line:
    """The part of a line inside the picture, in the same order, so both ends can be seen and dragged."""
    (x1, y1), (x2, y2) = line
    t0, t1 = 0.0, 1.0
    for p, q in ((x1 - x2, x1), (x2 - x1, w - 1 - x1), (y1 - y2, y1), (y2 - y1, h - 1 - y1)):
        if abs(p) < 1e-9:
            if q < 0:
                return line
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    if t0 >= t1:
        return line
    at = lambda t: (round(x1 + t * (x2 - x1), 1), round(y1 + t * (y2 - y1), 1))  # noqa: E731
    return at(t0), at(t1)


def check_layout(lines: Any, zone: Any, w: int, h: int, min_len: float = 40.0) -> Tuple[List[Line], List[Point]]:
    """Validate what the user drew. Raises ValueError with a message the user can read."""
    def point(p: Any) -> Point:
        x, y = float(p[0]), float(p[1])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError
        return min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0)

    try:
        out_lines = [(point(a), point(b)) for a, b in lines]
        out_zone = [point(p) for p in zone]
    except (TypeError, ValueError, IndexError):
        raise ValueError("The lines could not be read. Please draw them again.") from None
    if not 1 <= len(out_lines) <= MAX_LINES:
        raise ValueError(f"Draw 1 to {MAX_LINES} counting lines.")
    if any(np.hypot(b[0] - a[0], b[1] - a[1]) < min_len for a, b in out_lines):
        raise ValueError("A counting line is too short. Draw it across the whole road.")
    if not 3 <= len(out_zone) <= 40 or cv2.contourArea(np.array(out_zone, np.float32)) < 0.01 * w * h:
        raise ValueError("The road area is too small.")
    return out_lines, out_zone


def finish_layout(lines: List[Line], zone: List[Point], ref: Line) -> Tuple[List[Line], List[Point]]:
    """Make hand-drawn lines safe to count with.

    - every line gets the same "forward" side as the detected one, whichever end was drawn first
    - the road area grows to hold the lines, because vehicles outside it are not counted
    """
    def normal(line: Line) -> np.ndarray:
        d = np.subtract(line[1], line[0])
        return np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-6)

    n_ref, n_first = normal(ref), normal(lines[0])
    if n_first @ n_ref < 0:
        lines, n_first = [(lines[0][1], lines[0][0]), *lines[1:]], -n_first
    lines = [ln if normal(ln) @ n_first >= 0 else (ln[1], ln[0]) for ln in lines]
    poly = np.array(zone, np.float32).reshape(-1, 1, 2)
    outside = [p for ln in lines for p in ln if cv2.pointPolygonTest(poly, p, True) < -1.0]
    if outside:
        hull = cv2.convexHull(np.array([*zone, *outside], np.float32)).reshape(-1, 2)
        zone = [(float(x), float(y)) for x, y in hull]
    return lines, zone


class LineApproval:
    """One waiting run. The pipeline calls `wait`; the web API calls `view`, `touch` and `approve`."""

    def __init__(self, timeout_s: float = 60.0) -> None:
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._deadline: Optional[float] = None
        self._layout: Optional[Tuple[List[Line], List[Point]]] = None
        self._info: Dict[str, Any] = {}
        self.changed = self.approved = False
        self.picture: bytes = b""

    def view(self) -> Dict[str, Any]:
        with self._lock:
            if self._deadline is None or self._done.is_set():
                return {"waiting": False, "stage": "counting" if self._done.is_set() else "finding"}
            return {"waiting": True, "stage": "waiting", "seconds_left": max(0, int(round(self._deadline - time.monotonic()))),
                    "timeout_seconds": int(self.timeout_s), **self._info}

    def touch(self, lines: Any, zone: Any, approve: bool = False) -> bool:
        """Save the user's current lines and restart the waiting time. False when counting already started."""
        with self._lock:
            if self._deadline is None or self._done.is_set():
                return False
            if not approve:  # a half-finished drawing still counts as activity
                self._deadline = time.monotonic() + self.timeout_s
            layout = check_layout(lines, zone, self._info["width"], self._info["height"])
            self.changed = self.changed or [list(map(list, ln)) for ln in layout[0]] != self._info["lines"] \
                or [list(p) for p in layout[1]] != self._info["road_zone"]
            self._layout = layout
            if approve:
                self.approved = True
                self._done.set()
            return True

    def wait(self, frame: np.ndarray, lines: List[Line], zone: List[Point], cancel: Optional[threading.Event]) -> Optional[Tuple[List[Line], List[Point]]]:
        """Block until approved, timed out or cancelled. None = keep the detected layout unchanged."""
        h, w = frame.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        zone = [(min(max(float(x), 0.0), w - 1.0), min(max(float(y), 0.0), h - 1.0)) for x, y in zone]
        with self._lock:
            self.picture = buf.tobytes() if ok else b""
            self._info = {"width": w, "height": h, "road_zone": [list(p) for p in zone],
                          "lines": [[list(a), list(b)] for a, b in (clip_line(ln, w, h) for ln in lines)]}
            self._deadline = time.monotonic() + self.timeout_s
        while not self._done.wait(0.25):
            with self._lock:
                if (cancel is not None and cancel.is_set()) or time.monotonic() >= self._deadline:
                    self._done.set()
        if not self.changed or self._layout is None:
            return None
        return finish_layout(*self._layout, ref=lines[len(lines) // 2])
