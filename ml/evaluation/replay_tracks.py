"""Replay the app's tracker on saved detections (CPU, no video decoding) and list suspicious tracks.
    python -m ml.evaluation.replay_tracks <recording>
"""
import json
import sys
import time

import numpy as np

from backend.config_loader import load_config
from backend.detector import UVH26_CLASSES, DetectionResult
from backend.tracker import VehicleTracker
from ml.dataset.prepare_type_crops import ROOT


def frames(rec):
    d = np.load(ROOT / f"data/interim/my_tracks/{rec}/detections.npz")["det"]
    cut = np.flatnonzero(np.diff(d[:, 0])) + 1
    for part in np.split(d, cut):
        ids = part[:, 6].astype(int)
        yield int(part[0, 0]), DetectionResult(part[:, 1:5], part[:, 5], ids, [UVH26_CLASSES[i - 1] for i in ids])


def replay(rec, cfg=None):
    cfg = cfg or load_config(ROOT / "config.yaml")
    a = json.loads((ROOT / f"data/interim/my_tracks/{rec}/setup.json").read_text())
    t = VehicleTracker(cfg, tuple(a["line_start"]), tuple(a["line_end"]), a["direction"], 25.0, road_zone=[tuple(p) for p in a["road_zone"]])
    path, counted = {}, {}
    for i, d in frames(rec):
        act, new = t.update(d, i)
        for s in new:
            counted[s.track_id] = (i, s.crossed_line_idx, s.crossing_direction)
        for s in act:
            path.setdefault(s.track_id, []).append((i, *s.last_centroid, *(s.last_bbox[2:] - s.last_bbox[:2])))
    return t, counted, {k: np.array(v) for k, v in path.items()}


if __name__ == "__main__":
    for rec in sys.argv[1:]:
        t0 = time.time(); t, counted, path = replay(rec)
        print(rec, "counted", len(counted), "uturns", sum(t.tracks[k].is_uturn for k in counted), f"{time.time() - t0:.0f}s")
        life = np.array([(p[-1, 0] - p[0, 0]) / 25 for k, p in path.items() if k in counted])
        print(" seconds on screen: median %.1f  p90 %.1f  p99 %.1f  >30s %d" % (*np.percentile(life, [50, 90, 99]), (life > 30).sum()))
        seg = {}
        for k in counted:
            p = path[k]; y = p[:, 2]; sm = np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2]))
            # road passes: runs of real movement separated by >=2 s of standing still
            win = 25
            far = [np.hypot(*(p[min(j + win, len(p) - 1), 1:3] - p[j, 1:3])) for j in range(0, len(p), 5)]
            runs, still = [], 0; cur = None
            for n, f in enumerate(far):
                j = n * 5
                if f > 25:
                    cur = cur or [j, j]; cur[1] = min(j + win, len(p) - 1); still = 0
                elif cur:
                    still += 1
                    if still >= 5: runs.append(cur); cur = None; still = 0
            if cur: runs.append(cur)
            runs = [r for r in runs if np.hypot(*(p[r[1], 1:3] - p[r[0], 1:3])) > 150]
            if len(runs) > 1: seg[k] = [(int(p[r[0], 0]), p[r[0], 1:3].astype(int).tolist(), p[r[1], 1:3].astype(int).tolist()) for r in runs]
        print(" counted tracks with 2+ separate long trips:", len(seg)); [print("  ", k, v) for k, v in list(seg.items())[:14]]
