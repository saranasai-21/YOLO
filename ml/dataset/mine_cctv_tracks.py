"""Run the app's detector + tracker over a recording and keep the clearest crops of each moving vehicle.

    python -m ml.dataset.mine_cctv_tracks data/raw/my_cctv/<file>.dav
Writes data/interim/my_tracks/<file>/{crops/*.jpg,tracks.csv}. Stays on this computer.
"""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np

from backend.auto_setup import detect_initial_setup
from backend.config_loader import load_config
from backend.detector import RTDETRv2Detector
from backend.ocr_timestamp import TimestampOCR
from backend.tracker import VehicleTracker

ROOT = Path(__file__).resolve().parents[2]
KEEP, MARGIN = 3, 0.15


def main(video: Path) -> None:
    cfg = load_config(ROOT / "config.yaml")
    det = RTDETRv2Detector(cfg)
    fps, skip = 25.0, int(cfg["video"]["frame_skip"])
    a = detect_initial_setup(cfg, video, fps, det, TimestampOCR(cfg))
    print("setup", {k: a.get(k) for k in ("road_zone", "line_start", "line_end", "direction", "ocr_start_dt_iso")}, flush=True)
    trk = VehicleTracker(cfg, tuple(a["line_start"]), tuple(a["line_end"]), str(a.get("direction", "both")), fps,
                         road_zone=[tuple(p) for p in a["road_zone"]] if a.get("road_zone") else None)
    out = ROOT / "data/interim/my_tracks" / video.stem
    (out / "crops").mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue(32)

    def read() -> None:
        cap, i, bad = cv2.VideoCapture(str(video)), 0, 0
        while bad < 50:
            if i % skip:
                ok = cap.grab()
            else:
                ok, fr = cap.read()
                if ok:
                    q.put((i, fr))
            bad = 0 if ok else bad + 1
            i += 1
        q.put(None)

    threading.Thread(target=read, daemon=True).start()
    best, at_cross, n, t0, batch, done = {}, {}, 0, time.time(), [], False
    saved = []  # every detection, so tracking can be replayed without the graphics card
    while not done:
        item = q.get()
        done = item is None
        if item:
            batch.append(item)
        if batch and (done or len(batch) == det.batch_size):
            for (i, fr), d in zip(batch, det.detect_batch([b[1] for b in batch])):
                n += 1
                saved.append(np.column_stack([np.full(len(d.scores), i), d.xyxy, d.scores, d.class_ids]).astype(np.float32))
                active, newly = trk.update(d, i)
                for st in newly:
                    at_cross[st.track_id] = (i, st.majority_raw_class(), st.hits)
                H, W = fr.shape[:2]
                for st in active:
                    x1, y1, x2, y2 = (float(v) for v in st.last_bbox)
                    w, h = x2 - x1, y2 - y1
                    if min(w, h) < 32:
                        continue
                    edge = x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4
                    s = w * h * st.last_score * (0.3 if edge else 1.0)
                    L = best.setdefault(st.track_id, [])
                    near = next((k for k, b in enumerate(L) if abs(b[1] - i) < 8), None)
                    if near is not None:
                        if L[near][0] >= s:
                            continue
                        L.pop(near)
                    elif len(L) == KEEP and L[-1][0] >= s:
                        continue
                    X1, Y1 = max(0, int(x1 - w * MARGIN)), max(0, int(y1 - h * MARGIN))
                    X2, Y2 = min(W, int(x2 + w * MARGIN) + 1), min(H, int(y2 + h * MARGIN) + 1)
                    L.append((s, i, fr[Y1:Y2, X1:X2].copy(), (x1 - X1, y1 - Y1, w, h), st.raw_class_votes[-1], edge))
                    L.sort(key=lambda b: -b[0]); del L[KEEP:]
                if n % 2500 == 0:
                    print(f"{i / fps / 60:.1f} min of video, {len(at_cross)} counted, {n / (time.time() - t0):.0f} frames/s", flush=True)
            batch = []
    np.savez_compressed(out / "detections.npz", det=np.concatenate(saved))
    (out / "setup.json").write_text(json.dumps({k: a.get(k) for k in ("road_zone", "line_start", "line_end", "direction")}))
    rows = []
    for tid, L in best.items():
        st = trk.tracks[tid]
        if st.displacement_px() < 30 and tid not in at_cross:
            continue  # parked
        c = at_cross.get(tid)
        for k, (s, i, crop, (x, y, w, h), lab, edge) in enumerate(L):
            name = f"{video.stem[:12]}_{tid}_{k}.jpg"
            cv2.imwrite(str(out / "crops" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
            rows.append([name, tid, k, i, round(x, 1), round(y, 1), round(w, 1), round(h, 1), lab, int(edge), st.hits,
                         st.majority_raw_class(), "|".join(f"{a}:{b}" for a, b in Counter(st.raw_class_votes).most_common()),
                         int(c is not None), c[0] if c else "", c[1] if c else "", c[2] if c else "", st.crossing_direction])
    with (out / "tracks.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow("crop track rank frame bx by bw bh label edge hits majority votes counted cross_frame cross_label cross_hits direction".split())
        wr.writerows(rows)
    print(f"DONE {n} frames, {len(at_cross)} counted, {len({r[1] for r in rows})} tracks, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
