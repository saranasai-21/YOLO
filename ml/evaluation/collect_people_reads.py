"""Classifier readings of every two-wheeler / cycle track on a whole recording, from saved detections.
Used to set the "person on foot" rule.   python -m ml.evaluation.collect_people_reads <recording> <out.pkl>
"""
import json
import pickle
import sys
import time

import cv2
import numpy as np

from backend.commercial_classifier import CommercialVehicleClassifier
from backend.config_loader import load_config
from backend.tracker import VehicleTracker
from backend.type_decision import view_quality
from ml.dataset.prepare_type_crops import ROOT
from ml.evaluation.replay_tracks import frames

rec, out = sys.argv[1:3]
cfg = load_config(ROOT / "config.yaml"); clf = CommercialVehicleClassifier(cfg)
a = json.loads((ROOT / f"data/interim/my_tracks/{rec}/setup.json").read_text())
t = VehicleTracker(cfg, tuple(a["line_start"]), tuple(a["line_end"]), a["direction"], 25.0, road_zone=[tuple(p) for p in a["road_zone"]])
cap = cv2.VideoCapture(str(ROOT / f"data/raw/my_cctv/{rec}.dav"))
pos, t0, R = -1, time.time(), {}
for n, (i, d) in enumerate(frames(rec)):
    act, _ = t.update(d, i)
    small = [s for s in act if s.last_bbox is not None and s.raw_class_votes[-1] in {"Two-wheeler", "Bicycle"}]
    img = None
    while pos < i:
        if not cap.grab(): break
        pos += 1
    for s in small:
        r = R.setdefault(s.track_id, {"best": 0.0, "reads": [], "crop": None})
        if img is None:
            ok, img = cap.retrieve()
            if not ok: break
        q = view_quality(s.last_bbox, s.last_score, img.shape)
        if q < 0.5 * r["best"] or (len(r["reads"]) > 40 and q <= r["best"]): continue
        p = clf.predict_probs(img, s.last_bbox)
        if p is not None: r["reads"].append((i, q, s.last_score, float(p[-1]), s.last_bbox.tolist()))
        if q > r["best"]:
            x1, y1, x2, y2 = (max(0, int(v)) for v in s.last_bbox); r["best"], r["crop"] = q, img[y1:y2, x1:x2].copy()
    if n % 5000 == 0: print(rec, i, f"{time.time() - t0:.0f}s", flush=True)
for k, r in R.items():
    s = t.tracks.get(k)
    r.update(counted=bool(s and s.counted), votes=list(s.raw_class_votes) if s else [], weights=dict(getattr(s, "label_weights", {}) or {}))
assert clf.class_names[-1] == "not_vehicle"
pickle.dump(R, open(out, "wb")); print("done", rec, len(R), f"{time.time() - t0:.0f}s")
