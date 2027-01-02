"""Numbered contact sheets (one clearest picture per vehicle) for checking types by eye.
    python -m ml.dataset.sheet_tracks <recording> [label,label|rest]"""
import csv
import sys

import cv2
import numpy as np

from ml.dataset.prepare_type_crops import ROOT, TYPE

rec = sys.argv[1]
D = ROOT / "data/interim/my_tracks" / rec
rows = [r for r in csv.DictReader((D / "tracks.csv").open(encoding="utf-8")) if r["rank"] == "0"]
groups = {}
for r in rows:
    t = TYPE.get(r["majority"], "others")
    groups.setdefault(t if t in ("two_wheeler", "three_wheeler", "car_jeep_van") else "heavy", []).append(r)
for g, R in groups.items():
    tiles = []
    for r in R:
        im = cv2.imread(str(D / "crops" / r["crop"]))
        im = cv2.resize(im, (150, 120))
        t = np.zeros((136, 152, 3), np.uint8); t[:120, :150] = im
        cv2.putText(t, r["track"] + ("" if g != "heavy" else " " + r["majority"][:9]), (2, 133), 0, .45, (0, 255, 255), 1)
        tiles.append(t)
    for p in range(0, len(tiles), 110):
        b = tiles[p:p + 110]; b += [np.zeros_like(tiles[0])] * (-len(b) % 11)
        cv2.imwrite(str(ROOT / f"data/interim/sheets/{rec[4:12]}_{g}_{p // 110}.jpg"),
                    np.vstack([np.hstack(b[i:i + 11]) for i in range(0, len(b), 11)]))
    print(g, len(R), "counted", sum(r["counted"] == "1" for r in R))
