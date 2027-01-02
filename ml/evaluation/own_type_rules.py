"""User's cameras: pick the Tata Magic / not-a-vehicle / general thresholds on the valid part of the
recordings (60-70%), then score the last 30% once. Labels were made by eye, one clear picture per track.
    python -m ml.evaluation.own_type_rules [general_min_confidence]
"""
from collections import Counter
import csv
import json
import sys

import cv2
import numpy as np

from ml.dataset.label_my_tracks import FIX
from ml.dataset.prepare_type_crops import ROOT, TYPE
from ml.evaluation import compare_types as ct

HEAVY = {"Mini-bus", "Tempo-traveller", "Bus", "LCV", "Truck", "Others"}
CARS = {"Hatchback", "Sedan", "SUV", "MUV", "Van", "Mini-bus", "Tempo-traveller", "LCV", "Three-wheeler"}
PEOPLE = {"Two-wheeler", "Bicycle"}


def load(split, net):
    det = {}
    for rec in FIX:
        src = ROOT / "data/interim" / ("my_tracks_v1" if "0412" in rec else "my_tracks") / rec
        for r in csv.DictReader((src / "tracks.csv").open(encoding="utf-8")):
            det[r["crop"]] = r["label"]
    rows = []
    for r in csv.DictReader((ROOT / "data/type_crops_v2/crops.csv").open(encoding="utf-8")):
        if r["split"] == split and r["own"] == "1":
            img = cv2.imread(str(ROOT / "data/type_crops_v2" / r["crop"]))
            x, y, w, h = (float(r[k]) for k in ("bx", "by", "bw", "bh"))
            lab, p = net(img, [(x, y, x + w, y + h)])
            rows.append((r["type"], det[r["crop"].rsplit("/", 1)[1]], lab[0], p[0]))
    return rows


def decide(d, c, p, gen, magic, reject):
    if c == "not_vehicle":
        return "not_vehicle" if d in PEOPLE and p >= reject else TYPE.get(d, "others")
    if c == "tata_magic":
        return "tata_magic" if d in CARS and p >= magic else TYPE.get(d, "others")
    return c if d in HEAVY and p >= gen else TYPE.get(d, "others")


def score(rows, *t):
    n, ok, fp = Counter(), Counter(), Counter()
    for y, d, c, p in rows:
        z = decide(d, c, p, *t); n[y] += 1; ok[y] += y == z
        if y != z: fp[z] += 1
    return {"accuracy": round(sum(ok.values()) / sum(n.values()), 4), "right": {k: f"{ok[k]}/{n[k]}" for k in n}, "wrongly_called": dict(fp)}


if __name__ == "__main__":
    net = ct.Net(); va, te = load("valid", net), load("owntest", net)
    gen = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
    grid = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 9]
    # highest accuracy on valid; ties go to the stricter threshold
    magic = max(grid, key=lambda t: (score(va, gen, t, 9)["accuracy"], t))
    reject = max(grid, key=lambda t: (score(va, gen, magic, t)["accuracy"], t))
    res = {"thresholds_from_valid": {"general": gen, "tata_magic": magic, "not_vehicle": reject},
           "valid": {"app_now": score(va, 9, 9, 9), "new": score(va, gen, magic, reject)},
           "valid_sweep": {str(t): [score(va, gen, t, 9)["accuracy"], score(va, gen, magic, t)["accuracy"]] for t in grid},
           "own_test": {"app_now": score(te, 9, 9, 9), "new": score(te, gen, magic, reject)}}
    (ROOT / f"models/own_type_rules{ct.TAG}.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))
