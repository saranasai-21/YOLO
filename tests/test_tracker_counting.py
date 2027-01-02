"""Counting rules: one count per vehicle, none for parked ones."""
import numpy as np

from backend.detector import DetectionResult
from backend.tracker import VehicleTracker

CFG = {"tracking": {"three_line_ratios": [0.2, 0.5, 0.8], "min_displacement_px": 30.0}, "class_mapping": {}}
ZONE = [(200, 0), (800, 0), (800, 1000), (200, 1000)]


def run(path, **options):
    """path: list of (x, y, size) or None per processed frame (every 2nd video frame)."""
    cfg = {**CFG, "tracking": {**CFG["tracking"], **options}}
    t = VehicleTracker(cfg, (200.0, 500.0), (800.0, 500.0), "both", 25.0, road_zone=ZONE)
    counted = []
    for n, p in enumerate(path):
        rows = [] if p is None else [p]
        box = np.array([[x - s / 2, y - s / 2, x + s / 2, y + s / 2] for x, y, s in rows], np.float32).reshape(-1, 4)
        det = DetectionResult(box, np.full(len(rows), 0.9, np.float32), np.ones(len(rows), int), ["Hatchback"] * len(rows))
        counted += [s.track_id for s in t.update(det, n * 2)[1]]
    return t, counted


def drive(y0, y1, s0, s1, n, x=500):
    return [(x, y, s) for y, s in zip(np.linspace(y0, y1, n), np.linspace(s0, s1, n))]


def test_passing_vehicle_counts_once():
    assert len(run(drive(950, 50, 200, 40, 90))[1]) == 1


def test_parked_wobble_is_not_counted():
    rng = np.random.default_rng(0)
    path = [(500 + a, 500 + b, 80) for a, b in rng.uniform(-10, 10, (300, 2))]
    assert run(path)[1] == []
    assert len(run(path, ignore_parked_wobble=False)[1]) == 1  # what used to happen


def test_parked_vehicle_that_leaves_is_counted():
    rng = np.random.default_rng(0)
    path = [(500 + a, 500 + b, 80) for a, b in rng.uniform(-10, 10, (100, 2))] + drive(500, 900, 80, 160, 50)
    assert len(run(path)[1]) == 1


def test_oncoming_vehicle_taking_over_the_id_is_counted():
    path = drive(950, 60, 200, 40, 90) + drive(60, 950, 40, 200, 90)
    t, counted = run(path)
    assert len(counted) == 2 and not any(t.tracks[i].is_uturn for i in counted)


def test_near_uturn_is_one_vehicle():
    t, counted = run(drive(950, 450, 200, 150, 60) + drive(450, 950, 150, 200, 60))
    assert len(counted) == 1 and t.tracks[counted[0]].is_uturn


def test_vehicle_hidden_for_a_moment_is_counted_once():
    path = drive(950, 50, 200, 60, 120)
    path[45:65] = [None] * 20
    assert len(run(path)[1]) == 1


def test_oncoming_vehicle_is_not_merged_with_one_that_left():
    wobble = [(500, 70, 41), (500, 74, 42), (500, 78, 43), (500, 82, 44), (500, 86, 45), (500, 90, 46)]
    path = drive(950, 66, 200, 40, 90) + wobble + [None] * 20 + drive(80, 950, 44, 200, 90, x=540)
    t, counted = run(path, split_far_tracks=False)
    assert len(t.tracks) == 2 and len(counted) == 2
