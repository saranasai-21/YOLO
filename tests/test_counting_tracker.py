"""The live counter: each vehicle once at the main line, people on foot never."""
import numpy as np

from backend.counting_tracker import CountingTracker
from backend.detector import DetectionResult

CFG = {"tracking": {"three_line_ratios": [0.2, 0.5, 0.8], "min_displacement_px": 30.0}, "class_mapping": {}}
ZONE = [(200, 0), (800, 0), (800, 1000), (200, 1000)]


def drive(y0, y1, s0, s1, n, x=500, name="Hatchback", score=0.9):
    return [(x, y, s, name, score) for y, s in zip(np.linspace(y0, y1, n), np.linspace(s0, s1, n))]


def run(*paths):
    """Every path is one box (x, y, size, type, score) or None per picture, 25 pictures a second."""
    t = CountingTracker(CFG, (200.0, 500.0), (800.0, 500.0), "both", 25.0, frame_size=(1000, 1000), road_zone=ZONE)
    counted = []
    for k in range(max(map(len, paths))):
        rows = [p[k] for p in paths if k < len(p) and p[k] is not None]
        box = np.array([[x - s / 2, y - s / 2, x + s / 2, y + s / 2] for x, y, s, _, _ in rows], np.float32).reshape(-1, 4)
        counted += t.update(DetectionResult(box, np.array([r[4] for r in rows], np.float32), np.ones(len(rows), int), [r[3] for r in rows]), k)[1]
    return counted + t.finish(), t


def test_passing_vehicle_counts_once_at_the_time_it_passed():
    counted, _ = run(drive(950, 50, 200, 40, 90))
    assert len(counted) == 1 and abs(counted[0].crossed_frame - 44) <= 2


def test_vehicle_near_the_end_of_the_video_is_counted():
    assert len(run(drive(950, 300, 200, 90, 50))[0]) == 1


def test_faint_motorbike_lost_in_glare_is_counted():
    bike = drive(50, 950, 40, 150, 50, name="Two-wheeler", score=0.3)
    bike[18:28] = [None] * 10
    assert len(run(bike)[0]) == 1


def test_person_walking_is_not_counted():
    assert run(drive(900, 200, 180, 90, 350, name="Two-wheeler"))[0] == []


def test_slow_motorbike_in_a_traffic_jam_is_counted():
    cars = [[None] * (i * 300) + drive(950, 50, 220, 120, 900, x=300 + 130 * i) for i in range(3)]
    assert len(run(*cars, [None] * 1100 + drive(950, 50, 120, 80, 500, x=760, name="Two-wheeler"))[0]) == 4


def test_parked_vehicle_is_not_counted_and_does_not_take_over_a_passing_one():
    rng = np.random.default_rng(0)
    parked = [(500 + a, 480 + b, 80, "Hatchback", 0.9) for a, b in rng.uniform(-3, 3, (300, 2))]
    counted, _ = run(parked, [None] * 100 + drive(950, 50, 120, 50, 60, x=520, name="Two-wheeler"))
    assert len(counted) == 1 and counted[0].majority_raw_class() == "Two-wheeler"


def test_second_box_on_the_same_vehicle_is_not_counted():
    assert len(run(drive(950, 50, 200, 40, 90), drive(960, 56, 150, 30, 90, name="Truck", score=0.5))[0]) == 1


def test_two_motorbikes_side_by_side_are_two():
    assert len(run(*[drive(950, 50, 120, 40, 60, x=x, name="Two-wheeler") for x in (420, 560)])[0]) == 2


def test_one_leaving_and_one_arriving_at_the_far_end_are_two():
    counted, _ = run(drive(950, 60, 200, 40, 90) + drive(60, 950, 40, 200, 90))
    assert [c.crossing_direction for c in counted].count("forward") == 1 and len(counted) == 2
    assert not any(c.is_uturn for c in counted)


def test_near_uturn_is_one_vehicle():
    counted, _ = run(drive(950, 400, 200, 150, 60) + [(500, 400, 150, "Hatchback", 0.9)] * 20 + drive(400, 950, 150, 200, 60))
    assert len(counted) == 1 and counted[0].is_uturn


def test_half_seen_box_at_the_picture_edge():
    from types import SimpleNamespace
    from backend.counting_tracker import CountingTracker
    me = SimpleNamespace(frame_size=(960, 1080))
    assert CountingTracker._mostly_cut_off(me, SimpleNamespace(box=[[100, 800, 200, 1076]] * 3 + [[100, 700, 200, 900]]))
    assert not CountingTracker._mostly_cut_off(me, SimpleNamespace(box=[[100, 800, 200, 1076]] + [[100, 700, 200, 900]] * 3))
