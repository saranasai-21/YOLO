import threading
import time

import numpy as np
import pytest

from backend.line_approval import LineApproval, check_layout, clip_line, finish_layout

FRAME = np.zeros((1080, 960, 3), np.uint8)
ZONE = [(100.0, 200.0), (800.0, 200.0), (900.0, 1000.0), (50.0, 1000.0)]
LINES = [((-50.0, 400.0), (1000.0, 400.0)), ((-50.0, 600.0), (1000.0, 600.0)), ((-50.0, 800.0), (1000.0, 800.0))]


def start(timeout, cancel=None):
    a, out = LineApproval(timeout), {}
    t = threading.Thread(target=lambda: out.update(r=a.wait(FRAME, LINES, ZONE, cancel)))
    t.start()
    while not a.view()["waiting"]:
        time.sleep(0.01)
    return a, t, out


def test_starts_by_itself_with_detected_lines():
    a, t, out = start(0.5)
    t.join(3)
    assert not t.is_alive() and out["r"] is None and not a.approved


def test_approve_unchanged_keeps_detected_lines():
    a, t, out = start(30)
    v = a.view()
    assert a.touch(v["lines"], v["road_zone"], approve=True)
    t.join(3)
    assert out["r"] is None and a.approved
    assert a.touch(v["lines"], v["road_zone"]) is False  # too late now


def test_changes_restart_the_wait_and_are_used():
    a, t, out = start(1.0)
    for _ in range(4):
        time.sleep(0.5)
        a.touch([[[10, 500], [900, 520]]], ZONE)
    assert t.is_alive()  # 2 s passed, but the user was busy
    t.join(4)
    assert out["r"][0] == [((10.0, 500.0), (900.0, 520.0))]


def test_half_finished_drawing_keeps_waiting():
    a, t, _ = start(30)
    with pytest.raises(ValueError):
        a.touch([], ZONE)
    with pytest.raises(ValueError):
        a.touch([[[1, 1], [5, 5]]], ZONE, approve=True)
    assert a.view()["waiting"]
    v = a.view()
    a.touch(v["lines"], v["road_zone"], approve=True)
    t.join(3)


def test_cancel_stops_waiting():
    ev = threading.Event()
    _, t, _ = start(30, ev)
    ev.set()
    t.join(3)
    assert not t.is_alive()


def test_forward_side_does_not_depend_on_drawing_order():
    drawn = [((900.0, 400.0), (10.0, 410.0)), ((10.0, 800.0), (900.0, 790.0))]
    lines, _ = finish_layout(drawn, ZONE, LINES[1])
    assert all(b[0] > a[0] for a, b in lines)


def test_road_area_grows_to_hold_the_lines():
    import cv2
    small = [(400.0, 200.0), (700.0, 200.0), (700.0, 350.0), (400.0, 350.0)]
    lines, zone = finish_layout([((20.0, 900.0), (940.0, 900.0))], small, LINES[1])
    assert cv2.pointPolygonTest(np.array(zone, np.float32), (480.0, 880.0), False) >= 0


def test_bad_numbers_are_refused():
    for bad in ([[["a", 1], [2, 3]]], [[[float("nan"), 1], [200, 300]]], None, [[[1, 2]]]):
        with pytest.raises(ValueError):
            check_layout(bad, ZONE, 960, 1080)


def test_clip_line_keeps_order_inside_picture():
    assert clip_line(LINES[0], 960, 1080) == ((0.0, 400.0), (959.0, 400.0))


def test_minute_counts():
    from backend.pipeline import minute_counts
    assert minute_counts([(5, "forward"), (59.9, "reverse"), (61, "forward"), (900, "Forward")]) == [[0, 1, 1], [1, 1, 0], [15, 1, 0]]
