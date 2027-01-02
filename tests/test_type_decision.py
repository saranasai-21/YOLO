"""Type decision (backend/type_decision.py) and toll-exempt Excel columns."""
from types import SimpleNamespace

import numpy as np
from openpyxl import load_workbook

from backend.config_loader import load_config
from backend.exporter import export_excel_report
from backend.tracker import TrackState
from backend.type_decision import REJECTED, TypeDecider
from backend.wheel_detector import WheelPositionDetector

FRAME = np.zeros((1000, 1000, 3), np.uint8)
NAMES = ["car_jeep_van", "bus", "truck", "tata_magic"]


def decider(probs, axles=None):
    cfg = {"class_mapping": {"Van": "Car, Jeep & Van", "Truck": "Lorry", "LCV": "Tata Ace / Pickup", "Bus": "Bus"},
           "lorry_categories": ["Lorry"], "axle_check_categories": ["Lorry", "Tata Ace / Pickup"],
           "commercial_classifier": {"special_classes": ["tata_magic"], "special_trigger_raw_classes": ["Van"],
                                     "special_min_confidence": 0.7}}
    clf = SimpleNamespace(is_ready=True, trigger_raw_classes={"Truck", "LCV", "Bus"}, min_conf=0.7, class_names=NAMES,
                          label_mapping={"car_jeep_van": "Car, Jeep & Van", "bus": "Bus", "truck": "Lorry",
                                         "tata_magic": "Tata Ace / Pickup"},
                          predict_probs=lambda f, b: np.array(probs))
    status = lambda n, c: str(max(set(n), key=n.count)) if len(n) >= 2 else "Unverified"
    wheels = SimpleNamespace(is_ready=True, active_backend="rfdetr", resolve_track_wheel_status=status,
                             map_axle_count_to_category=WheelPositionDetector.map_axle_count_to_category,
                             detect_wheel_positions_one_side=lambda f, b: (axles, 0.9 if axles else 0.0))
    return TypeDecider(cfg, clf, wheels)


def drive(d, views):
    st = TrackState(track_id=1)
    for label, size in views:
        st.hits += 1
        st.raw_class_votes.append(label)
        st.last_bbox, st.last_score = np.array([100, 100, 100 + size, 100 + size], float), 0.9
        d.observe(FRAME, st)
    return d.decide(st)


def test_close_views_outweigh_early_distant_guesses():
    cat, raw, _, _ = drive(decider([1, 0, 0, 0]), [("LCV", 30)] * 4 + [("Van", 300)] * 2)
    assert (cat, raw) == ("Car, Jeep & Van", "Van")


def test_tata_magic_goes_to_column_10_but_other_classes_cannot_change_a_car():
    assert drive(decider([0, 0, .1, .9]), [("Van", 200)] * 4)[0] == "Tata Ace / Pickup"
    assert drive(decider([0, .95, .05, 0]), [("Van", 200)] * 4)[0] == "Car, Jeep & Van"
    assert drive(decider([.4, 0, 0, .6]), [("Van", 200)] * 4)[0] == "Car, Jeep & Van"


def test_truck_axles_need_evidence():
    assert drive(decider([0, 0, 1, 0], axles=3), [("Truck", 200)] * 5)[0] == "3-Axle Truck"
    cat, _, status, _ = drive(decider([0, 0, 1, 0]), [("Truck", 200)] * 5)
    assert (cat, status) == ("Lorry", "Unverified")


def test_toll_exempt_columns_keep_entered_counts(tmp_path):
    cfg = load_config()
    iv = {"key": "k", "date": "2026-04-12", "start_str": "08:00", "end_str": "08:15"}
    rec = {"category": "Toll Exempted TRUCK", "interval_key": "k", "direction": "forward"}
    out = export_excel_report(cfg, tmp_path / "r.xlsx", [iv], [rec, {**rec, "category": "Bus"}], [], {"time_verified": True})
    ws = load_workbook(out).worksheets[0]
    assert [ws.cell(11, c).value for c in (7, 10, 11, 22, 23)] == [1, None, None, None, 1]


def test_person_is_rejected_only_with_strong_agreeing_evidence():
    def d(p):
        x = decider([1 - p, 0, 0, 0, p]); x.clf.class_names = NAMES + ["not_vehicle"]
        x.reject, x.reject_from, x.reject_conf = {"not_vehicle"}, {"Two-wheeler"}, 0.5
        x.mapping["Two-wheeler"] = "2 Wheelers"
        return x
    assert drive(d(0.95), [("Two-wheeler", 200)] * 5)[0] == REJECTED
    assert drive(d(0.95), [("Two-wheeler", 200)] * 2)[0] == REJECTED           # passes by quickly
    assert drive(d(0.3), [("Two-wheeler", 200)] * 5)[0] == "2 Wheelers"   # a rider
    assert drive(d(0.7), [("Two-wheeler", 200)] * 2)[0] == "2 Wheelers"   # one unsure frame is not enough
    assert drive(d(0.95), [("Truck", 200)] * 5)[0] != REJECTED            # never drops a truck


def test_distant_views_do_not_use_up_the_checks_of_an_approaching_truck():
    d = decider([0, 0, 1, 0])
    width = lambda b: b[2] - b[0]
    d.wheels.detect_wheel_positions_one_side = lambda f, b: (2, 0.9) if width(b) > 300 else (None, 0.0)
    views = [("Truck", s) for s in range(40, 400, 4)]
    assert drive(d, views)[0] == "2-Axle Truck"


def test_axle_misread_does_not_turn_a_clear_pickup_into_a_truck():
    d = decider([.05, 0, .95, 0], axles=3)
    d.clf.class_names = ["car_jeep_van", "bus", "lcv_or_pickup", "tata_magic"]
    d.clf.label_mapping["lcv_or_pickup"] = "Tata Ace / Pickup"
    assert drive(d, [("LCV", 200)] * 5)[0] == "Tata Ace / Pickup"


def test_early_blurry_person_like_frames_do_not_remove_a_rider():
    d = decider([0, 0, 0, 0, 0]); d.clf.class_names = NAMES + ["not_vehicle"]
    d.reject, d.reject_from, d.reject_conf = {"not_vehicle"}, {"Two-wheeler"}, 0.5
    d.mapping["Two-wheeler"] = "2 Wheelers"
    seen = []
    d.clf.predict_probs = lambda f, b: (seen.append(1), np.array([0, 0, 0, 0, 1.0] if len(seen) <= 8 else [1.0, 0, 0, 0, 0]))[1]
    assert drive(d, [("Two-wheeler", 200)] * 35)[0] == "2 Wheelers"


def test_pickups_are_not_sent_to_the_axle_check():
    cat, _, status, _ = drive(decider([0, 0, 0, 0]), [("LCV", 200)] * 5)
    assert (cat, status) == ("Tata Ace / Pickup", "N/A")
    assert drive(decider([0, 0, 0, 0], axles=3), [("LCV", 200)] * 5)[:1] == ("3-Axle Truck",)


def test_side_views_keep_the_clearest_picture_of_each_place(tmp_path):
    from backend.pipeline import keep_side_view, save_side_views
    st = TrackState(track_id=7)
    for y, score in ((300, .5), (305, .9), (600, .8)):
        st.last_bbox, st.last_score = np.array([100, y, 300, y + 200], float), score
        keep_side_view(FRAME, st)
    save_side_views(st, tmp_path)
    assert len(list(tmp_path.glob("side_id7_*.jpg"))) == 2


def test_bike_called_suv_in_glare_is_corrected_only_when_sure():
    def d(p):
        x = decider([1 - p, 0, 0, 0, p]); x.clf.class_names = NAMES + ["two_wheeler"]
        x.clf.label_mapping["two_wheeler"] = "2 Wheelers"; x.mapping["SUV"] = "Car, Jeep & Van"
        x.recheck, x.recheck_conf = {"SUV": {"two_wheeler"}}, 0.6
        return x
    assert drive(d(0.9), [("SUV", 200)] * 4)[0] == "2 Wheelers"
    assert drive(d(0.55), [("SUV", 200)] * 4)[0] == "Car, Jeep & Van"


def test_night_model_is_used_for_night_videos_only():
    from backend.commercial_classifier import CommercialVehicleClassifier
    import torch
    cfg = load_config()
    clf = CommercialVehicleClassifier(cfg)
    if not clf.is_ready or not clf.night_path or not clf.night_path.exists():
        return
    day = clf.model.classifier[2].weight.detach().clone()
    assert clf.use_night(True) is True and not torch.equal(day, clf.model.classifier[2].weight)
    assert clf.use_night(False) is False and torch.equal(day, clf.model.classifier[2].weight)
