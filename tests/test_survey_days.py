"""Day folders: finding videos, the queue (with a stand-in for the counting), choosing reviews and both workbooks."""
from __future__ import annotations

from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
from openpyxl import load_workbook
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

import backend.app.api.v1 as v1
import backend.survey_days as sd
from backend.app.database.models import ProcessingJob, SurveyDay, SurveyVideo, VehicleEvent
from backend.app.database.session import Base, get_db
from backend.config_loader import load_config
from backend.main import app
from backend.survey_workbooks import SURVEY_COL_ORDER, DaySheet, Header, HourSheet, Slot, TemplateError, build_daily, build_hourly

ROOT = Path(__file__).resolve().parent.parent
API = "/api/cctv-traffic/v1"


@pytest.mark.parametrize("name, want", [
    ("Uni+ DVR_ch1_main_20260421190000_20260421200000.dav", "2026-04-21T19:00:00"),
    ("ch1_20260412_0800_0900.dav", "2026-04-12T08:00:00"),
    ("2026-04-21_19-05-07.mp4", "2026-04-21T19:05:07"),
    ("21-04-2026 19.00.00.avi", "2026-04-21T19:00:00"),
    ("NVR_2026_04_21_19_00_00.mp4", "2026-04-21T19:00:00"),
    ("video12.mp4", None), ("20260421.mp4", None),
    ("2026-04-21 07-00-00 PM.mp4", "2026-04-21T19:00:00"), ("21-04-2026 12.00 AM to 01.00 AM.mp4", "2026-04-21T00:00:00"),
    ("2026-04-21_08-09.mp4", "2026-04-21T08:00:00"), ("2026-04-21_08-30.mp4", "2026-04-21T08:30:00"),
])
def test_start_time_from_the_file_name(name, want):
    got = sd.start_from_name(name)
    assert (got.isoformat() if got else None) == want


def _hours(n, first=datetime(2026, 4, 21, 8)):
    return [HourSheet(first + timedelta(hours=i), [Slot(True, {"2 Wheelers": 5 + q, "Unknown thing": 1}, {"Bus": i}) for q in range(4)]) for i in range(n)]


def test_hourly_workbook_has_one_sheet_per_hour_with_both_directions():
    data = build_hourly(ROOT / "Hourly Data.xlsx", _hours(24), Header("P & Q", "Place", "", "A to B", "B to A"))
    wb = load_workbook(io.BytesIO(data), data_only=True)
    assert wb.sheetnames[0] == "08-09" and wb.sheetnames[-1] == "07-08" and len(wb.sheetnames) == 24
    ws = wb["10-11"]
    assert (ws["D5"].value, ws["D31"].value, ws["V4"].value, ws["B11"].value, ws["B22"].value) == ("A to B", "B to A", "21-04-2026", "10:00", "11:00")
    assert [ws.cell(r, 4).value for r in (11, 14, 17, 20, 23)] == [5, 6, 7, 8, 26]
    assert ws["U11"].value == 1          # a type without a column is not lost, it goes to Others
    assert ws["G49"].value == 8          # reverse buses: 4 x 2
    assert ws["J11"].value is None       # toll columns stay empty, not 0
    assert len(ws._images) == 50         # the 25 pictures, in both forms
    assert len(data) < 1_500_000


def test_hours_without_footage_stay_empty():
    h = _hours(1)[0]
    h.slots[3] = Slot()
    ws = load_workbook(io.BytesIO(build_hourly(ROOT / "Hourly Data.xlsx", [h], Header())), data_only=True).active
    assert ws["D20"].value is None and ws["D17"].value == 7


def test_daily_workbook_has_one_sheet_per_day_and_no_old_numbers():
    data = build_daily(ROOT / "Daily Data.xlsx", [DaySheet(2, _hours(2)), DaySheet(1, _hours(24))], Header("P", "Place", "1+2", "A to B", "B to A"))
    wb = load_workbook(io.BytesIO(data), data_only=True)
    assert wb.sheetnames == ["Day 1", "Day 2"]
    one, two = wb["Day 1"], wb["Day 2"]
    assert one["C9"].value == 26 and one["W9"].value == 30 and one["W33"].value == 24 * 30
    assert one["F40"].value == 4 and one["G5"].value == "A to B" and one["G35"].value == "B to A"
    assert one["L5"].value == datetime(2026, 4, 21) == one["N5"].value and (one["Q5"].value, two["Q5"].value) == (1, 2)
    assert two["C11"].value is None and two["C20"].value is None  # the template held numbers in row 20


def test_a_wrong_template_gives_a_clear_message(tmp_path):
    from openpyxl import Workbook
    Workbook().save(tmp_path / "x.xlsx")
    with pytest.raises(TemplateError, match="1 to 21"):
        build_hourly(tmp_path / "x.xlsx", _hours(1), Header())


def test_choose_keeps_the_limit_and_shares():
    found = {"axles": [(1.0, i) for i in range(100)], "uturn": [(0.8, 200 + i) for i in range(3)], "type": [(0.5 + i / 1000, 300 + i) for i in range(100)]}
    ids = sd.choose(found, 40, {"axles": 0.5, "uturn": 0.15, "type": 1.0})
    assert len(ids) == len(set(ids)) == 40
    assert sum(i < 100 for i in ids) >= 20 and sum(200 <= i < 300 for i in ids) == 3 and 399 in ids
    assert len(sd.choose({"type": [(0.9, 1)]}, 40, {})) == 1


# ---- the whole way, with a stand-in for the counting ----
class FakePipe:
    """Writes a run like the real pipeline does, without video or models."""
    calls: list = []
    hold = None          # an Event: wait for it (or for a stop) in the middle of the video
    breaks: set = set()  # names of videos that cannot be read

    def __init__(self, cfg):
        self.cfg = cfg
        self.detector = type("D", (), {"device_str": "cuda"})()

    def process_videos(self, paths, manual_start_dt=None, run_id="", progress_cb=None, cancel_event=None, approval=None, resume_checkpoint=None, counting_lines=None, **kw):
        name = Path(paths[0]).name
        FakePipe.calls.append({"name": name, "lines": counting_lines, "approval": approval is not None, "resume": bool(resume_checkpoint)})
        if name in FakePipe.breaks:
            raise RuntimeError("Could not open video")
        rep = sd.resolve_path(self.cfg, "reports_dir")
        layout = {"width": 100, "height": 100, "counting_lines": [[[0, 50], [100, 50]]], "road_zone": None, "ocr_roi": None, "direction": "both", "approved": True}
        status = "Complete"
        progress_cb(40.0, "half")
        if FakePipe.hold is not None:
            while not FakePipe.hold.is_set() and not cancel_event.is_set():
                time.sleep(0.01)
            if cancel_event.is_set():
                status = "Partial / Interrupted"
                ck = sd.resolve_path(self.cfg, "checkpoints_dir") / f"{run_id}.json"
                ck.write_text(json.dumps({"video_paths": [str(paths[0])], "layout": layout}))
        pic = rep / f"{run_id}.jpg"
        pic.write_bytes(b"x")
        rows = [{"video_idx": 0, "track_id": i, "category": c, "wheel_status": w, "direction": "forward" if i % 2 else "reverse", "elapsed_sec": s,
                 "is_uturn": u, "doubt": d, "snapshot_path": str(pic)}
                for i, (c, w, s, u, d) in enumerate([("2 Wheelers", "N/A", 10, False, 0.01), ("Lorry", "Unverified", 1000, False, 0.2), ("Lorry", "3", 2000, False, 0.1),
                                                     ("Car, Jeep & Van", "N/A", 3601, False, 0.9), ("Car, Jeep & Van", "N/A", 5, True, 0.0)])]
        state = rep / f"{run_id}_state.json"
        state.write_text(json.dumps({"all_counted": rows}))
        return {"run_status": status, "total_vehicles": len(rows), "state_file": str(state), "layout": layout, "video_seconds": 3602.0,
                "video_start_iso": "2026-04-21T15:00:00" if manual_start_dt is None else manual_start_dt.isoformat(), "survey_metadata": {}, "processing_seconds": 60}


@pytest.fixture()
def api(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 't.db'}", connect_args={"check_same_thread": False}, future=True)
    event.listen(engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    Local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
    cfg = load_config()
    for k in ("reports_dir", "checkpoints_dir", "snapshots_dir", "annotated_videos_dir", "data_dir"):
        cfg["paths"][k] = str(tmp_path / k)
        (tmp_path / k).mkdir()
    for mod in (sd, v1):
        monkeypatch.setattr(mod, "SessionLocal", Local)
        monkeypatch.setattr(mod, "load_config", lambda: cfg)
    monkeypatch.setattr(v1, "TrafficCountingPipeline", FakePipe)
    monkeypatch.setattr(sd, "RUNNER", sd.DayRunner())
    import backend.app.api.surveys as surveys
    monkeypatch.setattr(surveys, "RUNNER", sd.RUNNER)
    monkeypatch.setattr(surveys, "load_config", lambda: cfg)
    FakePipe.calls, FakePipe.hold, FakePipe.breaks = [], None, set()

    def db():
        s = Local()
        try:
            yield s
        finally:
            s.close()
    app.dependency_overrides[get_db] = db
    client = TestClient(app)  # without "with": the start-up code must not touch the real database
    client.local, client.cfg = Local, cfg
    yield client
    app.dependency_overrides.pop(get_db, None)


def _folder(tmp_path, names):
    d = tmp_path / "Day 1"
    d.mkdir(exist_ok=True)
    for i, n in enumerate(names):
        (d / n).write_bytes(b"0" * (20_000 + i))
    return str(d)


def _wait(api, day_id, want, sec=10):
    end = time.time() + sec
    while time.time() < end:
        d = api.get(f"{API}/days/{day_id}").json()
        if d["status"] in want:
            return d
        time.sleep(0.03)
    raise AssertionError(d)


def _new_day(api, tmp_path, names=("a_20260421080000.dav", "a_20260421070000.dav", "clock.mp4")):
    s = api.post(f"{API}/surveys", json={"name": "Test", "direction_from": "A", "direction_to": "B"}).json()
    r = api.post(f"{API}/surveys/{s['id']}/days", json={"day_no": 1, "folder": _folder(tmp_path, names)})
    assert r.status_code == 200, r.text
    return s["id"], r.json()


def test_a_day_from_folder_to_excel(api, tmp_path):
    sid, day = _new_day(api, tmp_path)
    assert [v["filename"] for v in day["videos"]] == ["a_20260421070000.dav", "a_20260421080000.dav", "clock.mp4"]  # by time
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert (day["videos_done"], day["vehicles"], day["progress_pct"]) == (3, 15, 100.0)
    # The lines are shown once, at the first video, and then used for the whole day
    assert [c["approval"] for c in FakePipe.calls] == [True, False, False] and FakePipe.calls[1]["lines"] == [((0, 50), (100, 50))]
    assert day["videos"][2]["start_iso"] == "2026-04-21T15:00:00" and day["videos"][2]["time_source"] == "clock"

    rev = api.get(f"{API}/days/{day['id']}/reviews").json()
    assert sorted(x["why"] for x in rev["items"]) == ["axles"] * 3 + ["type"] * 3 + ["uturn"] * 3 and rev["left"] == 9

    hourly = load_workbook(io.BytesIO(api.get(f"{API}/days/{day['id']}/hourly.xlsx").content), data_only=True)
    assert hourly.sheetnames == ["07-08", "08-09", "15-16"]  # 2 seconds after 8:00 do not open a new hour
    assert sum(c.value or 0 for c in hourly["07-08"][23][2:23]) + sum(c.value or 0 for c in hourly["07-08"][49][2:23]) == 5
    daily = load_workbook(io.BytesIO(api.get(f"{API}/surveys/{sid}/daily.xlsx").content), data_only=True)["Day 1"]
    assert daily["T9"].value == 1 and daily["W33"].value + daily["W63"].value == 15 and "lorries" in daily["A65"].value

    # Checking a picture changes both files
    lorry = next(x for x in rev["items"] if x["why"] == "axles" and x["time"].startswith("2026-04-21T08"))
    other = next(x for x in rev["items"] if x["why"] == "type" and x["time"].startswith("2026-04-21T08"))
    assert api.patch(f"{API}/reviews/{lorry['id']}", json={"review_state": "CONFIRMED", "vehicle_category": "2-Axle Truck"}).status_code == 200
    assert api.patch(f"{API}/reviews/{other['id']}", json={"review_state": "REJECTED"}).status_code == 200
    daily = load_workbook(io.BytesIO(api.get(f"{API}/surveys/{sid}/daily.xlsx").content), data_only=True)["Day 1"]
    assert daily["T9"].value == 0 and daily["M9"].value == 1 and daily["W33"].value + daily["W63"].value == 14
    assert next(x for x in api.get(f"{API}/days/{day['id']}/reviews").json()["items"] if x["id"] == lorry["id"])["why"] == "axles"
    assert api.post(f"{API}/days/{day['id']}/accept-rest").json()["status"] == "DONE"
    everything = load_workbook(io.BytesIO(api.get(f"{API}/surveys/{sid}/hourly.xlsx").content))
    assert everything.sheetnames[0] == "Day 1 07-08"


def test_one_bad_video_does_not_stop_the_day_and_can_be_tried_again(api, tmp_path):
    FakePipe.breaks = {"a_20260421070000.dav"}
    _, day = _new_day(api, tmp_path)
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert [v["status"] for v in day["videos"]] == ["FAILED", "DONE", "DONE"] and "open" in day["videos"][0]["message"]
    first = api.get(f"{API}/days/{day['id']}/reviews").json()["items"][0]
    api.patch(f"{API}/reviews/{first['id']}", json={"review_state": "REJECTED"})
    FakePipe.breaks = set()
    api.patch(f"{API}/day-videos/{day['videos'][0]['id']}", json={"action": "retry"})
    day = _wait(api, day["id"], ("REVIEW",))
    assert day["videos_done"] == 3
    again = api.get(f"{API}/days/{day['id']}/reviews").json()["items"]
    assert next(x for x in again if x["id"] == first["id"])["checked"]  # a picture that was checked stays checked


def test_pause_then_go_on_from_the_saved_point(api, tmp_path):
    FakePipe.hold = threading.Event()
    _, day = _new_day(api, tmp_path)
    url = f"{API}/days/{day['id']}"
    api.post(f"{url}/start")
    for _ in range(300):
        if FakePipe.calls:
            break
        time.sleep(0.01)
    assert api.delete(url).status_code == 409  # not while it is being counted
    api.post(f"{url}/pause")
    day = _wait(api, day["id"], ("PAUSED",))
    assert day["vehicles"] == 0 and day["videos"][0]["status"] == "WAITING"
    FakePipe.hold.set()
    api.post(f"{url}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert [c["resume"] for c in FakePipe.calls] == [False, True, False, False] and day["vehicles"] == 15


def test_app_closed_in_the_middle(api, tmp_path):
    _, day = _new_day(api, tmp_path)
    with api.local() as db:
        db.get(SurveyDay, day["id"]).status = "RUNNING"
        v = db.get(SurveyVideo, day["videos"][0]["id"])
        v.status, v.job_id = "RUNNING", "run_dead"
        db.add(ProcessingJob(id="run_dead", status="RUNNING"))
        db.commit()
    sd.RUNNER.recover()
    assert _wait(api, day["id"], ("REVIEW",))["videos_done"] == 3
    with api.local() as db:
        assert db.get(ProcessingJob, "run_dead") is None  # nothing was saved yet, so it started again


def test_reviews_never_exceed_the_limit(api, tmp_path):
    _, day = _new_day(api, tmp_path)
    api.cfg["survey"] = {**api.cfg["survey"], "reviews_per_day": 4}
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    rev = api.get(f"{API}/days/{day['id']}/reviews").json()
    assert len(rev["items"]) == 4 and day["auto_accepted"] == 5 and rev["can_show_more"]
    with api.local() as db:
        assert len(db.execute(select(VehicleEvent).where(VehicleEvent.review_state == "REVIEW_REQUIRED")).all()) == 4
    assert len(api.post(f"{API}/days/{day['id']}/more-reviews").json()["items"]) == 9


def test_folder_mistakes(api, tmp_path):
    sid, day = _new_day(api, tmp_path)
    post = lambda n, f: api.post(f"{API}/surveys/{sid}/days", json={"day_no": n, "folder": f})  # noqa: E731
    assert post(1, str(tmp_path)).status_code == 409                       # day used
    assert post(2, str(tmp_path / "none")).status_code == 422
    assert "Day 1" in post(2, str(tmp_path / "Day 1")).json()["detail"]    # same folder twice
    week = tmp_path / "week"
    for d in (21, 23):
        (week / str(d)).mkdir(parents=True)
        (week / str(d) / f"x_202604{d}080000.dav").write_bytes(b"0" * 20_000)
    assert "different dates" in post(2, str(week)).json()["detail"]


def test_user_sets_the_hour(api, tmp_path):
    _, day = _new_day(api, tmp_path, ("v1.mp4", "v2.mp4", "v10.mp4"))
    d = api.patch(f"{API}/day-videos/{day['videos'][0]['id']}", json={"action": "time", "start_iso": "2026-04-21T08:00", "following": True}).json()
    assert [(v["filename"], v["start_iso"][11:13]) for v in d["videos"]] == [("v1.mp4", "08"), ("v2.mp4", "09"), ("v10.mp4", "10")]


def test_deleting_a_day_keeps_the_users_videos(api, tmp_path):
    _, day = _new_day(api, tmp_path)
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    job = day["videos"][0]["job_id"]
    assert api.delete(f"{API}/jobs/{job}").status_code == 409  # only through the day
    assert api.delete(f"{API}/days/{day['id']}").status_code == 200
    assert len(list((tmp_path / "Day 1").iterdir())) == 3
    with api.local() as db:
        assert not db.execute(select(VehicleEvent)).first() and not db.execute(select(ProcessingJob)).first()


def test_running_numbers_are_not_times(tmp_path):
    vids, _ = sd.scan_folder(_folder(tmp_path, [f"20260421_{i:04d}.mp4" for i in range(1, 7)]))
    assert [v["start"] for v in vids] == [None] * 6 and vids[0]["name"] == "20260421_0001.mp4"


def test_pausing_at_the_line_check_shows_the_lines_again(api, tmp_path, monkeypatch):
    def waits(self, paths, run_id="", cancel_event=None, approval=None, progress_cb=None, **kw):
        FakePipe.calls.append({"approval": approval is not None})
        while not cancel_event.is_set():
            time.sleep(0.01)
        layout = {"width": 100, "height": 100, "counting_lines": [[[0, 50], [100, 50]]], "road_zone": None, "approved": False}
        return {"run_status": "Partial / Interrupted", "total_vehicles": 0, "state_file": "", "layout": layout}
    monkeypatch.setattr(FakePipe, "process_videos", waits)
    _, day = _new_day(api, tmp_path)
    for n in (1, 2):
        api.post(f"{API}/days/{day['id']}/start")
        end = time.time() + 5
        while len(FakePipe.calls) < n and time.time() < end:
            time.sleep(0.02)
        api.post(f"{API}/days/{day['id']}/pause")
        _wait(api, day["id"], ("PAUSED",))
    assert [c["approval"] for c in FakePipe.calls] == [True, True]


def test_leaving_out_a_video_does_not_ask_for_more_work(api, tmp_path):
    api.cfg["survey"]["reviews_per_day"] = 4
    _, day = _new_day(api, tmp_path)
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert day["review"] == {"total": 4, "left": 4} and day["auto_accepted"] == 5
    assert api.post(f"{API}/days/{day['id']}/accept-rest").json()["status"] == "DONE"
    out = api.patch(f"{API}/day-videos/{day['videos'][0]['id']}", json={"action": "skip"}).json()
    assert out["status"] == "DONE" and out["review"]["left"] == 0
    back = api.patch(f"{API}/day-videos/{day['videos'][0]['id']}", json={"action": "use"}).json()
    assert back["status"] == "DONE" and back["review"]["total"] == 4 and back["auto_accepted"] == 5
    assert api.get(f"{API}/days/{day['id']}/reviews").json()["can_show_more"]


def test_a_video_read_only_in_part_can_be_counted_again(api, tmp_path, monkeypatch):
    real = FakePipe.process_videos
    monkeypatch.setattr(FakePipe, "process_videos", lambda self, paths, **kw: {**real(self, paths, **kw), "run_status": "Partial / Corrupted Stream"})
    _, day = _new_day(api, tmp_path, ("a_20260421080000.dav",))
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert day["videos"][0]["message"].startswith("Only a part")
    monkeypatch.setattr(FakePipe, "process_videos", real)
    api.patch(f"{API}/day-videos/{day['videos'][0]['id']}", json={"action": "retry"})
    day = _wait(api, day["id"], ("REVIEW",))
    assert (day["videos"][0]["message"], day["vehicles"]) == ("", 5)


def test_an_error_around_the_counting_does_not_stop_the_queue(api, tmp_path, monkeypatch):
    real, left = sd.DayRunner._save, [1]

    def save(*a):
        if left:
            left.pop()
            raise OSError("database is locked")
        real(*a)
    monkeypatch.setattr(sd.DayRunner, "_save", staticmethod(save))
    monkeypatch.setattr(sd.time, "sleep", lambda s, real_sleep=time.sleep: real_sleep(min(s, 0.02)))
    _, day = _new_day(api, tmp_path)
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert (day["videos_done"], day["vehicles"]) == (3, 15)


def test_notes_date_weather_and_waiting(api, tmp_path):
    sid, day = _new_day(api, tmp_path, ("a_20260420235500.dav", "a_20260421005500.dav"))
    assert day["date"] == "2026-04-21"  # five minutes before midnight do not make it the day before
    api.patch(f"{API}/days/{day['id']}", json={"weather": "Rainy"})
    api.post(f"{API}/days/{day['id']}/start")
    _wait(api, day["id"], ("REVIEW",))
    ws = load_workbook(io.BytesIO(api.get(f"{API}/surveys/{sid}/daily.xlsx").content), data_only=True)["Day 1"]
    assert ws["L5"].value == datetime(2026, 4, 21) and "23:00-00:00 (5 of 60 minutes)" in ws["A65"].value
    hourly = load_workbook(io.BytesIO(api.get(f"{API}/surveys/{sid}/hourly.xlsx").content))
    assert all(any(c.value == "Rainy" for row in w.iter_rows(max_row=8) for c in row) for w in hourly)


def test_a_wrong_start_time_does_not_leave_a_run_behind(api, tmp_path):
    from backend.app.database.models import VideoRecord
    (tmp_path / "x.mp4").write_bytes(b"0")
    with api.local() as db:
        db.add(VideoRecord(id=1, filename="x.mp4", source_path=str(tmp_path / "x.mp4")))
        db.commit()
    before = dict(v1.CANCEL_FLAGS_V1)
    assert api.post(f"{API}/jobs", data={"video_id": 1, "manual_start_dt": "21/04 7pm"}).status_code == 422
    assert v1.CANCEL_FLAGS_V1 == before


def test_going_back_reads_over_the_pictures(tmp_path):
    import cv2
    import numpy as np
    from backend.video_utils import PrefetchCapture
    w = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(60):
        w.write(np.full((48, 64, 3), i * 4, np.uint8))
    w.release()
    c = PrefetchCapture(str(tmp_path / "v.avi"))
    c.read()
    assert c.skip(40) and abs(int(c.read()[1].mean()) - 160) <= 2
    assert not c.skip(500)
    c.release()


# ---- power breaks ----
def _clock(*pieces, wrong=()):
    """Readings every 15 s. pieces: (first second in the file, last second, clock at the first second)"""
    out = [{"elapsed_sec": float(s), "parsed_dt": (datetime.fromisoformat(t) + timedelta(seconds=s - a)).isoformat()} for a, b, t in pieces for s in range(a, b, 15)]
    for i, t in wrong:
        out[i]["parsed_dt"] = t
    return out


T19 = datetime(2026, 4, 21, 19)


def test_clock_normal_hour_with_misread_numbers():
    r = _clock((15, 3600, "2026-04-21T19:00:15"), wrong=[(0, "2026-01-21T19:00:15"), (50, "2026-04-21T19:13:25"), (238, "")])
    assert sd.follow_clock(r, T19) == (T19, [], True)
    assert sd.follow_clock([], T19) == (T19, [], True)


def test_clock_power_break_inside_one_file():
    start, jumps, ok = sd.follow_clock(_clock((15, 300, "2026-04-21T19:00:15"), (300, 900, "2026-04-21T19:40:00")), T19)
    assert (start, ok, len(jumps)) == (T19, True, 1) and 285 <= jumps[0][0] <= 300 and jumps[0][1] == 2100


def test_clock_file_starts_later_than_its_name_says():
    assert sd.follow_clock(_clock((15, 300, "2026-04-21T19:35:15")), T19) == (datetime(2026, 4, 21, 19, 35), [], True)
    # the recorder lost its date: the name is right, and the user is told
    assert sd.follow_clock(_clock((15, 300, "2000-01-01T00:00:15")), T19) == (T19, [], False)


def test_short_files_after_power_breaks_go_to_their_own_hour(api, tmp_path, monkeypatch):
    """19:00 (5 min), 19:58:30 (5 min, over the hour) and a file with a break inside: 20:30 to 20:35, then 21:10 to 21:15."""
    real = FakePipe.process_videos
    clocks = {"a_20260421190000.dav": (300, []), "a_20260421195830.dav": (300, []),
              "a_20260421203000.dav": (600, _clock((15, 300, "2026-04-21T20:30:15"), (300, 600, "2026-04-21T21:10:00")))}

    def run(self, paths, **kw):
        res = real(self, paths, **kw)
        length, log = clocks[Path(paths[0]).name]
        state = json.loads(Path(res["state_file"]).read_text())
        for i, r in enumerate(state["all_counted"]):
            r["elapsed_sec"] = [10, 80, 100, 290, 295 if length == 300 else 400][i]
        Path(res["state_file"]).write_text(json.dumps({**state, "all_ocr_log": log}))
        return {**res, "video_seconds": float(length)}
    monkeypatch.setattr(FakePipe, "process_videos", run)
    sid, day = _new_day(api, tmp_path, tuple(clocks))
    api.post(f"{API}/days/{day['id']}/start")
    day = _wait(api, day["id"], ("REVIEW",))
    assert day["problems"] == [] and day["videos"][2]["breaks"] == [["2026-04-21T20:34:52", "2026-04-21T21:09:52"]]
    ws = load_workbook(io.BytesIO(api.get(f"{API}/surveys/{sid}/daily.xlsx").content), data_only=True)["Day 1"]
    rows = {str(ws.cell(r, 1).value)[:5]: r for r in range(9, 33)}
    total = {h: (ws.cell(r, 23).value or 0) + (ws.cell(r + 30, 23).value or 0) for h, r in rows.items()}
    assert {h: n for h, n in total.items() if n} == {"19:00": 5 + 2, "20:00": 3 + 4, "21:00": 1}
    assert "19:00-20:00 (6 of 60 minutes)" in ws["A65"].value or "19:00-20:00 (7 of 60 minutes)" in ws["A65"].value
    assert day["vehicles"] == 15


def test_new_column_is_added_to_an_old_database(tmp_path):
    from sqlalchemy import inspect, text
    from backend.app.database.bootstrap import add_new_columns
    e = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    Base.metadata.create_all(e)
    with e.begin() as c:
        c.execute(text("ALTER TABLE cctv_survey_videos DROP COLUMN clock_json"))
    add_new_columns(e)
    add_new_columns(e)
    assert "clock_json" in {c["name"] for c in inspect(e).get_columns("cctv_survey_videos")}
