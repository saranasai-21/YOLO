"""Clean, readable traffic CCTV processing pipeline.

Handles: preflight checks, auto-setup, batched detection (GPU OOM -> CPU fallback),
3-line + U-turn tracking, Stage-2 commercial & axle classification, atomic checkpoints,
non-essential failure isolation, Excel export, start-time regen, direction swap, and
optional Daily Data.xlsx updates.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.auto_setup import detect_initial_setup
from backend.line_approval import LineApproval
from backend.commercial_classifier import CommercialVehicleClassifier
from backend.type_decision import REJECTED, TypeDecider, view_quality
from backend.config_loader import ensure_output_dirs, resolve_path
from backend.detector import RTDETRv2Detector
from backend.exporter import export_excel_report, update_daily_data_workbook
from backend.ocr_timestamp import TimeIntervalManager, TimestampOCR
from backend.preflight import run_preflight_checks
from backend.counting_tracker import CountingTracker
from backend.tracker import Point
from backend.video_utils import PrefetchCapture, detect_visibility_mode, enhance_frame_for_fog_or_night, is_frame_valid, prepare_video_for_opencv
from backend.wheel_detector import WheelPositionDetector

logger = logging.getLogger(__name__)


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _view(frame: np.ndarray, bbox: Any, pad: float) -> Tuple[np.ndarray, np.ndarray]:
    """A copy of the vehicle with the road around it, and the box inside that copy."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    ox, oy = max(0, int(x1 - px)), max(0, int(y1 - py))
    return frame[oy:min(h, int(y2 + py) + 1), ox:min(w, int(x2 + px) + 1)].copy(), np.array([x1 - ox, y1 - oy, x2 - ox, y2 - oy])


def keep_side_view(frame: np.ndarray, st: Any, places: int = 6) -> None:
    """Keep the clearest picture of a lorry at each place on the road, so its axles can be checked by eye."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in st.last_bbox)
    if x2 - x1 < 70 or y2 - y1 < 45:
        return
    place, q = int((y1 + y2) / 2 / h * places), view_quality(st.last_bbox, st.last_score, frame.shape)
    if place in st.side_views and st.side_views[place][0] >= q:
        return
    px, py = (x2 - x1) * 0.06, (y2 - y1) * 0.06
    crop = frame[max(0, int(y1 - py)):min(h, int(y2 + py) + 1), max(0, int(x1 - px)):min(w, int(x2 + px) + 1)].copy()
    st.side_views[place] = (q, crop)


def save_side_views(st: Any, out_dir: Path, most: int = 4) -> None:
    views = sorted(st.side_views.items(), key=lambda v: -v[1][0])[:most]
    for n, (_, (_, crop)) in enumerate(sorted(views)):
        cv2.imwrite(str(out_dir / f"side_id{st.track_id}_{n}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _load_state(cfg: Dict[str, Any], run_id: str) -> Tuple[Path, Dict[str, Any]]:
    state_path = resolve_path(cfg, "reports_dir") / f"{run_id}_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Saved run state not found: {state_path}")
    return state_path, json.loads(state_path.read_text(encoding="utf-8"))


def _build_intervals(cfg: Dict[str, Any], video_spans: List[Dict[str, Any]], ocr_log: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for sp in video_spans:
        s_dt = datetime.fromisoformat(sp["start_dt_iso"])
        e_dt = datetime.fromisoformat(sp["end_dt_iso"])
        tm = TimeIntervalManager(cfg, start_dt=s_dt, time_verified=bool(sp.get("time_verified", True)))
        for iv in tm.generate_intervals(e_dt):
            for entry in ocr_log:
                flag = entry.get("flag", "")
                if flag and flag != "OK" and entry.get("expected_dt"):
                    try:
                        edt = datetime.fromisoformat(entry["expected_dt"])
                        if iv["start_dt"] <= edt < iv["end_dt"] and flag not in iv["ocr_flags"]:
                            iv["ocr_flags"].append(flag)
                    except ValueError:
                        pass
            if iv["key"] not in merged:
                merged[iv["key"]] = iv
            else:
                cur = merged[iv["key"]]
                cur["ocr_flags"] = sorted(set(cur["ocr_flags"]) | set(iv["ocr_flags"]))
                cur["coverage_seconds"] = round(cur["coverage_seconds"] + iv["coverage_seconds"], 1)
                cur["is_partial"] = cur["coverage_seconds"] < (tm.interval_minutes * 60.0 - tm.partial_tolerance_sec)
    return sorted(merged.values(), key=lambda x: x["start_dt"])


def validate_counting_line(
    line_start: Optional[Point],
    line_end: Optional[Point],
    road_zone: Optional[List[Point]],
    min_len_px: float = 40.0,
) -> Tuple[bool, str]:
    if not line_start or not line_end:
        return False, "No counting line supplied"
    length = float(np.hypot(line_end[0] - line_start[0], line_end[1] - line_start[1]))
    if length < min_len_px:
        return False, f"Counting line too short ({length:.1f}px < {min_len_px:.0f}px)"
    if road_zone and len(road_zone) >= 3:
        poly = np.array(road_zone, dtype=np.float32).reshape((-1, 1, 2))
        for t in np.linspace(0.0, 1.0, 21):
            px = float(line_start[0] + t * (line_end[0] - line_start[0]))
            py = float(line_start[1] + t * (line_end[1] - line_start[1]))
            if cv2.pointPolygonTest(poly, (px, py), True) >= -30.0:
                return True, ""
        return False, "Counting line lies completely outside the active road zone"
    return True, ""


def minute_counts(rows: Any) -> List[List[int]]:
    """[minute of the video, forward, reverse] from (elapsed seconds, direction) pairs."""
    out: Dict[int, List[int]] = {}
    for sec, direction in rows:
        out.setdefault(int(sec // 60), [0, 0])[1 if str(direction).lower() == "reverse" else 0] += 1
    return [[m, *v] for m, v in sorted(out.items())]


def _log(events: List[Dict[str, Any]], stage: str, severity: str, message: str) -> None:
    events.append({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "severity": severity, "message": message})


class TrafficCountingPipeline:
    """Runs detection, tracking, OCR validation, Stage-2 axle check, and Excel export."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        ensure_output_dirs(cfg)
        self.detector = RTDETRv2Detector(cfg)
        self.wheel_detector = WheelPositionDetector(cfg)
        self.commercial_clf = CommercialVehicleClassifier(cfg)
        self.decider = TypeDecider(cfg, self.commercial_clf, self.wheel_detector)
        self.ocr = TimestampOCR(cfg)

    def _guard_line(self, start: Optional[Point], end: Optional[Point], zone: Optional[List[Point]], w: int, h: int, events: list) -> Tuple[Point, Point]:
        min_len = float(self.cfg.get("tracking", {}).get("min_line_length_px", 40.0))
        ok, reason = validate_counting_line(start, end, zone, min_len)
        if ok:
            return start, end  # type: ignore[return-value]
        if zone and len(zone) >= 3:
            xs = [p[0] for p in zone]
            ys = [p[1] for p in zone]
            ym = (min(ys) + max(ys)) * 0.5
            repaired = ((min(xs), ym), (max(xs), ym))
        else:
            ym = h * float(self.cfg.get("automation", {}).get("fallback_line_y_ratio", 0.55))
            repaired = ((0.0, ym), (float(w), ym))
        _log(events, "CountingLineGuard", "WARN", f"Replaced invalid line ({reason}) with road-spanning line.")
        return repaired

    def process_videos(
        self,
        video_paths: List[str | Path],
        line_start: Optional[Point] = None,
        line_end: Optional[Point] = None,
        direction: Optional[str] = None,
        ocr_roi: Optional[Tuple[int, int, int, int]] = None,
        road_zone: Optional[List[Point]] = None,
        manual_start_dt: Optional[datetime] = None,
        run_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        resume_checkpoint: Optional[Dict[str, Any]] = None,
        skip_auto_setup: bool = False,
        survey_metadata: Optional[Dict[str, str]] = None,
        visibility_mode: str = "normal",
        preview_cb: Optional[Callable[[bytes], None]] = None,
        counts_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        counting_lines: Optional[List[Tuple[Point, Point]]] = None,
        approval: Optional[LineApproval] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        vcfg, rcfg = self.cfg["video"], self.cfg.get("reliability", {})
        vis_mode = (visibility_mode or str(vcfg.get("visibility_mode", "normal"))).lower()
        if vis_mode == "auto":  # decided from the first picture of the video
            v_cap = cv2.VideoCapture(str(video_paths[0]))
            vis_mode = detect_visibility_mode(v_cap.read()[1])
            v_cap.release()
        is_foggy = vis_mode in ("foggy", "fog")
        night_types = self.commercial_clf.use_night(vis_mode == "night")
        orig_conf_thresh = self.detector.conf_thresh
        if is_foggy:
            self.detector.conf_thresh = float(vcfg.get("foggy_confidence_threshold", 0.24))
        road_conf_thresh = self.detector.conf_thresh
        last_preview_t = 0.0
        frame_skip = max(1, int(vcfg.get("frame_skip", 1)))
        save_snaps = bool(vcfg.get("save_snapshots", True))
        save_video = bool(vcfg.get("save_annotated_video", True))
        pad_ratio = float(vcfg.get("snapshot_padding_ratio", 0.12))
        jpeg_q = int(vcfg.get("jpeg_quality", 92))
        codec = str(vcfg.get("annotated_codec", "mp4v"))
        default_fps = float(vcfg.get("default_fps_fallback", 25.0))
        ckpt_every = max(10, int(rcfg.get("checkpoint_interval_frames", 250)))
        max_retries = max(1, int(rcfg.get("max_retries", 3)))
        max_bad = max(5, int(rcfg.get("max_consecutive_bad_frames", 50)))

        lorry_cats = set(self.cfg.get("lorry_categories", ["Lorry"]))
        axle_cats = set(self.cfg.get("axle_check_categories", list(lorry_cats)))
        unverified = str(self.cfg.get("wheel_detection", {}).get("unverified_label", "Unverified"))

        snap_dir = resolve_path(self.cfg, "snapshots_dir") / run_id
        ann_dir = resolve_path(self.cfg, "annotated_videos_dir")
        rep_dir = resolve_path(self.cfg, "reports_dir")
        ckpt_dir = resolve_path(self.cfg, "checkpoints_dir")
        cache_dir = resolve_path(self.cfg, "data_dir") / "converted_cache"
        for d in (snap_dir, ann_dir, rep_dir, ckpt_dir, cache_dir):
            d.mkdir(parents=True, exist_ok=True)
        ckpt_path, excel_path, state_path = ckpt_dir / f"{run_id}.json", rep_dir / f"{run_id}_vehicle_counts.xlsx", rep_dir / f"{run_id}_state.json"

        ck = resume_checkpoint or {}
        all_counted: List[Dict[str, Any]] = list(ck.get("all_counted", []))
        all_ocr_log: List[Dict[str, Any]] = list(ck.get("all_ocr_log", []))
        skipped_ranges: List[Dict[str, Any]] = list(ck.get("skipped_ranges", []))
        events: List[Dict[str, Any]] = list(ck.get("processing_events", []))
        video_spans: List[Dict[str, Any]] = list(ck.get("video_spans", []))
        annotated_outputs: List[str] = list(ck.get("annotated_videos", []))
        start_v_idx = int(ck.get("video_idx", 0))
        resume_f_idx = int(ck.get("last_frame_idx", -1))
        total_processed = int(ck.get("total_processed_frames", 0))
        prev_end_dt: Optional[datetime] = datetime.fromisoformat(ck["prev_video_end_dt"]) if ck.get("prev_video_end_dt") else None

        run_status, time_ok_all, time_source = "Complete", True, "OCR Verified"
        layout: Dict[str, Any] = dict(ck.get("layout") or {})  # road, lines and clock place, for the next video of the same camera
        self.detector.fallback_events.clear()

        try:
            pre = run_preflight_checks(self.cfg, video_paths)
            for chk in pre["checks"]:
                if chk["status"] != "ok":
                    _log(events, f"Preflight:{chk['name']}", chk["status"].upper(), f"{chk['detail']} {chk.get('fix', '')}".strip())
            if not pre["ok"]:
                raise RuntimeError("Preflight check failed: " + " | ".join(f"{c['name']}: {c['detail']}" for c in pre["checks"] if c["status"] == "error"))

            _log(events, "VisibilityMode", "INFO", f"Mode={vis_mode} (conf_thresh={self.detector.conf_thresh:.2f}, type model={'night' if night_types else 'day'})")
            if self.wheel_detector.active_backend == "grounding_dino":
                _log(events, "WheelDetector", "INFO", f"Auto zero-shot axle detection active ({self.wheel_detector.zs_model_id}, Apache-2.0).")
            elif self.wheel_detector.active_backend == "rfdetr":
                _log(events, "WheelDetector", "INFO", f"Trained RF-DETR axle model active ({self.wheel_detector.rfdetr_path.name}).")
            elif not self.wheel_detector.is_ready:
                _log(events, "WheelDetector", "WARN", f"No wheel detector active; recording '{unverified}' for lorries.")

            if self.commercial_clf.is_ready:
                _log(events, "TypeClassifier", "INFO", f"Vehicle-type classifier active ({self.commercial_clf.weights_path.name}).")
            elif self.commercial_clf.enabled:
                _log(events, "TypeClassifier", "WARN", f"Classifier file missing or unreadable ({self.commercial_clf.weights_path.name}); using detector types only.")

            for v_idx in range(start_v_idx, len(video_paths)):
                if cancel_event and cancel_event.is_set():
                    run_status = "Partial / Interrupted"
                    break
                vpath_orig = Path(video_paths[v_idx])
                vpath, vinfo = prepare_video_for_opencv(vpath_orig, cache_dir, default_fps=default_fps)
                fps, width, height = float(vinfo["fps"]), int(vinfo["width"]), int(vinfo["height"])
                total_frames = int(vinfo.get("total_frames", 0) or vinfo.get("frame_count", 0) or 0)

                self.detector.conf_thresh = road_conf_thresh
                if progress_cb and not resume_checkpoint:
                    progress_cb(0.0, "Finding the road and the counting lines...")
                eff_zone, eff_s, eff_e, eff_dir, eff_roi = road_zone, line_start, line_end, direction, ocr_roi
                auto_dt, auto_ok = None, False
                if not skip_auto_setup and (eff_s is None or eff_e is None or eff_roi is None):
                    auto = detect_initial_setup(self.cfg, vpath, fps, self.detector, self.ocr, user_ocr_roi=eff_roi)
                    eff_zone = eff_zone or ([tuple(p) for p in auto["road_zone"]] if auto.get("road_zone") else None)
                    eff_s = eff_s or tuple(auto["line_start"])
                    eff_e = eff_e or tuple(auto["line_end"])
                    eff_dir = eff_dir or str(auto.get("direction", "both"))
                    eff_roi = eff_roi or (tuple(int(v) for v in auto["ocr_roi"]) if auto.get("ocr_roi") else None)
                    auto_ok = bool(auto.get("ocr_verified"))
                    auto_dt = datetime.fromisoformat(auto["ocr_start_dt_iso"]) if auto.get("ocr_start_dt_iso") else None
                eff_s, eff_e = self._guard_line(eff_s, eff_e, eff_zone, width, height, events)
                eff_dir = eff_dir or "both"

                if v_idx == 0 and manual_start_dt is not None:
                    start_dt, time_verified, time_source = manual_start_dt, True, "Manual Start Time"
                elif auto_ok and auto_dt is not None:
                    start_dt, time_verified, time_source = auto_dt, True, "OCR Verified"
                elif eff_roi is not None and self.ocr.enabled:
                    ores = self.ocr.auto_locate_and_verify_start_time(str(vpath), fps=fps, user_roi=eff_roi)
                    if ores.get("verified") and ores.get("start_dt"):
                        start_dt, time_verified, time_source = ores["start_dt"], True, "OCR Verified"
                    else:
                        start_dt, time_verified = prev_end_dt if (prev_end_dt and time_ok_all) else datetime(1970, 1, 1), bool(prev_end_dt and time_ok_all)
                else:
                    start_dt, time_verified = prev_end_dt if (prev_end_dt and time_ok_all) else datetime(1970, 1, 1), bool(prev_end_dt and time_ok_all)

                if not time_verified:
                    time_ok_all = False
                    time_source = str(self.cfg.get("ocr", {}).get("unverified_time_label", "Time unverified"))

                time_mgr = TimeIntervalManager(self.cfg, start_dt=start_dt, time_verified=time_verified, previous_video_end_dt=prev_end_dt if time_verified else None)
                tracker = CountingTracker(self.cfg, eff_s, eff_e, eff_dir, fps, frame_size=(width, height), road_zone=eff_zone, counting_lines=counting_lines)
                if approval is not None and v_idx == 0 and not resume_checkpoint:
                    a_cap = cv2.VideoCapture(str(vpath))
                    a_ok, a_fr = a_cap.read()
                    a_cap.release()
                    if a_ok and a_fr is not None:
                        if progress_cb:
                            progress_cb(0.0, "Waiting for you to check the counting lines...")
                        full = [(0.0, 0.0), (width - 1.0, 0.0), (width - 1.0, height - 1.0), (0.0, height - 1.0)]
                        t_wait = time.perf_counter()
                        drawn = approval.wait(a_fr, tracker.lines, eff_zone or full, cancel_event)
                        t0 += time.perf_counter() - t_wait  # waiting is not processing time
                        if drawn:
                            counting_lines, eff_zone = drawn
                            eff_s, eff_e = counting_lines[len(counting_lines) // 2]
                            tracker = CountingTracker(self.cfg, eff_s, eff_e, eff_dir, fps, frame_size=(width, height), road_zone=eff_zone, counting_lines=counting_lines)
                        _log(events, "CountingLines", "INFO", ("Approved by the user" if approval.approved else "Started without an answer")
                             + (", lines changed by hand." if drawn else ", detected lines kept."))
                        if progress_cb:
                            progress_cb(0.0, "Starting to count...")

                layout = {
                    "width": width, "height": height, "counting_lines": [[list(map(float, a)), list(map(float, b))] for a, b in tracker.lines],
                    "road_zone": [list(map(float, p)) for p in eff_zone] if eff_zone else None,
                    "ocr_roi": [int(v) for v in eff_roi] if eff_roi else None, "direction": eff_dir,
                    "approved": bool((approval and approval.approved) or layout.get("approved")),
                }
                # Faint boxes matter now: a vehicle behind glare is still followed by its movement
                self.detector.conf_thresh = min(road_conf_thresh, float(self.cfg["tracking"].get("follow_confidence", 0.20)))

                if resume_checkpoint and v_idx == start_v_idx:  # numbers of the vehicles counted before the stop are taken
                    tracker.first_id(1 + max((int(r["track_id"]) for r in all_counted if r["video_idx"] == v_idx), default=0))

                # Save lightweight Original + Detected (road zone & 3 lines) thumbnails for Video Library
                if v_idx == 0:
                    try:
                        t_cap = cv2.VideoCapture(str(vpath))
                        ok_t, t_fr = t_cap.read()
                        t_cap.release()
                        if ok_t and is_frame_valid(t_fr):
                            cv2.imwrite(str(rep_dir / f"{run_id}_thumb_original.jpg"), t_fr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                            t_det = t_fr.copy()
                            if eff_zone and len(eff_zone) >= 3:
                                cv2.polylines(t_det, [np.array([[int(x), int(y)] for x, y in eff_zone], dtype=np.int32)], True, (255, 255, 0), 3)
                            for li, (la, lb) in enumerate(tracker.lines or [(eff_s, eff_e)]):
                                lcol = (0, 0, 255) if (li == 1 or len(tracker.lines) == 1) else (0, 190, 255)
                                cv2.line(t_det, (int(la[0]), int(la[1])), (int(lb[0]), int(lb[1])), lcol, 4 if li == 1 else 2)
                            if eff_roi:
                                cv2.rectangle(t_det, (int(eff_roi[0]), int(eff_roi[1])), (int(eff_roi[2]), int(eff_roi[3])), (255, 200, 0), 2)
                            cv2.imwrite(str(rep_dir / f"{run_id}_thumb_detected.jpg"), t_det, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    except Exception as exc:
                        _log(events, "Thumbnails", "WARN", f"Thumbnail save skipped: {exc}")

                writer = None
                if save_video:
                    ann_path = ann_dir / f"{run_id}_{vpath_orig.stem}_annotated.mp4"
                    try:
                        writer = cv2.VideoWriter(str(ann_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
                        if writer.isOpened():
                            if str(ann_path) not in annotated_outputs:
                                annotated_outputs.append(str(ann_path))
                        else:
                            writer = None
                    except Exception as exc:
                        writer = None
                        _log(events, "AnnotatedVideo", "WARN", f"VideoWriter unavailable: {exc}")

                cap = PrefetchCapture(str(vpath))
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open video: {vpath}")

                # Auto-read Origin & Destination directly from burned-in video OSD if not manually overridden
                smeta_cur = dict(survey_metadata or {})
                cur_from = str(smeta_cur.get("direction_from") or "").strip()
                cur_to = str(smeta_cur.get("direction_to") or "").strip()
                if (not cur_from or cur_from.lower() == "origin" or not cur_to or cur_to.lower() == "destination") and v_idx == 0:
                    ok0, fr0 = cap.read()
                    if ok0 and is_frame_valid(fr0):
                        try:
                            o_name, d_name, o_raw = self.ocr.auto_read_route_from_frame(fr0)
                            if o_name and d_name:
                                smeta_cur["direction_from"] = o_name
                                smeta_cur["direction_to"] = d_name
                                smeta_cur["direction_label"] = f"{o_name} to {d_name}"
                                survey_metadata = smeta_cur
                                _log(events, "RouteOSD", "INFO", f"Auto-detected route from video: {o_name} -> {d_name} (raw: '{o_raw}')")
                            else:
                                _log(events, "RouteOSD", "INFO", f"No 'X TO Y' route OSD found on frame 0 (raw: '{o_raw[:60]}').")
                        except Exception as exc:
                            _log(events, "RouteOSD", "WARN", f"Route OSD error: {exc}")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                start_f = resume_f_idx + 1 if (resume_checkpoint and v_idx == start_v_idx and resume_f_idx >= 0) else 0
                resumed_at = start_f
                if start_f > 0:  # go back a little, so vehicles near the line at that moment are not lost
                    start_f = max(0, start_f - int(30 * fps))
                    tell = (lambda part: progress_cb(round(min(98.0, 100.0 * resumed_at / max(total_frames, resumed_at)), 1), f"Going back to where it stopped: {part:.0%}")) if progress_cb else None
                    if any(r.get("video") == vpath_orig.name for r in skipped_ranges) or not cap.skip(start_f, cancel_event, tell):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)  # damaged places were jumped over before: only a jump is possible

                f_idx, last_good, bad_cnt, bad_start, bad_jumps = start_f, start_f - 1, 0, None, 0
                max_bad_jumps = int(rcfg.get("max_bad_gop_jumps", 12))
                ocr_every = max(1, int(round(self.ocr.sample_every_n_seconds * fps)))
                b_frames, b_indices, b_target = [], [], max(1, self.detector.batch_size)

                pending: Dict[int, Tuple[Any, Dict[str, Any], datetime]] = {}  # counted, type still provisional
                settle_frames = int(round(fps * float(self.cfg.get("commercial_classifier", {}).get("settle_seconds", 2.0))))

                def _settle(now_idx: Optional[int]) -> bool:
                    """Fix the type of counted vehicles that have left (all of them when now_idx is None)."""
                    changed = False
                    for tid, (st, rec, dt) in list(pending.items()):
                        if now_idx is not None and now_idx - st.last_seen_frame <= settle_frames:
                            continue
                        del pending[tid]
                        try:
                            cat, raw_cls, w_status, note = self.decider.decide(st)
                            if cat == REJECTED:
                                all_counted[:] = [r for r in all_counted if r is not rec]
                                if rec["snapshot_path"]:
                                    Path(rec["snapshot_path"]).unlink(missing_ok=True)
                                _log(events, "TypeDecision", "INFO", f"Track #{tid} removed from the count, not a vehicle: {note}")
                                st.best_view, changed = None, True
                                continue
                            if not any(r is rec for r in all_counted):  # looked like a person at first, is a vehicle
                                all_counted.append(rec)
                                all_counted.sort(key=lambda r: (r["video_idx"], r["crossed_frame"]))
                                changed = True
                            changed |= cat != rec["category"]
                            rec.update(category=cat, raw_class=raw_cls, wheel_status=w_status, commercial_clf_detail=note, doubt=self.decider.doubt(st, cat))
                            st.wheel_status = w_status
                            if cat in axle_cats or cat.startswith(("LCV", "2-", "3-", "4-", "7+")):
                                save_side_views(st, snap_dir)
                            if save_snaps and st.best_view is not None:
                                old = rec["snapshot_path"]
                                rec["snapshot_path"] = self._save_snapshot(*st.best_view, snap_dir, st.track_id, cat, w_status, dt, time_verified, rec["elapsed_sec"], pad_ratio, jpeg_q)
                                if old and old != rec["snapshot_path"]:
                                    Path(old).unlink(missing_ok=True)
                        except Exception as exc:
                            _log(events, "TypeDecision", "WARN", f"Track #{tid}: kept first type ({exc})")
                        st.best_view = None
                        st.side_views.clear()
                    return changed

                last_counts_t = 0.0

                def _send_counts(now_idx: int) -> None:
                    """Live numbers for the screen: totals, types, the chart and the time spent so far."""
                    nonlocal last_counts_t
                    last_counts_t = time.monotonic()
                    fwd = [r for r in all_counted if str(r.get("direction", "forward")).lower() == "forward"]
                    rev = [r for r in all_counted if str(r.get("direction", "forward")).lower() == "reverse"]
                    sm = survey_metadata or {}
                    types = lambda rows: dict(Counter(str(r.get("category", "Others")) for r in rows).most_common())  # noqa: E731
                    counts_cb({
                        "job_id": run_id,
                        "direction_from": str(sm.get("direction_from") or "Origin"),
                        "direction_to": str(sm.get("direction_to") or "Destination"),
                        "total": len(all_counted), "forward_total": len(fwd), "reverse_total": len(rev),
                        "uturns": sum(1 for r in all_counted if r.get("is_uturn")),
                        "by_forward": types(fwd), "by_reverse": types(rev), "by_total": types(all_counted),
                        "current_frame": now_idx,
                        "processing_seconds": round(time.perf_counter() - t0, 1),
                        "timeline": {
                            "start_iso": start_dt.isoformat() if time_verified else None,
                            "done_minutes": round(now_idx / max(fps, 1e-6) / 60.0, 2),
                            "minutes": minute_counts((float(r.get("elapsed_sec", 0.0)), r.get("direction")) for r in all_counted),
                        },
                    })

                if counts_cb is not None:
                    _send_counts(start_f)

                before_stop = [r for r in all_counted if r["video_idx"] == v_idx] if resumed_at else []

                def _record(st: Any) -> bool:
                    """Add one counted vehicle, at the time it passed the line."""
                    cf = int(st.crossed_frame or 0)
                    if cf < resumed_at:  # seen again after a resume
                        same = [r for r in before_stop if r["direction"] == st.crossing_direction and abs(r["crossed_frame"] - cf) < 0.6 * fps]
                        if same:  # each vehicle counted before the stop is met again once; one beside it is a new one
                            old = min(same, key=lambda r: abs(r["crossed_frame"] - cf))
                            before_stop[:] = [r for r in before_stop if r is not old]
                            if old.pop("open", None):  # its type was not final yet: go on with it
                                old["track_id"] = st.track_id
                                pending[st.track_id] = (st, old, time_mgr.frame_datetime(int(old["crossed_frame"]), fps))
                            return False
                        if cf < resumed_at - 25 * fps:
                            return False
                    cross_dt, cross_s = time_mgr.frame_datetime(cf, fps), round(cf / max(fps, 1e-6), 2)
                    cat, raw_cls, w_status, clf_note = self.decider.decide(st)
                    on_foot = cat == REJECTED  # held out of the count; final say comes when the track has ended
                    if on_foot:
                        cat = str(self.decider.mapping.get(raw_cls, "Other"))
                    st.wheel_status = w_status
                    iv_s, _ = time_mgr.interval_bounds(cross_dt)
                    st.crossed_timestamp_iso = cross_dt.isoformat() if time_verified else f"Elapsed +{cross_s:.1f}s"
                    st.interval_key = iv_s.isoformat()
                    snap = ""
                    if save_snaps and st.best_view is not None and not on_foot:
                        try:
                            snap = self._save_snapshot(*st.best_view, snap_dir, st.track_id, cat, w_status, cross_dt, time_verified, cross_s, pad_ratio, jpeg_q)
                        except Exception as exc:
                            _log(events, "Snapshot", "WARN", f"Snapshot error: {exc}")
                    rec_new = {
                        "video_idx": v_idx, "video": vpath_orig.name, "track_id": st.track_id,
                        "category": cat, "raw_class": raw_cls, "direction": st.crossing_direction,
                        "is_uturn": bool(st.is_uturn), "uturn_note": st.uturn_note,
                        "commercial_clf_detail": clf_note, "wheel_status": w_status,
                        "crossed_frame": cf, "elapsed_sec": cross_s, "crossed_timestamp_iso": st.crossed_timestamp_iso,
                        "interval_key": st.interval_key, "snapshot_path": snap, "doubt": self.decider.doubt(st, cat),
                    }
                    if not on_foot:
                        all_counted.append(rec_new)
                        all_counted.sort(key=lambda r: (r["video_idx"], r["crossed_frame"]))
                    pending[st.track_id] = (st, rec_new, cross_dt)
                    if st.is_uturn:
                        _log(events, "UTurn", "INFO", f"Track #{st.track_id} ({cat}) counted via U-turn: {st.uturn_note}")
                    return True

                def _flush() -> None:
                    nonlocal total_processed, writer, last_preview_t
                    if not b_frames or (cancel_event and cancel_event.is_set()):
                        b_frames.clear()
                        b_indices.clear()
                        return
                    for bi, bf, det in zip(b_indices, b_frames, self.detector.detect_batch(b_frames)):
                        if cancel_event and cancel_event.is_set():
                            break
                        total_processed += 1
                        cur_dt = time_mgr.frame_datetime(bi, fps)
                        el_s = round(bi / max(fps, 1e-6), 2)
                        if eff_roi and self.ocr.enabled and bi > 0 and (bi % ocr_every) < frame_skip:
                            try:
                                raw_t, pdt = self.ocr.read_datetime(bf, eff_roi)
                                rd = time_mgr.validate_ocr_reading(bi, fps, raw_t, pdt)
                                all_ocr_log.append({
                                    "video": vpath_orig.name, "frame_idx": rd.frame_idx, "elapsed_sec": round(rd.video_elapsed_sec, 2),
                                    "raw_text": rd.raw_text, "expected_dt": rd.expected_dt.isoformat() if rd.expected_dt else "",
                                    "parsed_dt": rd.parsed_dt.isoformat() if rd.parsed_dt else "", "drift_sec": rd.drift_sec, "flag": rd.flag or "OK",
                                })
                            except Exception as exc:
                                _log(events, "TimestampOCR", "WARN", f"OCR error frame {bi}: {exc}")

                        active, newly = tracker.update(det, bi)
                        for st in active:
                            if cancel_event and cancel_event.is_set():
                                break
                            if st.last_bbox is None or (st.counted and st.track_id not in pending and st not in newly):
                                continue  # type already settled
                            try:
                                if self.decider.observe(bf, st) and save_snaps:
                                    st.best_view = _view(bf, st.last_bbox, pad_ratio)
                                if save_snaps and str(self.decider.mapping.get(st.raw_class_votes[-1], "")) in axle_cats:
                                    keep_side_view(bf, st)
                            except Exception as exc:
                                _log(events, "TypeDecision", "WARN", f"Track #{st.track_id} frame {bi}: {exc}")

                        if save_snaps:  # a vehicle seen only faintly can still be counted, and then needs a picture to check
                            for st in tracker.faint:
                                q = view_quality(st.last_bbox, st.last_score, bf.shape)
                                if q > st.faint_quality:
                                    st.faint_quality, st.best_view = q, _view(bf, st.last_bbox, pad_ratio)

                        newly = [st for st in newly if _record(st)]
                        retyped = _settle(bi)
                        if counts_cb is not None and (newly or retyped or tracker.direction_updates or time.monotonic() - last_counts_t > 1.0):
                            _send_counts(bi)

                        if tracker.direction_updates:
                            for tid, new_d, note in tracker.direction_updates:
                                for rec in all_counted:
                                    if rec.get("video_idx") == v_idx and rec.get("track_id") == tid:
                                        rec["direction"], rec["is_uturn"], rec["uturn_note"] = new_d, True, note
                                        break
                            tracker.direction_updates.clear()

                        if writer is not None or preview_cb is not None:
                            try:
                                now_t = time.perf_counter()
                                need_live = preview_cb is not None and (now_t - last_preview_t) >= 0.16
                                if writer is not None or need_live:
                                    ann = self._draw_overlay(bf, active, eff_s, eff_e, eff_roi, eff_zone, cur_dt, time_verified, el_s, len(all_counted), lorry_cats, unverified, tracker.lines)
                                    if writer is not None:
                                        writer.write(ann)
                                    if need_live:
                                        ok_j, jbuf = cv2.imencode(".jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                                        if ok_j:
                                            preview_cb(jbuf.tobytes())
                                            last_preview_t = now_t
                            except Exception as exc:
                                if writer is not None:
                                    _log(events, "AnnotatedVideo", "WARN", f"Disabled video write: {exc}")
                                    writer.release()
                                    writer = None
                    b_frames.clear()
                    b_indices.clear()

                try:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            run_status = "Partial / Interrupted"
                            _log(events, "Pipeline", "WARN", f"Cancelled at frame {f_idx}.")
                            break
                        ok, frame = False, None
                        for _ in range(max_retries):
                            if cancel_event and cancel_event.is_set():
                                break
                            ok, frame = cap.read()
                            if ok and is_frame_valid(frame):
                                break
                            if total_frames > 0 and f_idx >= total_frames:
                                break
                        if not ok or not is_frame_valid(frame):
                            if total_frames > 0 and f_idx < total_frames - 2:
                                bad_start = f_idx if bad_start is None else bad_start
                                bad_cnt += 1
                                # Dahua .dav H.264 GOP glitches (e.g. frame 38624) make OpenCV cap.read()
                                # stick forever returning False. Seek past the bad GOP so ALL 60 min are read!
                                if bad_cnt >= 5 and bad_jumps < max_bad_jumps and f_idx < total_frames - max(25, int(fps)):
                                    step_jump = max(25, int(fps * (1.0 + bad_jumps * 0.5)))
                                    jump_to = min(total_frames - 2, f_idx + step_jump)
                                    _log(events, "VideoDecode", "WARN", f"Bad GOP at frame {f_idx}; seeking forward to {jump_to} (jump {bad_jumps + 1}/{max_bad_jumps}).")
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, jump_to)
                                    ok_j, fr_j = cap.read()
                                    if not ok_j or not is_frame_valid(fr_j):
                                        # Hard reopen decoder if internal H.264 context stayed stuck
                                        cap.release()
                                        cap = PrefetchCapture(str(vpath))
                                        cap.set(cv2.CAP_PROP_POS_FRAMES, jump_to)
                                        ok_j, fr_j = cap.read()
                                    bad_jumps += 1
                                    if ok_j and is_frame_valid(fr_j):
                                        skipped_ranges.append({
                                            "video": vpath_orig.name, "frame_start": bad_start, "frame_end": jump_to - 1,
                                            "elapsed_start_s": round(bad_start / max(fps, 1e-6), 2),
                                            "elapsed_end_s": round((jump_to - 1) / max(fps, 1e-6), 2),
                                            "reason": "Corrupted H.264 GOP skipped via seek recovery",
                                        })
                                        bad_start, bad_cnt, f_idx, frame, ok = None, 0, jump_to, fr_j, True
                                    else:
                                        f_idx = jump_to
                                        continue
                                else:
                                    f_idx += 1
                                    if bad_cnt < max_bad:
                                        continue
                            if not ok or not is_frame_valid(frame):
                                if bad_cnt >= max_bad:
                                    run_status = "Partial / Corrupted Stream"
                                    _log(events, "VideoDecode", "ERROR", f"Stopped after {bad_cnt} bad frames from {bad_start}.")
                                break
                        if bad_start is not None:
                            skipped_ranges.append({"video": vpath_orig.name, "frame_start": bad_start, "frame_end": f_idx - 1, "elapsed_start_s": round(bad_start / max(fps, 1e-6), 2), "elapsed_end_s": round((f_idx - 1) / max(fps, 1e-6), 2), "reason": "Corrupted frames skipped"})
                            bad_start = None
                        bad_cnt, bad_jumps, last_good = 0, 0, f_idx

                        if f_idx % frame_skip == 0:
                            proc_frame = enhance_frame_for_fog_or_night(frame) if is_foggy else frame
                            b_frames.append(proc_frame)
                            b_indices.append(f_idx)
                            if len(b_frames) >= b_target:
                                _flush()
                                b_target = max(1, self.detector.batch_size)

                        if f_idx > start_f and f_idx % (ckpt_every * frame_skip) == 0:
                            _flush()
                            for r in all_counted:
                                r.pop("open", None)
                            for _st, r, _dt in pending.values():
                                r["open"] = True
                            _save_json(ckpt_path, {
                                "run_id": run_id, "video_paths": [str(p) for p in video_paths], "video_idx": v_idx,
                                "last_frame_idx": last_good, "total_processed_frames": total_processed,
                                "all_counted": all_counted, "all_ocr_log": all_ocr_log, "skipped_ranges": skipped_ranges,
                                "processing_events": events, "video_spans": video_spans, "annotated_videos": annotated_outputs,
                                "line_start": list(eff_s), "line_end": list(eff_e), "direction": eff_dir, "layout": layout,
                                "counting_lines": [[list(a), list(b)] for a, b in counting_lines] if counting_lines else None,
                                "ocr_roi": list(eff_roi) if eff_roi else None, "road_zone": [list(p) for p in eff_zone] if eff_zone else None,
                                "prev_video_end_dt": prev_end_dt.isoformat() if prev_end_dt else None,
                            })
                            if progress_cb:
                                pct = min(98.0, 100.0 * ((v_idx + (f_idx / max(total_frames, f_idx + 1))) / max(len(video_paths), 1)))
                                progress_cb(round(pct, 1), f"Streaming {vpath_orig.name}: frame {f_idx} ({len(all_counted)} counted)")
                        f_idx += 1
                    _flush()
                finally:
                    for st in tracker.finish():
                        _record(st)
                    _settle(None)
                    if counts_cb is not None:
                        _send_counts(f_idx)
                    if bad_start is not None:
                        skipped_ranges.append({"video": vpath_orig.name, "frame_start": bad_start, "frame_end": f_idx - 1, "elapsed_start_s": round(bad_start / max(fps, 1e-6), 2), "elapsed_end_s": round((f_idx - 1) / max(fps, 1e-6), 2), "reason": "Corrupted tail frames"})
                    cap.release()
                    if writer is not None:
                        writer.release()
                    dur_s = max(0.0, (last_good + 1) / max(fps, 1e-6))
                    if total_frames > 0 and last_good + 1 < int(total_frames * 0.90) and run_status == "Complete":
                        run_status = "Partial / Stream Ended Early"
                        _log(events, "VideoDecode", "WARN", f"Read {last_good + 1} of {total_frames} expected frames ({dur_s/60:.1f} min) in '{vpath_orig.name}'.")
                    prev_end_dt = start_dt + timedelta(seconds=dur_s)
                    video_spans.append({
                        "video_idx": v_idx, "video": vpath_orig.name, "fps": fps, "duration_sec": round(dur_s, 2),
                        "start_dt_iso": start_dt.isoformat(), "end_dt_iso": prev_end_dt.isoformat(), "time_verified": time_verified,
                    })

            for fb in self.detector.fallback_events:
                _log(events, "ComputeFallback", "WARN", fb)

        except Exception as exc:
            run_status = "Failed (Partial Results Saved)"
            logger.exception("Pipeline error during run %s: %s", run_id, exc)
            _log(events, "Pipeline", "ERROR", str(exc))
            raise
        finally:
            self.detector.conf_thresh = orig_conf_thresh
            elapsed = max(time.perf_counter() - t0, 1e-6)
            intervals = _build_intervals(self.cfg, video_spans, all_ocr_log)
            run_meta = {
                "run_id": run_id, "run_status": run_status, "time_verified": time_ok_all, "time_source": time_source,
                "visibility_mode": vis_mode, "direction": direction or "both", "survey_metadata": survey_metadata or {},
                "device": self.detector.device_str, "processed_frames": total_processed,
                "processing_seconds": round(elapsed, 2), "processing_fps": round(total_processed / elapsed, 2),
            }
            try:
                export_excel_report(self.cfg, excel_path, intervals, all_counted, all_ocr_log, run_meta, skipped_ranges, events)
            except Exception as exc:
                logger.error("Excel export failed: %s", exc)
            _save_json(state_path, {
                "run_meta": run_meta, "video_spans": video_spans, "all_counted": all_counted, "all_ocr_log": all_ocr_log,
                "skipped_ranges": skipped_ranges, "processing_events": events, "annotated_videos": annotated_outputs,
                "snapshots_dir": str(snap_dir), "excel_report": str(excel_path), "layout": layout,
            })
            if run_status == "Complete" and ckpt_path.exists():
                ckpt_path.unlink(missing_ok=True)

        summary = {
            **run_meta,
            "total_vehicles": len(all_counted),
            "forward_count": sum(1 for r in all_counted if r.get("direction", "forward") == "forward"),
            "reverse_count": sum(1 for r in all_counted if r.get("direction") == "reverse"),
            "uturn_count": sum(1 for r in all_counted if r.get("is_uturn")),
            "excel_report": str(excel_path), "state_file": str(state_path), "snapshots_dir": str(snap_dir),
            "annotated_videos": annotated_outputs,
            "ocr_flags_count": sum(1 for e in all_ocr_log if e.get("flag") and e["flag"] != "OK"),
            "skipped_ranges_count": len(skipped_ranges),
            "visibility_mode": vis_mode,
            "wheel_detector_ready": self.wheel_detector.is_ready,
            "wheel_backend": self.wheel_detector.active_backend,
            "intervals_count": len(intervals), "layout": layout,
            "video_start_iso": video_spans[0]["start_dt_iso"] if video_spans and video_spans[0].get("time_verified") else None,
            "video_seconds": round(sum(float(s["duration_sec"]) for s in video_spans), 1),
        }
        _save_json(rep_dir / f"{run_id}_summary.json", summary)
        if progress_cb:
            progress_cb(100.0 if run_status == "Complete" else 0.0, f"{run_status} ({len(all_counted)} vehicles)")
        return summary

    @staticmethod
    def _save_snapshot(frame: np.ndarray, bbox: np.ndarray, out_dir: Path, tid: int, cat: str, w_status: str, ts: datetime, time_ok: bool, el_s: float, pad: float, q: int) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        crop = frame[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))].copy()
        if crop.size == 0:
            return ""
        # Corner marks around the vehicle that was counted: the road around it stays visible, so a blurry one can still be judged
        ox, oy = max(0, int(x1 - px)), max(0, int(y1 - py))
        bx1, by1, bx2, by2 = int(x1) - ox - 3, int(y1) - oy - 3, int(x2) - ox + 3, int(y2) - oy + 3
        arm = max(5, min(bx2 - bx1, by2 - by1) // 6)
        for cx, cy, sx, sy in ((bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)):
            cv2.line(crop, (cx, cy), (cx + sx * arm, cy), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.line(crop, (cx, cy), (cx, cy + sy * arm), (0, 255, 255), 1, cv2.LINE_AA)
        fname = f"{ts.strftime('%Y%m%d_%H%M%S') if time_ok else f'elapsed_{int(el_s):06d}s'}_id{tid}_{cat.replace('/', '-').replace(' ', '_')}.jpg"
        out = out_dir / fname
        cv2.imwrite(str(out), crop, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return str(out)

    @staticmethod
    def _draw_overlay(frame: np.ndarray, active: list, ls: Point, le: Point, roi, zone, ts: datetime, time_ok: bool, el_s: float, total: int, lorry_cats: set, unverified: str, extra_lines=None) -> np.ndarray:
        out = frame.copy()
        if zone and len(zone) >= 3:
            cv2.polylines(out, [np.array([[int(x), int(y)] for x, y in zone], dtype=np.int32)], True, (255, 255, 0), 2)
        lines = extra_lines or [(ls, le)]
        for i, (a, b) in enumerate(lines):
            cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 0, 255) if i in (0, 1) and len(lines) == 1 or i == 1 else (0, 180, 255), 3 if len(lines) == 1 or i == 1 else 2)
        if roi:
            cv2.rectangle(out, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (255, 200, 0), 2)
        for st in active:
            if st.last_bbox is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in st.last_bbox]
            cat = st.majority_category()
            col = (0, 255, 0) if st.counted else (255, 165, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            lbl = f"#{st.track_id} {cat}" + (f" W:{st.wheel_status if st.counted else unverified}" if cat in lorry_cats else "") + (" [U]" if st.is_uturn else "")
            cv2.putText(out, lbl, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        banner = f"{ts.strftime('%Y-%m-%d %H:%M:%S') if time_ok else f'Elapsed +{el_s:.1f}s (Unverified)'} | Counted: {total}"
        cv2.rectangle(out, (8, 8), (620, 40), (20, 20, 20), -1)
        cv2.putText(out, banner, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        return out


def regenerate_report_with_start_time(cfg: Dict[str, Any], run_id: str, new_start_dt: datetime) -> Dict[str, Any]:
    state_path, state = _load_state(cfg, run_id)
    cur = new_start_dt
    span_starts: Dict[int, datetime] = {}
    for sp in state.get("video_spans", []):
        dur = float(sp.get("duration_sec", 0.0))
        sp["start_dt_iso"], sp["end_dt_iso"], sp["time_verified"] = cur.isoformat(), (cur + timedelta(seconds=dur)).isoformat(), True
        span_starts[int(sp["video_idx"])] = cur
        cur += timedelta(seconds=dur)

    iv_min = int(cfg.get("intervals", {}).get("minutes", 15))
    for rec in state.get("all_counted", []):
        dt = span_starts.get(int(rec.get("video_idx", 0)), new_start_dt) + timedelta(seconds=float(rec.get("elapsed_sec", 0.0)))
        rec["crossed_timestamp_iso"] = dt.isoformat()
        bucket = ((dt.hour * 60 + dt.minute) // iv_min) * iv_min
        rec["interval_key"] = dt.replace(hour=bucket // 60, minute=bucket % 60, second=0, microsecond=0).isoformat()

    intervals = _build_intervals(cfg, state.get("video_spans", []), state.get("all_ocr_log", []))
    meta = state.get("run_meta", {})
    meta["time_verified"] = True
    meta["time_source"] = f"Manual Start Time ({new_start_dt.strftime('%Y-%m-%d %H:%M:%S')})"
    _log(state.setdefault("processing_events", []), "RegenerateReport", "INFO", f"Regenerated Excel using {new_start_dt.isoformat()}")

    excel_path = Path(state.get("excel_report") or (state_path.parent / f"{run_id}_vehicle_counts.xlsx"))
    export_excel_report(cfg, excel_path, intervals, _kept(state), state.get("all_ocr_log", []), meta, state.get("skipped_ranges", []), state["processing_events"])
    _save_json(state_path, state)
    return {"run_id": run_id, "excel_report": str(excel_path), "intervals_count": len(intervals), "time_source": meta["time_source"]}


def _kept(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Counted vehicles without the ones a reviewer rejected."""
    return [r for r in state.get("all_counted", []) if not r.get("rejected")]


def apply_reviews_to_report(cfg: Dict[str, Any], run_id: str, reviewed: List[Dict[str, Any]]) -> str:
    """Write reviewed type, direction and rejection into the saved run and rebuild its Excel file."""
    state_path, state = _load_state(cfg, run_id)
    recs = {(int(r.get("video_idx", 0)), int(r.get("track_id", 0)), int(r.get("crossed_frame", 0))): r for r in state.get("all_counted", [])}
    for v in reviewed:
        rec = recs.get((v["video_idx"], v["track_id"], v["crossed_frame"]))
        if rec is not None:
            rec.update(category=v["category"], direction=v["direction"], wheel_status=v["wheel_status"], rejected=v["rejected"])
    _log(state.setdefault("processing_events", []), "ManualReview", "INFO", f"Excel updated with {len(reviewed)} reviewed vehicle(s).")
    excel_path = Path(state.get("excel_report") or (state_path.parent / f"{run_id}_vehicle_counts.xlsx"))
    export_excel_report(cfg, excel_path, _build_intervals(cfg, state.get("video_spans", []), state.get("all_ocr_log", [])), _kept(state),
                        state.get("all_ocr_log", []), state.get("run_meta", {}), state.get("skipped_ranges", []), state["processing_events"])
    _save_json(state_path, state)
    return str(excel_path)


def swap_run_directions(cfg: Dict[str, Any], run_id: str) -> Dict[str, Any]:
    state_path, state = _load_state(cfg, run_id)
    for rec in state.get("all_counted", []):
        rec["direction"] = "reverse" if str(rec.get("direction", "forward")).lower() == "forward" else "forward"
    meta = state.get("run_meta", {})
    smeta = dict(meta.get("survey_metadata", {}))
    old_f = smeta.get("direction_from") or cfg.get("survey_metadata", {}).get("direction_from", "Origin")
    old_t = smeta.get("direction_to") or cfg.get("survey_metadata", {}).get("direction_to", "Destination")
    smeta["direction_from"], smeta["direction_to"], smeta["direction_label"] = old_t, old_f, f"{old_t} to {old_f}"
    meta["survey_metadata"] = smeta
    _log(state.setdefault("processing_events", []), "SwapDirections", "INFO", f"Swapped directions. New forward: {smeta['direction_label']}")

    intervals = _build_intervals(cfg, state.get("video_spans", []), state.get("all_ocr_log", []))
    excel_path = Path(state.get("excel_report") or (state_path.parent / f"{run_id}_vehicle_counts.xlsx"))
    export_excel_report(cfg, excel_path, intervals, _kept(state), state.get("all_ocr_log", []), meta, state.get("skipped_ranges", []), state["processing_events"])
    _save_json(state_path, state)
    counted = state.get("all_counted", [])
    return {
        "run_id": run_id, "excel_report": str(excel_path),
        "forward_label": f"{old_t} to {old_f}", "reverse_label": f"{old_f} to {old_t}",
        "forward_count": sum(1 for r in counted if r.get("direction", "forward") == "forward"),
        "reverse_count": sum(1 for r in counted if r.get("direction") == "reverse"),
    }


def append_run_to_daily_sheet(cfg: Dict[str, Any], run_id: str, target_path: str | Path | None = None) -> Dict[str, Any]:
    _, state = _load_state(cfg, run_id)
    daily_path = Path(target_path) if target_path else resolve_path(cfg, "daily_template")
    return {"run_id": run_id, **update_daily_data_workbook(cfg, daily_path, _kept(state), state.get("video_spans", []), state.get("run_meta", {}))}
