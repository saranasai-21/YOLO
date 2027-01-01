"""Clean Excel exporter matching Hourly Data.xlsx (2-way sheets) & Daily Data.xlsx."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from datetime import datetime, timedelta
from pathlib import Path
import re
from typing import Any, Dict, List, Set, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from backend.config_loader import resolve_path

SURVEY_COL_ORDER: List[str] = [
    "Car, Jeep & Van", "2 Wheelers", "3 Wheelers", "Minibus", "Bus",
    "Cycle", "Cycle Rickshaw", "Toll Exempted Car/Jeep", "Toll Exempted Bus",
    "Tata Ace / Pickup", "LCV*", "2-Axle Truck", "3-Axle Truck",
    "4-6 Axle Truck", "7+ Axle Truck", "Tractor", "Tractor Trailer",
    "Animal / Hand Cart", "Others (Pl. Specify)", "Toll Exempted LCV", "Toll Exempted TRUCK",
]
TOLL_EXEMPT_COLS: Set[str] = {"Toll Exempted Car/Jeep", "Toll Exempted Bus", "Toll Exempted LCV", "Toll Exempted TRUCK"}
DAILY_HOUR_ORDER: List[int] = list(range(8, 24)) + list(range(0, 8))

HDR_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
HDR_FONT = Font(color="FFFFFF", bold=True)
PARTIAL_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
EMPTY_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
FLAG_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")


def _bucket_lorry(wheel_status: str, unverified: str) -> str:
    if wheel_status == "2":
        return "2-Axle Truck"
    if wheel_status == "3":
        return "3-Axle Truck"
    try:
        w = int(wheel_status)
        if 4 <= w <= 6:
            return "4-6 Axle Truck"
        if w >= 7:
            return "7+ Axle Truck"
    except (ValueError, TypeError):
        pass
    return f"Lorry ({unverified})"


def _tally(records: List[Dict[str, Any]], lorry_cats: set[str], unverified: str, to_survey: bool = False) -> Tuple[Dict[str, int], int]:
    counts: Dict[str, int] = defaultdict(int)
    unv_in_others = 0
    for r in records:
        cat = str(r["category"])
        if cat in lorry_cats:
            bkt = _bucket_lorry(str(r.get("wheel_status", unverified)), unverified)
            if to_survey and bkt not in SURVEY_COL_ORDER:
                counts["Others (Pl. Specify)"] += 1
                unv_in_others += 1
            else:
                counts[bkt] += 1
        else:
            counts[cat] += 1
        counts["Total Vehicles"] += 1
    return counts, unv_in_others


def _safe_sheet(name: str, fallback: str) -> str:
    s = re.sub(r"\s+", " ", re.sub(r"[:\\/?*\[\]]", " ", name)).strip()
    return (s or fallback)[:31]


def _copy_style(src, dst) -> None:
    if src.has_style:
        dst.font, dst.fill, dst.border = copy(src.font), copy(src.fill), copy(src.border)
        dst.alignment, dst.number_format = copy(src.alignment), src.number_format


def _style_header(ws, headers: List[str]) -> None:
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill, cell.font = HDR_FILL, HDR_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _autofit(ws) -> None:
    for col in ws.columns:
        max_len = max((len(str(c.value)) for c in col if c.value is not None), default=10)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(12, max_len + 3), 48)


def _dir_labels(cfg: Dict[str, Any], meta: Dict[str, Any]) -> Tuple[str, str]:
    sm = {**cfg.get("survey_metadata", {}), **meta.get("survey_metadata", {})}
    df, dt = str(sm.get("direction_from") or "").strip(), str(sm.get("direction_to") or "").strip()
    if df and dt:
        return f"{df} to {dt}", f"{dt} to {df}"
    raw = str(sm.get("direction_label") or "").strip()
    if " to " in raw:
        a, b = raw.split(" to ", 1)
        return raw, f"{b.strip()} to {a.strip()}"
    return (raw, f"Reverse ({raw})") if raw and raw.lower() != "both directions" else ("Origin to Destination", "Destination to Origin")


def _fill_hourly_sheet(ws, cfg: Dict[str, Any], intervals: list, by_iv: dict, meta: dict, lorry_cats: set, unv: str, dkey: str, dlabel: str) -> None:
    sm = {**cfg.get("survey_metadata", {}), **meta.get("survey_metadata", {})}
    ws["C2"], ws["C3"] = sm.get("project_name", ""), sm.get("location", "")
    ws["T3"] = ", ".join(sorted({iv["date"] for iv in intervals if iv.get("date")}))
    tag = "Total - Both Directions" if dkey == "total" else ("Forward" if dkey == "forward" else "Reverse")
    ws["C4"] = f"{dlabel} ({tag})"
    ws["C5"] = sm.get("weather", "Fine / Cloudy / Rainy / Foggy")

    n_slots = max(4, len(intervals))
    total_row = 22
    if n_slots > 4:
        footer = {r: [(ws.cell(r, c).value, copy(ws.cell(r, c))) for c in range(1, 24)] for r in (22, 23, 24)}
        for rng in list(ws.merged_cells.ranges):
            if rng.min_row >= 22:
                ws.unmerge_cells(str(rng))
        for s_idx in range(4, n_slots):
            r0 = 10 + s_idx * 3
            for dr in range(3):
                ws.row_dimensions[r0 + dr].height = ws.row_dimensions[10 + dr].height
                for c in range(1, 24):
                    _copy_style(ws.cell(10 + dr, c), ws.cell(r0 + dr, c))
            for c in range(2, 24):
                ws.merge_cells(start_row=r0, start_column=c, end_row=r0 + 2, end_column=c)
        total_row = 22 + (n_slots - 4) * 3
        for off, orig_r in enumerate((22, 23, 24)):
            for c, (val, sc) in enumerate(footer[orig_r], start=1):
                dst = ws.cell(total_row + off, c)
                dst.value = val
                _copy_style(sc, dst)
        ws.merge_cells(start_row=total_row + 1, start_column=1, end_row=total_row + 1, end_column=23)
        ws.merge_cells(start_row=total_row + 2, start_column=1, end_row=total_row + 2, end_column=23)

    unv_total = 0
    for s_idx, iv in enumerate(intervals):
        r0 = 10 + s_idx * 3
        ws.cell(r0, 1).value, ws.cell(r0 + 1, 1).value, ws.cell(r0 + 2, 1).value = iv["start_str"], "to", iv["end_str"]
        recs = by_iv.get(iv["key"], []) if dkey == "total" else [r for r in by_iv.get(iv["key"], []) if str(r.get("direction", "forward")).lower() == dkey]
        counts, unv_cnt = _tally(recs, lorry_cats, unv, to_survey=True)
        unv_total += unv_cnt
        for col, cname in enumerate(SURVEY_COL_ORDER, start=2):
            ws.cell(r0, col).value = None if cname in TOLL_EXEMPT_COLS else int(counts.get(cname, 0))
        ws.cell(r0, 23).value = f"=SUM(B{r0}:V{r0})"

    for s_idx in range(len(intervals), 4):
        r0 = 10 + s_idx * 3
        for col in range(2, 23):
            ws.cell(r0, col).value = None
        ws.cell(r0, 23).value = f"=SUM(B{r0}:V{r0})"

    last_data = 10 + n_slots * 3 - 1
    for col in range(2, 24):
        let = get_column_letter(col)
        ws.cell(total_row, col).value = f"=SUM({let}10:{let}{last_data})"

    notes = ["Toll-exempt columns (8,9,20,21) left blank (no confirmed rule/class)."]
    if unv_total:
        notes.append(f"'Others' includes {unv_total} Unverified lorry count(s).")
    if meta.get("run_status", "Complete") != "Complete":
        notes.append(f"RUN STATUS: {meta.get('run_status')} (partial).")
    if not meta.get("time_verified", True):
        notes.append("TIME UNVERIFIED: elapsed video time.")
    ws.cell(total_row + 1, 1).value = "NOTE: " + " | ".join(notes)


def export_excel_report(
    cfg: Dict[str, Any],
    output_path: str | Path,
    intervals: List[Dict[str, Any]],
    counted_records: List[Dict[str, Any]],
    ocr_log: List[Dict[str, Any]],
    run_meta: Dict[str, Any] | None = None,
    skipped_ranges: List[Dict[str, Any]] | None = None,
    processing_events: List[Dict[str, Any]] | None = None,
) -> Path:
    ec = cfg["excel"]
    cols = list(ec["columns"])
    unv = str(cfg.get("wheel_detection", {}).get("unverified_label", "Unverified"))
    unv_time = str(cfg.get("ocr", {}).get("unverified_time_label", "Time unverified"))
    lorry_cats = set(cfg.get("lorry_categories", ["Lorry"]))
    meta, skipped, events = run_meta or {}, skipped_ranges or [], processing_events or []
    run_status = str(meta.get("run_status", "Complete"))
    is_partial = run_status != "Complete"
    fwd_lbl, rev_lbl = _dir_labels(cfg, meta)

    by_iv: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in counted_records:
        by_iv[str(rec["interval_key"])].append(rec)

    tpl = resolve_path(cfg, "survey_template")
    if tpl.exists():
        wb = load_workbook(str(tpl))
        base_ws = wb[ec.get("survey_sheet_name", "Traffic Volume Count")] if ec.get("survey_sheet_name", "Traffic Volume Count") in wb.sheetnames else wb.active
        rev_ws = wb.copy_worksheet(base_ws)
        tot_ws = wb.copy_worksheet(base_ws)
        base_ws.title = _safe_sheet(f"Fwd - {fwd_lbl}", "Hourly Forward")
        rev_ws.title = _safe_sheet(f"Rev - {rev_lbl}", "Hourly Reverse")
        if rev_ws.title == base_ws.title:
            rev_ws.title = _safe_sheet(f"Rev - {rev_lbl[:24]}", "Hourly Reverse")
        tot_ws.title = _safe_sheet("Total - Combined", "Hourly Total")
        _fill_hourly_sheet(base_ws, cfg, intervals, by_iv, meta, lorry_cats, unv, "forward", fwd_lbl)
        _fill_hourly_sheet(rev_ws, cfg, intervals, by_iv, meta, lorry_cats, unv, "reverse", rev_lbl)
        _fill_hourly_sheet(tot_ws, cfg, intervals, by_iv, meta, lorry_cats, unv, "total", f"{fwd_lbl} + {rev_lbl}")
        ws_main = wb.create_sheet(ec.get("main_sheet_name", "Interval Counts"))
    else:
        wb = Workbook()
        ws_main = wb.active
        ws_main.title = ec.get("main_sheet_name", "Interval Counts")

    # Interval Counts sheet
    _style_header(ws_main, cols)
    num_cols = [c for c in cols if c not in {"Date", "Interval Start", "Interval End", "Direction", "Interval Status", "OCR Flag"}]
    daily_dir: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    r_idx = 2
    for iv in intervals:
        for dkey, dlabel in (("forward", fwd_lbl), ("reverse", rev_lbl)):
            recs = [r for r in by_iv.get(iv["key"], []) if str(r.get("direction", "forward")).lower() == dkey]
            counts, _ = _tally(recs, lorry_cats, unv, to_survey=False)
            status = "Partial (Interrupted)" if is_partial and (iv.get("is_partial") or len(intervals) == 1) else ("Partial (Empty)" if not recs and iv.get("is_partial") else ("Empty" if not recs else ("Partial" if iv.get("is_partial") else "Complete")))
            flags = list(iv.get("ocr_flags", []))
            if not iv.get("time_verified", True) and unv_time not in flags:
                flags.append(unv_time)
            flag_s = "; ".join(flags) if flags else "OK"
            row_map = {"Date": iv["date"], "Interval Start": iv["start_str"], "Interval End": iv["end_str"], "Direction": dlabel, "Interval Status": status, "OCR Flag": flag_s}
            for c in num_cols:
                if c in TOLL_EXEMPT_COLS:
                    row_map[c] = ""
                else:
                    row_map[c] = int(counts.get(c, 0))
                    daily_dir[(iv["date"], dlabel)][c] += row_map[c]
            ws_main.append([row_map.get(c, "") for c in cols])
            fill = FLAG_FILL if flag_s != "OK" else (PARTIAL_FILL if "Partial" in status else (EMPTY_FILL if status == "Empty" else None))
            if fill:
                for ci in range(1, len(cols) + 1):
                    ws_main.cell(r_idx, ci).fill = fill
            r_idx += 1
    ws_main.freeze_panes = "A2"
    _autofit(ws_main)

    # Daily Summary sheet — ALWAYS show all 3 blocks per date: Forward, Reverse, and Total below
    ws_sum = wb.create_sheet(ec.get("summary_sheet_name", "Daily Summary"))
    _style_header(ws_sum, ["Date", "Direction", "Run Status"] + num_cols)
    grand: Dict[str, int] = defaultdict(int)
    dates_seen = sorted({dk for dk, _ in daily_dir.keys()}) or [datetime.now().strftime("%Y-%m-%d")]
    for dk in dates_seen:
        for dlabel in (fwd_lbl, rev_lbl):
            vals = ["" if c in TOLL_EXEMPT_COLS else int(daily_dir[(dk, dlabel)][c]) for c in num_cols]
            for c, v in zip(num_cols, vals):
                if v != "":
                    grand[c] += v
            ws_sum.append([dk, dlabel, run_status] + vals)
    ws_sum.append(["COMBINED TOTAL" if not is_partial else f"PARTIAL TOTAL ({run_status})", "Both Directions", run_status] + ["" if c in TOLL_EXEMPT_COLS else int(grand[c]) for c in num_cols])
    gt_fill = PatternFill(start_color="FCE4D6" if is_partial else "D9E1F2", end_color="FCE4D6" if is_partial else "D9E1F2", fill_type="solid")
    for ci in range(1, len(num_cols) + 4):
        cell = ws_sum.cell(ws_sum.max_row, ci)
        cell.font, cell.fill = Font(bold=True), gt_fill
    ws_sum.freeze_panes = "A2"
    _autofit(ws_sum)

    # OCR & Track Audit sheet
    ws_aud = wb.create_sheet(ec.get("audit_sheet_name", "OCR & Track Audit"))
    _style_header(ws_aud, ["Record Type", "Video", "Frame", "Timestamp", "Elapsed (s)", "Track ID", "Direction", "U-Turn", "Category", "Raw Class", "Commercial Clf Detail", "Wheel Position (1-side)", "OCR Raw / Flag", "Drift (s)", "Snapshot"])
    for e in ocr_log:
        ws_aud.append(["OCR", e.get("video", ""), e.get("frame_idx", ""), e.get("expected_dt", ""), e.get("elapsed_sec", ""), "", "", "", "", "", "", "", f"{e.get('flag', 'OK')} | {e.get('raw_text', '')}", e.get("drift_sec", ""), ""])
    for r in counted_records:
        d_txt = fwd_lbl if str(r.get("direction", "forward")).lower() == "forward" else rev_lbl
        ut = f"YES ({r.get('uturn_note', '')})" if r.get("is_uturn") else "NO"
        ws_aud.append(["VEHICLE", r.get("video", ""), r.get("crossed_frame", ""), r.get("crossed_timestamp_iso", ""), r.get("elapsed_sec", ""), r.get("track_id", ""), d_txt, ut, r.get("category", ""), r.get("raw_class", ""), r.get("commercial_clf_detail", ""), r.get("wheel_status", ""), "", "", r.get("snapshot_path", "")])
    ws_aud.freeze_panes = "A2"
    _autofit(ws_aud)

    # Processing Log sheet
    ws_log = wb.create_sheet(ec.get("processing_log_sheet_name", "Processing Log"))
    _style_header(ws_log, ["Section", "Item / Timestamp", "Status / Severity", "Details"])
    fwd_n = sum(1 for r in counted_records if str(r.get("direction", "forward")).lower() == "forward")
    rev_n = sum(1 for r in counted_records if str(r.get("direction", "forward")).lower() == "reverse")
    ut_n = sum(1 for r in counted_records if r.get("is_uturn"))
    for row in [
        ("Run Summary", "Run ID", "INFO", str(meta.get("run_id", ""))),
        ("Run Summary", "Completeness", "WARN" if is_partial else "OK", run_status),
        ("Run Summary", "Time Verification", "WARN" if not meta.get("time_verified", True) else "OK", str(meta.get("time_source", ""))),
        ("Run Summary", "Forward Direction", "PROVISIONAL", f"{fwd_lbl}: {fwd_n} vehicles"),
        ("Run Summary", "Reverse Direction", "PROVISIONAL", f"{rev_lbl}: {rev_n} vehicles"),
        ("Run Summary", "U-Turns Counted (Once)", "INFO", f"{ut_n} vehicle(s)"),
        ("Run Summary", "Toll Exemption", "INFO", "Left blank (no confirmed rule)"),
        ("Run Summary", "Device / Frames", "INFO", f"{meta.get('device', '')} / {meta.get('processed_frames', 0)}"),
        ("Run Summary", "Skipped / Warnings", "WARN" if (skipped or events) else "OK", f"{len(skipped)} skipped / {len(events)} log entries"),
    ]:
        ws_log.append(list(row))
    for sr in skipped:
        ws_log.append(["Skipped Range", sr.get("video", ""), "SKIPPED", f"Frames {sr.get('frame_start')}..{sr.get('frame_end')}: {sr.get('reason', '')}"])
    for ev in events:
        ws_log.append([ev.get("stage", "Pipeline"), ev.get("timestamp", ""), ev.get("severity", "WARN"), ev.get("message", "")])
    ws_log.freeze_panes = "A2"
    _autofit(ws_log)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out))
    return out


def update_daily_data_workbook(
    cfg: Dict[str, Any],
    daily_path: str | Path,
    counted_records: List[Dict[str, Any]],
    video_spans: List[Dict[str, Any]],
    run_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Update Daily Data.xlsx Block 1 (Forward: 9..32) & Block 2 (Reverse: 39..62)."""
    meta = run_meta or {}
    unv = str(cfg.get("wheel_detection", {}).get("unverified_label", "Unverified"))
    lorry_cats = set(cfg.get("lorry_categories", ["Lorry"]))
    sm = {**cfg.get("survey_metadata", {}), **meta.get("survey_metadata", {})}
    fwd_lbl, rev_lbl = _dir_labels(cfg, meta)
    p = Path(daily_path)
    if not p.exists():
        raise FileNotFoundError(f"Daily Data template not found: {p}")

    covered: Dict[str, Set[int]] = defaultdict(set)
    for sp in video_spans:
        if not sp.get("time_verified") and not meta.get("time_verified"):
            continue
        s_dt, e_dt = datetime.fromisoformat(sp["start_dt_iso"]), datetime.fromisoformat(sp["end_dt_iso"])
        cur = s_dt.replace(minute=0, second=0, microsecond=0)
        while cur <= e_dt and (cur - s_dt).total_seconds() <= 3600 * 240:
            covered[cur.strftime("%Y-%m-%d")].add(cur.hour)
            cur += timedelta(hours=1)
    if not covered:
        raise ValueError("Cannot update Daily Data.xlsx with unverified timestamps. Set a start time and regenerate first.")

    agg: Dict[Tuple[str, int, str], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unv_added = 0
    for rec in counted_records:
        try:
            dt = datetime.fromisoformat(str(rec.get("crossed_timestamp_iso", "")))
        except ValueError:
            continue
        dkey = str(rec.get("direction", "forward")).lower()
        covered[dt.strftime("%Y-%m-%d")].add(dt.hour)
        c_map, u = _tally([rec], lorry_cats, unv, to_survey=True)
        unv_added += u
        for k, v in c_map.items():
            agg[(dt.strftime("%Y-%m-%d"), dt.hour, dkey)][k] += v

    wb = load_workbook(str(p))
    base_name = wb.sheetnames[0]
    updated_sheets, updated_blocks = [], 0
    for d_str in sorted(covered.keys()):
        ws = next((wb[sn] for sn in wb.sheetnames if isinstance(wb[sn]["L5"].value, datetime) and wb[sn]["L5"].value.strftime("%Y-%m-%d") == d_str), None)
        if ws is None:
            has_data = any(wb[base_name].cell(r, c).value is not None for r in list(range(9, 33)) + list(range(39, 63)) for c in range(2, 23))
            ws = wb[base_name] if not has_data else wb.copy_worksheet(wb[base_name])
            if has_data:
                ws.title = _safe_sheet(f"Day {len(wb.sheetnames)} {d_str}", f"Day {len(wb.sheetnames)}")

        if sm.get("location"):
            ws["B5"] = sm["location"]
        if sm.get("chainage"):
            ws["E5"] = sm["chainage"]
        ws["G5"], ws["G35"], ws["L5"] = fwd_lbl, rev_lbl, datetime.strptime(d_str, "%Y-%m-%d")

        for hr in sorted(covered[d_str]):
            idx = DAILY_HOUR_ORDER.index(hr)
            for row, dkey in ((9 + idx, "forward"), (39 + idx, "reverse")):
                bucket = agg.get((d_str, hr, dkey), {})
                for col, cname in enumerate(SURVEY_COL_ORDER, start=2):
                    ws.cell(row, col).value = None if cname in TOLL_EXEMPT_COLS else int(bucket.get(cname, 0))
                ws.cell(row, 23).value = f"=SUM(B{row}:V{row})"
                updated_blocks += 1
        for col in range(2, 24):
            let = get_column_letter(col)
            ws.cell(33, col).value = f"=SUM({let}9:{let}32)"
            ws.cell(63, col).value = f"=SUM({let}39:{let}62)"
        updated_sheets.append(ws.title)

    wb.save(str(p))
    return {"daily_path": str(p), "updated_sheets": updated_sheets, "updated_hour_blocks": updated_blocks, "forward_label": fwd_lbl, "reverse_label": rev_lbl, "unverified_lorries_in_others": unv_added}
