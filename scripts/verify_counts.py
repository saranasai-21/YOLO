"""Verify pipeline vehicle counts against manual ground truth.

Compares predicted category totals (from an Excel report produced by the app
or by running the pipeline directly) against a manual ground-truth CSV/Excel file,
and reports measured per-category accuracy and processing speed. Never reports
unmeasured accuracy.

Ground-truth CSV format (columns: category,count):
    Two-Wheeler,42
    Three-Wheeler,12
    Car/Jeep/Van,28
    LCV,5
    Bus/Mini-bus,3
    Lorry,4
    Cycle,6
    Other,0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config_loader import load_config, resolve_path


def load_ground_truth(path: Path) -> Dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {path}")
    out: Dict[str, int] = {}
    if path.suffix.lower() in {".xlsx", ".xls"}:
        wb = load_workbook(str(path), data_only=True)
        ws = wb.active
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row and row[0] is not None and row[1] is not None:
                out[str(row[0]).strip()] = int(row[1])
    else:
        with path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for r in reader:
                cat = (r.get("category") or r.get("Category") or "").strip()
                cnt = r.get("count") or r.get("Count") or "0"
                if cat:
                    out[cat] = int(float(cnt))
    return out


def load_predicted_totals(excel_path: Path, summary_sheet: str) -> Dict[str, int]:
    wb = load_workbook(str(excel_path), data_only=True)
    ws = wb[summary_sheet]
    headers = [cell.value for cell in ws[1]]
    last_row = [cell.value for cell in ws[ws.max_row]]
    totals: Dict[str, int] = {}
    for h, v in zip(headers, last_row):
        if h and h != "Date":
            try:
                totals[str(h)] = int(v or 0)
            except (TypeError, ValueError):
                pass
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify counts against manual ground truth")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--report", help="Path to generated *_vehicle_counts.xlsx")
    parser.add_argument("--summary-json", help="Optional *_summary.json for FPS reporting")
    parser.add_argument("--ground-truth", help="Override ground truth CSV/Excel path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gt_path = Path(args.ground_truth) if args.ground_truth else resolve_path(cfg, "ground_truth_file")
    if not gt_path.exists():
        print(f"Ground truth file not found at: {gt_path}")
        print("Provide --ground-truth <path> with columns: category,count. No accuracy is claimed.")
        return

    if not args.report:
        print("No --report Excel file provided. Run the app on your sample video first.")
        return

    report_path = Path(args.report)
    summary_sheet = str(cfg["excel"].get("summary_sheet_name", "Daily Summary"))
    gt = load_ground_truth(gt_path)
    pred = load_predicted_totals(report_path, summary_sheet)

    print(f"\nVerification report: {report_path.name} vs {gt_path.name}")
    print(f"{'Category':<22} {'Manual':>8} {'Predicted':>10} {'Diff':>8} {'Accuracy':>10}")
    print("-" * 64)
    for cat, manual in gt.items():
        pred_key = "Lorry (Total)" if cat == "Lorry" else cat
        p = pred.get(pred_key, 0)
        diff = p - manual
        if manual == 0:
            acc_str = "100.0%" if p == 0 else "N/A"
        else:
            acc = max(0.0, 1.0 - abs(diff) / manual) * 100.0
            acc_str = f"{acc:.1f}%"
        print(f"{cat:<22} {manual:>8} {p:>10} {diff:>+8} {acc_str:>10}")

    if args.summary_json and Path(args.summary_json).exists():
        meta = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
        print("-" * 64)
        print(
            f"Device: {meta.get('device')} | Processed frames: {meta.get('processed_frames')} | "
            f"Time: {meta.get('processing_seconds')}s | Speed: {meta.get('processing_fps')} FPS"
        )


if __name__ == "__main__":
    main()
