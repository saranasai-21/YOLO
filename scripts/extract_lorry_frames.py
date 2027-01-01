"""Extract candidate side-view lorry frames/crops for wheel-position labelling.

Usage:
    python scripts/extract_lorry_frames.py --video <path-to-video> --config config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config_loader import load_config, resolve_path
from backend.detector import RTDETRv2Detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract lorry crops for wheel-position labelling")
    parser.add_argument("--video", required=True, help="Path to input traffic CCTV video")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    parser.add_argument("--every", type=int, default=15, help="Extract from every Nth frame")
    parser.add_argument("--max-crops", type=int, default=500, help="Maximum lorry crops to save")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve_path(cfg, "lorry_frames_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    lorry_cats = set(cfg.get("axle_check_categories", cfg.get("lorry_categories", ["Lorry"])))
    raw_trigger = {"Truck", "LCV"}
    min_aspect = float(cfg["wheel_detection"]["min_aspect_ratio_side_view"])
    min_w = int(cfg["wheel_detection"]["min_lorry_box_width_px"])
    min_h = int(cfg["wheel_detection"]["min_lorry_box_height_px"])

    detector = RTDETRv2Detector(cfg)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    vname = Path(args.video).stem
    frame_idx = 0
    saved = 0

    while saved < args.max_crops:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % args.every == 0:
            det = detector.detect(frame)
            h_img, w_img = frame.shape[:2]
            for i in range(len(det.xyxy)):
                raw_name = det.class_names[i]
                cat = detector.map_to_report_category(raw_name)
                if cat not in lorry_cats and raw_name not in raw_trigger:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in det.xyxy[i]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                bw, bh = x2 - x1, y2 - y1
                if bw < min_w or bh < min_h:
                    continue
                if (bw / max(bh, 1)) < min_aspect:
                    continue
                crop = frame[y1:y2, x1:x2]
                safe_cls = raw_name.replace("/", "-").replace(" ", "_")
                out_path = out_dir / f"{vname}_f{frame_idx:06d}_{i}_{safe_cls}.jpg"
                cv2.imwrite(str(out_path), crop)
                saved += 1
                if saved >= args.max_crops:
                    break
        frame_idx += 1

    cap.release()
    print(f"Saved {saved} candidate side-view commercial/LCV/truck crops to {out_dir}")
    print("Label each wheel POSITION along ONE side (dual tyre pair = 1 box) in YOLO format (.txt) under:")
    print(f"  {resolve_path(cfg, 'wheel_labels_dir')}")


if __name__ == "__main__":
    main()
