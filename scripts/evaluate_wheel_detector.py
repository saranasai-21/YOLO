"""Evaluate the trained side-view lorry wheel-position detector on labelled data.

Reports exact one-side wheel count accuracy, MAE, and Unverified rate.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config_loader import load_config, resolve_path
from backend.wheel_detector import WheelPositionDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate wheel-position detector")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wd = WheelPositionDetector(cfg)
    if not wd.is_ready:
        raise SystemExit(
            f"Trained wheel detector weights not found at {resolve_path(cfg, 'wheel_model_weights')}. "
            "Train weights first with scripts/train_wheel_detector.py."
        )

    img_dir = resolve_path(cfg, "lorry_frames_dir")
    lbl_dir = resolve_path(cfg, "wheel_labels_dir")
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    total = 0
    exact = 0
    unverified = 0
    abs_errors = []

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        gt_count = sum(1 for ln in lbl_path.read_text(encoding="utf-8").splitlines() if len(ln.strip().split()) >= 5)
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        pred_count, _ = wd.detect_wheel_positions_one_side(frame, np.array([0, 0, w, h], dtype=np.float32))
        total += 1
        if pred_count is None:
            unverified += 1
        else:
            if pred_count == gt_count:
                exact += 1
            abs_errors.append(abs(pred_count - gt_count))

    if total == 0:
        raise SystemExit(f"No labelled evaluation images found in {img_dir} and {lbl_dir}.")

    verified = total - unverified
    exact_acc = (exact / verified * 100.0) if verified > 0 else 0.0
    mae = float(np.mean(abs_errors)) if abs_errors else float("nan")
    print(f"Evaluated images : {total}")
    print(f"Verified         : {verified} ({verified / total * 100.0:.1f}%)")
    print(f"Unverified       : {unverified} ({unverified / total * 100.0:.1f}%)")
    print(f"Exact count acc  : {exact_acc:.1f}% (on verified)")
    print(f"Mean Abs Error   : {mae:.3f}")


if __name__ == "__main__":
    main()
