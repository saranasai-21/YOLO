"""Backend logic for the browser-based Stage-2 Axle / Wheel Detector Studio.

Allows users to operate the entire Stage-2 workflow from the frontend UI with
zero command-line scripts:
1. Extract candidate side-view LCV/Truck/Tractor crops from any uploaded video.
2. Load, label (YOLO boxes: dual tyre pair = 1 position), and delete crops.
3. Train Faster R-CNN MobileNetV3-Large-FPN (BSD-3-Clause) with grouped
   train/val/test split and live progress updates, saving models/wheel_detector.pt
   and models/wheel_detector_metrics.json automatically.
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from backend.config_loader import resolve_path
from backend.detector import RTDETRv2Detector
from backend.video_utils import prepare_video_for_opencv

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _safe_crop_name(name: str) -> str:
    base = Path(name).name
    if base != name or ".." in name or "/" in name or "\\" in name:
        raise ValueError("Invalid crop filename.")
    return base


def extract_crops_from_videos(
    cfg: Dict[str, Any],
    video_paths: List[str],
    detector: RTDETRv2Detector,
    every_n_frames: int = 10,
    max_crops: int = 120,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    out_dir = resolve_path(cfg, "lorry_frames_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = resolve_path(cfg, "data_dir") / "converted_cache"
    default_fps = float(cfg.get("video", {}).get("default_fps_fallback", 25.0))

    axle_cats = set(cfg.get("axle_check_categories", cfg.get("lorry_categories", ["Lorry"])))
    raw_trigger = {"Truck", "LCV"}
    wcfg = cfg.get("wheel_detection", {})
    min_aspect = float(wcfg.get("min_aspect_ratio_side_view", 1.35))
    min_w = int(wcfg.get("min_lorry_box_width_px", 90))
    min_h = int(wcfg.get("min_lorry_box_height_px", 45))

    saved = 0
    for v_idx, vp in enumerate(video_paths):
        if saved >= max_crops:
            break
        vpath_orig = Path(vp)
        if progress_cb:
            progress_cb(5.0, f"Preparing {vpath_orig.name} for crop extraction...")
        vpath, vinfo = prepare_video_for_opencv(vpath_orig, cache_dir, default_fps=default_fps)
        total_frames = max(1, int(vinfo.get("frame_count", 0) or 1))
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue

        frame_idx = 0
        try:
            while saved < max_crops:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % max(1, every_n_frames) == 0:
                    det = detector.detect(frame)
                    h_img, w_img = frame.shape[:2]
                    for i in range(len(det.xyxy)):
                        raw_name = det.class_names[i]
                        cat = detector.map_to_report_category(raw_name)
                        if cat not in axle_cats and raw_name not in raw_trigger:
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
                        fname = f"{vpath_orig.stem}_f{frame_idx:06d}_{i}_{safe_cls}.jpg"
                        cv2.imwrite(str(out_dir / fname), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        saved += 1
                        if saved >= max_crops:
                            break
                if progress_cb and frame_idx % 30 == 0:
                    pct = min(98.0, 5.0 + 93.0 * ((v_idx + frame_idx / total_frames) / max(len(video_paths), 1)))
                    progress_cb(round(pct, 1), f"Scanning {vpath_orig.name}: extracted {saved}/{max_crops} side-view crops...")
                frame_idx += 1
        finally:
            cap.release()

    if progress_cb:
        progress_cb(100.0, f"Extracted {saved} commercial/LCV/truck crop(s).")
    return {"extracted": saved, "crops_dir": str(out_dir)}


def list_studio_crops(cfg: Dict[str, Any]) -> Dict[str, Any]:
    img_dir = resolve_path(cfg, "lorry_frames_dir")
    lbl_dir = resolve_path(cfg, "wheel_labels_dir")
    items: List[Dict[str, Any]] = []
    labelled_count = 0

    if img_dir.exists():
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = lbl_dir / f"{p.stem}.txt"
            boxes: List[Dict[str, float]] = []
            if lbl.exists():
                for ln in lbl.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) < 5:
                        continue
                    _, xc, yc, bw, bh = [float(x) for x in parts[:5]]
                    boxes.append({
                        "x1": max(0.0, xc - bw * 0.5),
                        "y1": max(0.0, yc - bh * 0.5),
                        "x2": min(1.0, xc + bw * 0.5),
                        "y2": min(1.0, yc + bh * 0.5),
                    })
                labelled_count += 1
            items.append({
                "name": p.name,
                "labelled": lbl.exists(),
                "box_count": len(boxes),
                "boxes": boxes,
            })

    return {
        "total": len(items),
        "labelled": labelled_count,
        "crops": items,
    }


def save_crop_labels(cfg: Dict[str, Any], filename: str, boxes: List[Dict[str, float]]) -> Dict[str, Any]:
    safe = _safe_crop_name(filename)
    img_dir = resolve_path(cfg, "lorry_frames_dir")
    lbl_dir = resolve_path(cfg, "wheel_labels_dir")
    img_path = img_dir / safe
    if not img_path.exists():
        raise FileNotFoundError(f"Crop not found: {safe}")
    lbl_dir.mkdir(parents=True, exist_ok=True)
    lbl_path = lbl_dir / f"{img_path.stem}.txt"

    lines: List[str] = []
    for b in boxes:
        x1 = max(0.0, min(1.0, float(b.get("x1", 0.0))))
        y1 = max(0.0, min(1.0, float(b.get("y1", 0.0))))
        x2 = max(0.0, min(1.0, float(b.get("x2", 0.0))))
        y2 = max(0.0, min(1.0, float(b.get("y2", 0.0))))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        bw = x2 - x1
        bh = y2 - y1
        if bw < 0.01 or bh < 0.01:
            continue
        xc = x1 + bw * 0.5
        yc = y1 + bh * 0.5
        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"name": safe, "saved_boxes": len(lines)}


def delete_crop(cfg: Dict[str, Any], filename: str) -> Dict[str, Any]:
    safe = _safe_crop_name(filename)
    img_path = resolve_path(cfg, "lorry_frames_dir") / safe
    lbl_path = resolve_path(cfg, "wheel_labels_dir") / f"{Path(safe).stem}.txt"
    img_path.unlink(missing_ok=True)
    lbl_path.unlink(missing_ok=True)
    return {"deleted": safe}


def clear_studio_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    img_dir = resolve_path(cfg, "lorry_frames_dir")
    lbl_dir = resolve_path(cfg, "wheel_labels_dir")
    for d in (img_dir, lbl_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    return {"cleared": True}


def train_wheel_detector_from_ui(
    cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    import sys
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    root = Path(cfg["_root_dir"])
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.train_wheel_detector import (
        WheelPositionDataset,
        collate_fn,
        collect_pairs,
        evaluate_pairs,
        grouped_split,
    )

    wcfg = cfg["wheel_detection"]
    tcfg = wcfg["training"]
    img_dir = resolve_path(cfg, "lorry_frames_dir")
    lbl_dir = resolve_path(cfg, "wheel_labels_dir")
    out_weights = resolve_path(cfg, "wheel_model_weights")
    metrics_path = resolve_path(cfg, wcfg.get("metrics_path", "models/wheel_detector_metrics.json"))
    out_weights.parent.mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(img_dir, lbl_dir)
    if len(pairs) < 10:
        raise ValueError(
            f"Found only {len(pairs)} labelled crop(s). Label at least 10 side-view commercial vehicle crops first."
        )

    train_p, val_p, test_p = grouped_split(
        pairs,
        float(tcfg.get("train_split", 0.70)),
        float(tcfg.get("val_split", 0.15)),
        int(tcfg.get("seed", 42)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = int(tcfg.get("batch_size", 4))
    epochs = int(epochs_override) if epochs_override else int(tcfg.get("epochs", 25))
    epochs = max(3, min(100, epochs))

    if progress_cb:
        progress_cb(3.0, f"Initializing Faster R-CNN on {device} (train={len(train_p)}, val={len(val_p)}, test={len(test_p)})...")

    train_loader = DataLoader(WheelPositionDataset(train_p, augment=True), batch_size=bs, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(WheelPositionDataset(val_p, augment=False), batch_size=bs, shuffle=False, collate_fn=collate_fn) if val_p else None

    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tcfg.get("learning_rate", 5e-4)),
    )

    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, targets in train_loader:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())
        tr_loss /= max(len(train_loader), 1)

        val_loss = tr_loss
        if val_loader is not None:
            val_loss = 0.0
            with torch.no_grad():
                model.train()
                for imgs, targets in val_loader:
                    imgs = [i.to(device) for i in imgs]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    val_loss += float(sum(model(imgs, targets).values()).item())
            val_loss /= max(len(val_loader), 1)

        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": model.state_dict(), "config": tcfg, "best_val_loss": best_val_loss}, str(out_weights))

        if progress_cb:
            pct = 5.0 + 88.0 * (epoch / epochs)
            progress_cb(round(pct, 1), f"Epoch {epoch}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

    best_ck = torch.load(str(out_weights), map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    test_metrics = evaluate_pairs(
        model,
        test_p or val_p,
        device,
        float(wcfg.get("confidence_threshold", 0.65)),
        float(wcfg.get("nms_iou_threshold", 0.40)),
        set(int(x) for x in wcfg.get("valid_wheel_positions_one_side", [2, 3, 4, 5, 6, 7, 8])),
    )
    report = {
        "model_path": str(out_weights),
        "architecture": "Faster R-CNN MobileNetV3-Large-FPN (BSD-3-Clause)",
        "splits": {"train": len(train_p), "val": len(val_p), "test": len(test_p)},
        "best_val_loss": round(best_val_loss, 4),
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(100.0, f"Training complete! Verified accuracy={test_metrics['exact_accuracy_on_verified']*100:.1f}%")
    return report
