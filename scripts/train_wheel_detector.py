"""Train Stage-2 side-view wheel/axle detector (Faster R-CNN MobileNetV3, BSD-3).

Supports:
- Grouped train / val / test split (70/15/15) by video prefix to prevent near-identical
  frames from the same vehicle pass leaking across splits.
- Checkpoint resume if interrupted (saves models/wheel_detector_checkpoint.pt).
- Best-val-loss model selection -> saves models/wheel_detector.pt.
- Held-out test-set evaluation -> saves models/wheel_detector_metrics.json.

Expected data layout:
  - Images: cfg['paths']['lorry_frames_dir']/*.jpg|*.png
  - Labels: cfg['paths']['wheel_labels_dir']/<same_stem>.txt
    YOLO normalized format: `0 x_center y_center width height`
    Each box marks ONE wheel/axle POSITION along ONE side (dual tyre pair = 1 box).

Usage:
    python scripts/train_wheel_detector.py --config config.yaml
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json
import random
import re
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config_loader import load_config, resolve_path


class WheelPositionDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], augment: bool = False) -> None:
        self.pairs = pairs
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, lbl_path = self.pairs[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError(f"Unreadable image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        boxes: List[List[float]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                _, xc, yc, bw, bh = [float(p) for p in parts[:5]]
                x1 = max(0.0, (xc - bw * 0.5) * w)
                y1 = max(0.0, (yc - bh * 0.5) * h)
                x2 = min(float(w), (xc + bw * 0.5) * w)
                y2 = min(float(h), (yc + bh * 0.5) * h)
                if x2 > x1 + 2 and y2 > y1 + 2:
                    boxes.append([x1, y1, x2, y2])

        # Simple commercial-safe horizontal flip & mild brightness jitter
        if self.augment and random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            boxes = [[float(w) - x2, y1, float(w) - x1, y2] for x1, y1, x2, y2 in boxes]
        if self.augment and random.random() < 0.4:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12, 12)
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.ones((len(boxes),), dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        return img_t, {"boxes": boxes_t, "labels": labels_t}


def collate_fn(batch):
    return tuple(zip(*batch))


def collect_pairs(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    if not images_dir.exists() or not labels_dir.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    pairs: List[Tuple[Path, Path]] = []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in exts:
            continue
        lbl = labels_dir / f"{p.stem}.txt"
        if lbl.exists():
            pairs.append((p, lbl))
    return pairs


def group_key(stem: str) -> str:
    # Strip frame number suffix (_f000123_0_Truck) so same video/pass stays grouped
    m = re.match(r"^(.*)_f\d+_\d+.*$", stem)
    return m.group(1) if m else stem


def grouped_split(
    pairs: List[Tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    groups: Dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
    for pair in pairs:
        groups[group_key(pair[0].stem)].append(pair)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    if len(keys) < 3:
        # Fallback to image-level split when fewer than 3 distinct video stems exist
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = n - 2
            n_val = 1
        return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]

    n_total = len(pairs)
    train_p: List[Tuple[Path, Path]] = []
    val_p: List[Tuple[Path, Path]] = []
    test_p: List[Tuple[Path, Path]] = []
    for k in keys:
        grp = groups[k]
        if len(train_p) < n_total * train_ratio:
            train_p.extend(grp)
        elif len(val_p) < n_total * val_ratio:
            val_p.extend(grp)
        else:
            test_p.extend(grp)
    if not val_p and len(train_p) > 2:
        val_p.append(train_p.pop())
    if not test_p and len(train_p) > 2:
        test_p.append(train_p.pop())
    return train_p, val_p, test_p


def evaluate_pairs(
    model,
    pairs: List[Tuple[Path, Path]],
    device: torch.device,
    conf_thresh: float,
    nms_iou: float,
    valid_counts: set[int],
) -> Dict[str, object]:
    model.eval()
    total = 0
    exact = 0
    unverified = 0
    abs_errors: List[int] = []
    per_count: Dict[str, Dict[str, int]] = defaultdict(lambda: {"support": 0, "verified": 0, "exact": 0})

    for img_path, lbl_path in pairs:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        gt_count = sum(1 for ln in lbl_path.read_text(encoding="utf-8").splitlines() if len(ln.strip().split()) >= 5)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
        with torch.no_grad():
            pred = model([t])[0]
        boxes = pred["boxes"].detach().cpu().numpy()
        scores = pred["scores"].detach().cpu().numpy()
        labels = pred["labels"].detach().cpu().numpy()
        keep = (labels == 1) & (scores >= conf_thresh)
        boxes, scores = boxes[keep], scores[keep]

        pred_count = None
        if len(boxes) > 0:
            xywh = boxes.copy()
            xywh[:, 2] = boxes[:, 2] - boxes[:, 0]
            xywh[:, 3] = boxes[:, 3] - boxes[:, 1]
            idxs = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf_thresh, nms_iou)
            if len(idxs) > 0:
                idxs = np.array(idxs).reshape(-1)
                boxes, scores = boxes[idxs], scores[idxs]
                cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
                lower = cy >= h * 0.45
                boxes, scores = boxes[lower], scores[lower]
                if len(boxes) > 0:
                    cx = np.sort((boxes[:, 0] + boxes[:, 2]) * 0.5)
                    min_sep = max(14.0, w * 0.06)
                    distinct = 1
                    last_x = cx[0]
                    for x in cx[1:]:
                        if x - last_x >= min_sep:
                            distinct += 1
                            last_x = x
                    if distinct in valid_counts and float(np.mean(scores)) >= conf_thresh:
                        pred_count = distinct

        total += 1
        k = str(gt_count)
        per_count[k]["support"] += 1
        if pred_count is None:
            unverified += 1
        else:
            per_count[k]["verified"] += 1
            if pred_count == gt_count:
                exact += 1
                per_count[k]["exact"] += 1
            abs_errors.append(abs(pred_count - gt_count))

    verified = total - unverified
    return {
        "evaluated": total,
        "verified": verified,
        "unverified": unverified,
        "unverified_rate": round(unverified / max(total, 1), 4),
        "exact_accuracy_on_verified": round(exact / max(verified, 1), 4) if verified > 0 else 0.0,
        "mae_on_verified": round(float(np.mean(abs_errors)), 4) if abs_errors else None,
        "per_axle_count": dict(sorted(per_count.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 side-view wheel/axle detector")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wcfg = cfg["wheel_detection"]
    tcfg = wcfg["training"]
    img_dir = resolve_path(cfg, "lorry_frames_dir")
    lbl_dir = resolve_path(cfg, "wheel_labels_dir")
    out_weights = resolve_path(cfg, "wheel_model_weights")
    ckpt_path = resolve_path(cfg, wcfg.get("checkpoint_path", "models/wheel_detector_checkpoint.pt"))
    metrics_path = resolve_path(cfg, wcfg.get("metrics_path", "models/wheel_detector_metrics.json"))
    out_weights.parent.mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(img_dir, lbl_dir)
    if len(pairs) < 10:
        raise SystemExit(
            f"Found only {len(pairs)} labelled side-view images in {img_dir} / {lbl_dir}. "
            "Extract crops with scripts/extract_lorry_frames.py and label wheel positions (YOLO .txt) first."
        )

    train_p, val_p, test_p = grouped_split(
        pairs,
        float(tcfg.get("train_split", 0.70)),
        float(tcfg.get("val_split", 0.15)),
        int(tcfg.get("seed", 42)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage-2 wheel detector split: train={len(train_p)}, val={len(val_p)}, test={len(test_p)} | device={device}")

    bs = int(tcfg.get("batch_size", 4))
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

    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    if args.resume and ckpt_path.exists():
        ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        history = list(ck.get("history", []))
        print(f"Resumed from epoch {start_epoch - 1} (best_val_loss={best_val_loss:.4f})")

    epochs = int(tcfg.get("epochs", 40))
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, targets in train_loader:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())
        tr_loss /= max(len(train_loader), 1)

        val_loss = tr_loss
        if val_loader is not None:
            val_loss = 0.0
            with torch.no_grad():
                # Torchvision Faster R-CNN returns loss dict only in train mode
                model.train()
                for imgs, targets in val_loader:
                    imgs = [i.to(device) for i in imgs]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    val_loss += float(sum(model(imgs, targets).values()).item())
            val_loss /= max(len(val_loader), 1)

        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})
        print(f"Epoch {epoch:03d}/{epochs:03d} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": model.state_dict(), "config": tcfg, "best_val_loss": best_val_loss}, str(out_weights))

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "history": history,
        }, str(ckpt_path))

    # Reload best weights for honest held-out test evaluation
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
    ckpt_path.unlink(missing_ok=True)
    print(f"\nSaved best wheel detector weights -> {out_weights}")
    print(f"Saved test metrics -> {metrics_path}")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
