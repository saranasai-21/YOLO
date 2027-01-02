"""Compare the app's current detector (UVH-26 RT-DETRv2-S) with the new RF-DETR vehicle detector.

Both run on data/vehicle_coco/{valid,test}. Thresholds are chosen on valid only; test is
reported once. Writes models/detector_comparison.json.

    python -m ml.evaluation.compare_detectors
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "vehicle_coco"
V2 = os.environ.get("VEH_VERSION") == "2"  # same valid and test images for both versions
TAG = "_v2" if V2 else ""
THRESHOLDS = [round(t, 2) for t in np.arange(0.10, 0.80, 0.05)]


def load_old():
    from backend.config_loader import load_config
    from backend.detector import RTDETRv2Detector
    cfg = load_config(ROOT / "config.yaml")
    cfg["model"]["confidence_threshold"] = 0.01  # keep low scores for mAP; cut later
    det = RTDETRv2Detector(cfg)

    def run(path: Path):
        r = det.detect(cv2.imread(str(path)))
        return r.xyxy, r.scores, r.class_ids  # checkpoint already outputs COCO ids 1..14 (same order as classes.json)
    return run


def load_new(offset: int):
    from rfdetr import RFDETRSmall
    model = RFDETRSmall(pretrain_weights=str(ROOT / "models" / f"rfdetr_vehicle{TAG}_best.pth"),
                        **({"resolution": (576, 960), "num_classes": 14} if V2 else {}))

    def run(path: Path):
        d = model.predict(Image.open(path).convert("RGB"), threshold=0.01)
        return d.xyxy, d.confidence, d.class_id + offset
    return run


STEPS, done_steps = 4000, 0  # images read in a full comparison (valid+test twice, plus class-id checks)


def predict(run, split: str) -> tuple[COCO, list[dict], float]:
    gt_file = DATA / split / "_annotations.coco.json"
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_file))
    dets, t0 = [], time.time()
    global done_steps
    for n, img in enumerate(gt.dataset["images"], 1):
        done_steps += 1
        if n % 25 == 0:
            print(f"progress {min(done_steps / STEPS, 0.99):.3f} {split} images {n}/{len(gt.dataset['images'])}", flush=True)
        xyxy, scores, cls = run(DATA / split / img["file_name"])
        for b, s, c in zip(np.asarray(xyxy), np.asarray(scores), np.asarray(cls)):
            dets.append({"image_id": img["id"], "category_id": int(c), "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    ms = (time.time() - t0) / len(gt.dataset["images"]) * 1000
    return gt, dets, ms


def coco_map(gt: COCO, dets: list[dict], agnostic: bool = False) -> tuple[float, float]:
    if not dets:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        e = COCOeval(gt, dt, "bbox")
        e.params.useCats = 0 if agnostic else 1
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[0]), float(e.stats[1])


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def found_at(gt: COCO, dets: list[dict], thr: float) -> dict:
    """Vehicle found/correct at IoU 0.5, ignoring class (greedy by score); plus class accuracy of matches."""
    by_img: dict[int, list[dict]] = {}
    for d in dets:
        if d["score"] >= thr:
            by_img.setdefault(d["image_id"], []).append(d)
    tp = fp = n_gt = cls_ok = 0
    for img_id in gt.getImgIds():
        g = gt.loadAnns(gt.getAnnIds(imgIds=img_id))
        n_gt += len(g)
        p = sorted(by_img.get(img_id, []), key=lambda d: -d["score"])
        if not p:
            continue
        if not g:
            fp += len(p); continue
        gb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in g])
        pb = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in p])
        m = iou(pb, gb); used = set()
        for i in range(len(p)):
            j = next((j for j in np.argsort(-m[i]) if m[i, j] >= 0.5 and j not in used), None)
            if j is None:
                fp += 1
            else:
                used.add(j); tp += 1; cls_ok += int(p[i]["category_id"] == g[j]["category_id"])
    r, pr = tp / max(n_gt, 1), tp / max(tp + fp, 1)
    return {"threshold": thr, "found_recall": r, "correct_precision": pr,
            "f1": 2 * r * pr / max(r + pr, 1e-9), "class_accuracy_of_found": cls_ok / max(tp, 1),
            "missed": n_gt - tp, "false": fp, "ground_truth": n_gt}


def evaluate(name: str, run, fixed_thr: float | None = None) -> dict:
    gv, dv, _ = predict(run, "valid")
    best = max((found_at(gv, dv, t) for t in THRESHOLDS), key=lambda x: x["f1"])
    thr = fixed_thr if fixed_thr is not None else best["threshold"]
    gt, dt, ms = predict(run, "test")
    m, m50 = coco_map(gt, dt)
    am, am50 = coco_map(gt, dt, agnostic=True)
    out = {"model": name, "threshold_from_valid": thr, "ms_per_image": round(ms, 1),
           "test_mAP50_95": m, "test_mAP50": m50, "test_any_vehicle_mAP50_95": am,
           "test_any_vehicle_mAP50": am50, "test_at_threshold": found_at(gt, dt, thr)}
    if fixed_thr is not None:
        out["test_at_best_valid_threshold"] = found_at(gt, dt, best["threshold"])
    print(json.dumps(out, indent=1), flush=True)
    return out


def main() -> None:
    results = {"test_images": 1000, "note": "thresholds chosen on valid (500 imgs); test used once"}
    results["current_rtdetrv2_s"] = evaluate("UVH-26 RT-DETRv2-S (current app)", load_old(), fixed_thr=0.35)
    import torch; torch.cuda.empty_cache()
    # RF-DETR class ids: pick the offset that matches valid labels (wrong one scores ~0)
    scores = {}
    for off in (0, 1):
        g, d, _ = predict(load_new(off), "valid")
        scores[off] = coco_map(g, d)[1]
        print(f"class-id offset {off}: valid mAP50 {scores[off]:.3f}", flush=True)
        if off == 0 and scores[0] > 0.3:
            break
    off = max(scores, key=scores.get)
    results["new_rfdetr_small"] = evaluate("RF-DETR Small vehicle (Phase 2)", load_new(off))
    out = ROOT / "models" / f"detector_comparison{TAG}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
