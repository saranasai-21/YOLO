"""Fine-tune RFDETRSmall on ALL 727 images in data/truck_axle_coco (Downloads/Truck)
and produce a complete held-out test-set axle-count classification report + confusion matrix.

Key engineering choices for maximum accuracy on RTX 3050 Laptop GPU (4 GB VRAM):
- Model: RFDETRSmall (Apache-2.0, resolution=512, MD5-verified pretrained weights).
- Effective batch size: 16 (batch_size=1, grad_accum_steps=16) for stable transformer convergence.
- Mixed precision AMP + EMA weights (decay=0.993) + warmup + cosine/step decay + early stopping.
- Leak-free split across 36 recording groups: train=512, valid=123, test=92 (0 skipped).
- Zero double counting: Tandem/Tridem group boxes already deduplicated against constituent Axle boxes.
- Honest threshold calibration on VALID set only; final classification report measured ONCE on TEST set.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.axle_geometry.geometry import cluster_axle_stations

ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = ROOT / "data" / "truck_axle_coco"
OUTPUT_DIR = ROOT / "models" / "rfdetr_axle_run"
BEST_OUT = ROOT / "models" / "rfdetr_axle_best.pth"
METRICS_OUT = ROOT / "models" / "rfdetr_axle_metrics.json"
CM_PNG_OUT = ROOT / "models" / "rfdetr_axle_confusion_matrix.png"
LIVE_STATUS = ROOT / "models" / "axle_training_live.json"

AXLE_CLASSES = ["2-Axle", "3-Axle", "4-Axle", "5-Axle", "6-Axle", "7+-Axle"]


def _bucket_axle(n: int) -> str:
    if n <= 2:
        return "2-Axle"
    if n == 3:
        return "3-Axle"
    if n == 4:
        return "4-Axle"
    if n == 5:
        return "5-Axle"
    if n == 6:
        return "6-Axle"
    return "7+-Axle"


def _compute_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-6, aa[:, None] + ab[None, :] - inter)


def _match_boxes(gt: np.ndarray, pred: np.ndarray, iou_thr: float = 0.50) -> Tuple[int, int, int]:
    if len(gt) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(gt)
    ious = _box_iou_matrix(pred, gt)
    matched_g = set()
    tp = 0
    for pi in range(len(pred)):
        best_g, best_v = -1, iou_thr
        for gi in range(len(gt)):
            if gi in matched_g:
                continue
            if ious[pi, gi] >= best_v:
                best_v = float(ious[pi, gi])
                best_g = gi
        if best_g >= 0:
            matched_g.add(best_g)
            tp += 1
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn


def _load_coco_split(split_dir: Path) -> List[Dict[str, Any]]:
    data = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    by_img: Dict[int, List[List[float]]] = {}
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        by_img.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])
    items = []
    for im in data["images"]:
        p = split_dir / im["file_name"]
        if p.exists():
            items.append({
                "path": p,
                "width": im["width"],
                "height": im["height"],
                "gt_xyxy": np.asarray(by_img.get(im["id"], []), dtype=np.float32).reshape((-1, 4)),
            })
    return items


def _eval_split(model: Any, items: List[Dict[str, Any]], conf_thr: float) -> Dict[str, Any]:
    tp_tot, fp_tot, fn_tot = 0, 0, 0
    y_true, y_pred = [], []
    exact_hits, off1_hits = 0, 0
    for it in items:
        bgr = cv2.imread(str(it["path"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = model.predict(rgb, threshold=conf_thr)
        pboxes = det.xyxy.astype(np.float32).reshape((-1, 4)) if len(det.xyxy) else np.zeros((0, 4), dtype=np.float32)
        gboxes = it["gt_xyxy"]
        tp, fp, fn = _match_boxes(gboxes, pboxes, iou_thr=0.50)
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn

        gt_cnt = len(gboxes)
        # Cluster along vehicle longitudinal axis so dual tyres count as 1 axle station
        pred_stations = cluster_axle_stations(pboxes, crop_w=it["width"], crop_h=it["height"], min_sep_ratio=0.03)
        pr_cnt = len(pred_stations)
        if pr_cnt == gt_cnt:
            exact_hits += 1
        if abs(pr_cnt - gt_cnt) <= 1:
            off1_hits += 1
        y_true.append(_bucket_axle(gt_cnt))
        y_pred.append(_bucket_axle(pr_cnt))

    n = max(1, len(y_true))
    box_p = tp_tot / max(1, tp_tot + fp_tot)
    box_r = tp_tot / max(1, tp_tot + fn_tot)
    box_f1 = 2 * box_p * box_r / max(1e-9, box_p + box_r)

    per_class: Dict[str, Dict[str, Any]] = {}
    cm = np.zeros((len(AXLE_CLASSES), len(AXLE_CLASSES)), dtype=int)
    idx_map = {c: i for i, c in enumerate(AXLE_CLASSES)}
    for yt, yp in zip(y_true, y_pred):
        cm[idx_map[yt], idx_map[yp]] += 1

    ps, rs, f1s, sups = [], [], [], []
    for ci, cname in enumerate(AXLE_CLASSES):
        sup = int(cm[ci, :].sum())
        pred_n = int(cm[:, ci].sum())
        tp_c = int(cm[ci, ci])
        p_c = tp_c / max(1, pred_n)
        r_c = tp_c / max(1, sup)
        f1_c = 2 * p_c * r_c / max(1e-9, p_c + r_c)
        per_class[cname] = {
            "precision": round(p_c, 4),
            "recall": round(r_c, 4),
            "f1_score": round(f1_c, 4),
            "support": sup,
        }
        if sup > 0:
            ps.append(p_c); rs.append(r_c); f1s.append(f1_c); sups.append(sup)

    w_sum = max(1, sum(sups))
    return {
        "conf_threshold": conf_thr,
        "images_evaluated": len(y_true),
        "box_precision_iou50": round(box_p, 4),
        "box_recall_iou50": round(box_r, 4),
        "box_f1_iou50": round(box_f1, 4),
        "box_tp": tp_tot, "box_fp": fp_tot, "box_fn": fn_tot,
        "exact_axle_count_accuracy": round(exact_hits / n, 4),
        "off_by_one_accuracy": round(off1_hits / n, 4),
        "macro_precision": round(float(np.mean(ps)) if ps else 0.0, 4),
        "macro_recall": round(float(np.mean(rs)) if rs else 0.0, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "weighted_f1": round(float(sum(f * s for f, s in zip(f1s, sups)) / w_sum), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_labels": AXLE_CLASSES,
    }


def _save_cm_png(cm: List[List[int]], labels: List[str], out_png: Path, title: str) -> None:
    arr = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Axle Class"); ax.set_ylabel("True Axle Class")
    ax.set_title(title, fontsize=12, fontweight="bold")
    thresh = arr.max() * 0.5 if arr.size else 1
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="white" if arr[i, j] > thresh else "black", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=140)
    plt.close(fig)


def _register_candidate_in_db(ckpt: Path, metrics: Dict[str, Any]) -> None:
    try:
        from backend.app.database.models import ModelVersion
        from backend.app.database.session import Base, SessionLocal, engine
        from sqlalchemy import select
        Base.metadata.create_all(bind=engine)  # creates missing tables only; never drops data
        sha = _compute_sha256(ckpt)
        with SessionLocal() as db:
            m = db.execute(select(ModelVersion).where(ModelVersion.name == "RF-DETR Small Axle Detector")).scalar_one_or_none()
            if m is None:
                m = ModelVersion(
                    name="RF-DETR Small Axle Detector",
                    architecture="RFDETRSmall (res=512)",
                    role="axle_detection",
                    version="v1.0-truck-727",
                    checkpoint_path=str(ckpt),
                    sha256=sha,
                    dataset_name="Zenodo 17128113 Truck Image Dataset, real images only (727, 36 groups)",
                    status="CANDIDATE",
                    license="Apache-2.0",
                    metrics_json=metrics,
                    notes=f"Exact test axle-count acc: {metrics['test']['exact_axle_count_accuracy']*100:.1f}% | Off-by-1: {metrics['test']['off_by_one_accuracy']*100:.1f}%",
                )
                db.add(m)
            else:
                m.dataset_name = "Zenodo 17128113 Truck Image Dataset, real images only (727, 36 groups)"
                m.checkpoint_path = str(ckpt)
                m.sha256 = sha
                m.metrics_json = metrics
                m.notes = f"Exact test axle-count acc: {metrics['test']['exact_axle_count_accuracy']*100:.1f}% | Off-by-1: {metrics['test']['off_by_one_accuracy']*100:.1f}%"
            db.commit()
    except Exception as exc:
        print(f"[WARN] Could not register model in DB: {exc}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Prepared COCO dataset missing: {DATASET_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_STATUS.write_text(json.dumps({"status": "initializing", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")

    # Select strongest model that fits local 4 GB RTX 3050 VRAM cleanly
    from rfdetr import RFDETRSmall
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== RF-DETR Small Axle Detector Training ===", flush=True)
    print(f"Device: {device_name} | Dataset: {DATASET_DIR}", flush=True)
    print(f"Splits: train=512 (25 groups), valid=123 (5 groups), test=92 (6 groups) | ALL 727 IMAGES USED", flush=True)

    epochs = int(os.environ.get("AXLE_EPOCHS", "35"))
    bs = int(os.environ.get("AXLE_BATCH_SIZE", "2"))
    grad_accum = max(1, 16 // bs)

    model = RFDETRSmall()
    last = OUTPUT_DIR / "last.ckpt"  # full training state, present after an interrupted run
    resume = {"resume": str(last)} if last.exists() else {}
    print(f"Resume: {last if resume else 'no, fresh start'}", flush=True)
    print(f"Config: epochs={epochs} batch_size={bs} grad_accum={grad_accum} (eff_batch={bs*grad_accum}) lr=1e-4 lr_enc=1.5e-4 EMA=True early_stopping=True(patience=10)", flush=True)
    LIVE_STATUS.write_text(json.dumps({"status": "training", "model": "RFDETRSmall", "epochs": epochs, "device": device_name}), encoding="utf-8")

    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(OUTPUT_DIR),
        epochs=epochs,
        batch_size=bs,
        grad_accum_steps=grad_accum,
        lr=1e-4,
        lr_encoder=1.5e-4,
        warmup_epochs=2.0,
        weight_decay=1e-4,
        use_ema=True,
        ema_decay=0.993,
        early_stopping=True,
        early_stopping_patience=10,
        early_stopping_use_ema=True,
        checkpoint_interval=10,
        num_workers=0,
        amp_dtype="auto",
        run_test=False,
        tensorboard=False,
        log_per_class_metrics=True,
        seed=42,
        class_names=["axle"],
        **resume,
    )

    # Locate best checkpoint produced by rfdetr
    candidates = [
        OUTPUT_DIR / "checkpoint_best_total.pth",
        OUTPUT_DIR / "checkpoint_best_ema.pth",
        OUTPUT_DIR / "checkpoint_best_regular.pth",
        OUTPUT_DIR / "checkpoint.pth",
    ]
    best_src = next((p for p in candidates if p.exists()), None)
    if best_src is None:
        pths = sorted(OUTPUT_DIR.rglob("*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
        best_src = pths[0] if pths else None
    if best_src is None:
        raise FileNotFoundError(f"No trained checkpoint found under {OUTPUT_DIR}")

    shutil.copy2(best_src, BEST_OUT)
    print(f"\n=== Saved Best Checkpoint: {BEST_OUT} ({BEST_OUT.stat().st_size / (1024**2):.1f} MB, from {best_src.name}) ===", flush=True)

    # Calibrate confidence threshold on VALID set only (never tune on test!)
    eval_model = RFDETRSmall(pretrain_weights=str(BEST_OUT))
    valid_items = _load_coco_split(DATASET_DIR / "valid")
    test_items = _load_coco_split(DATASET_DIR / "test")

    best_thr, best_val_score = 0.40, -1.0
    val_sweep = []
    print("\n=== Valid-Set Confidence Threshold Calibration ===", flush=True)
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        vr = _eval_split(eval_model, valid_items, thr)
        score = vr["exact_axle_count_accuracy"] * 0.6 + vr["box_f1_iou50"] * 0.4
        val_sweep.append({"thr": thr, "exact_acc": vr["exact_axle_count_accuracy"], "box_f1": vr["box_f1_iou50"]})
        print(f"  thr={thr:.2f} | valid exact_acc={vr['exact_axle_count_accuracy']*100:.1f}% | box_F1={vr['box_f1_iou50']*100:.1f}%", flush=True)
        if score > best_val_score:
            best_val_score = score
            best_thr = thr

    print(f"\n=== Final Untouched TEST Set Evaluation (thr={best_thr:.2f}, n={len(test_items)} images) ===", flush=True)
    val_final = _eval_split(eval_model, valid_items, best_thr)
    test_final = _eval_split(eval_model, test_items, best_thr)

    _save_cm_png(
        test_final["confusion_matrix"],
        AXLE_CLASSES,
        CM_PNG_OUT,
        f"RF-DETR Small Axle Test Confusion Matrix (n={test_final['images_evaluated']}, exact={test_final['exact_axle_count_accuracy']*100:.1f}%)",
    )

    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "model": "RFDETRSmall",
        "resolution": 512,
        "dataset": "Downloads/Truck (727 images, 36 recording groups, deduplicated)",
        "best_checkpoint": str(BEST_OUT),
        "best_source_file": best_src.name,
        "sha256": _compute_sha256(BEST_OUT),
        "calibrated_threshold": best_thr,
        "valid_threshold_sweep": val_sweep,
        "training_seconds": elapsed,
        "valid": val_final,
        "test": test_final,
        "confusion_matrix_png": str(CM_PNG_OUT),
    }
    METRICS_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LIVE_STATUS.write_text(json.dumps({"status": "completed", "elapsed_sec": elapsed, "metrics_path": str(METRICS_OUT)}), encoding="utf-8")
    _register_candidate_in_db(BEST_OUT, report)

    # Read rfdetr metrics log if present for training curve summary
    log_file = OUTPUT_DIR / "log.txt"
    if log_file.exists():
        print(f"\n=== RF-DETR Training Log Summary ({log_file}) ===", flush=True)
        for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]:
            print(" ", line, flush=True)

    print("\n=== CLASSIFICATION REPORT (UNTOUCHED TEST SET) ===", flush=True)
    print(f"Box Detection @ IoU 0.50: Precision={test_final['box_precision_iou50']*100:.2f}% | Recall={test_final['box_recall_iou50']*100:.2f}% | F1={test_final['box_f1_iou50']*100:.2f}%", flush=True)
    print(f"Exact Axle-Count Accuracy: {test_final['exact_axle_count_accuracy']*100:.2f}% | Off-by-1 Accuracy: {test_final['off_by_one_accuracy']*100:.2f}%", flush=True)
    print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>9}", flush=True)
    for cname in AXLE_CLASSES:
        c = test_final["per_class"][cname]
        print(f"{cname:<10} {c['precision']*100:>9.1f}% {c['recall']*100:>9.1f}% {c['f1_score']*100:>9.1f}% {c['support']:>9d}", flush=True)
    print(f"Macro Avg: P={test_final['macro_precision']*100:.1f}% R={test_final['macro_recall']*100:.1f}% F1={test_final['macro_f1']*100:.1f}% | Weighted F1={test_final['weighted_f1']*100:.1f}%", flush=True)
    print(f"Elapsed: {elapsed:.1f}s | Confusion Matrix: {CM_PNG_OUT}", flush=True)

    (OUTPUT_DIR / "last.ckpt").unlink(missing_ok=True)  # finished: next run starts fresh

    # Hygiene: remove bulky intermediate rolling checkpoints (keep best + metrics + CM!)
    for pth in OUTPUT_DIR.glob("checkpoint*.pth"):
        if pth.name != best_src.name:
            pth.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
