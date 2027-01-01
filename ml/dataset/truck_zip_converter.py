"""LabelMe Truck.zip converter with strict axle/tandem/tridem double-count prevention.

Handles all 727 images & 727 LabelMe JSONs in Truck.zip:
- Shapes supported: rectangle, polygon, circle (converted cleanly to axis-aligned xyxy).
- Labels: Truck, Axle, Tandem, Tridem.
- CRITICAL: Never double-counts a Tandem/Tridem group box AND its constituent Axle boxes!
  * Detection dataset exports clean `Axle` bounding boxes (when constituent Axle boxes
    exist inside a Tandem/Tridem group, the group box is NOT added as extra axles).
  * Per-truck audit JSON records exact deduplicated axle-station count derived solely
    from unique Axle boxes (or group fallback when constituent boxes are absent:
    Tandem=2, Tridem=3 ONLY when un-overlapped).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Tuple
import zipfile

import numpy as np


def _shape_to_xyxy(shape: Dict[str, Any], img_w: int, img_h: int) -> Tuple[float, float, float, float] | None:
    stype = str(shape.get("shape_type", "")).lower()
    pts = shape.get("points") or []
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None

    if stype == "circle" and len(arr) >= 2:
        cx, cy = arr[0, 0], arr[0, 1]
        r = float(np.hypot(arr[1, 0] - cx, arr[1, 1] - cy))
        x1, y1, x2, y2 = cx - r, cy - r, cx + r, cy + r
    else:
        x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
        x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())

    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


def _overlap_ratio_inner(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_in = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_in


def deduplicate_axle_annotations(
    axle_boxes: List[Tuple[float, float, float, float]],
    tandem_boxes: List[Tuple[float, float, float, float]],
    tridem_boxes: List[Tuple[float, float, float, float]],
) -> Tuple[List[Tuple[float, float, float, float]], int, Dict[str, int]]:
    """Return non-double-counted axle boxes and exact deduplicated station count.

    Rule:
    1. Keep every individual `Axle` box (deduping near-identical overlaps).
    2. Only fall back to Tandem (=2) or Tridem (=3) count when NO constituent
       `Axle` boxes overlap >= 40% inside that group box!
    """
    dedup_axles: List[Tuple[float, float, float, float]] = []
    for box in axle_boxes:
        if any(_overlap_ratio_inner(box, prev) > 0.70 and _overlap_ratio_inner(prev, box) > 0.70 for prev in dedup_axles):
            continue
        dedup_axles.append(box)

    station_count = len(dedup_axles)
    suppressed_groups = 0
    fallback_groups = 0

    for gbox, gcount in [(b, 2) for b in tandem_boxes] + [(b, 3) for b in tridem_boxes]:
        has_constituents = any(_overlap_ratio_inner(ax, gbox) >= 0.40 for ax in dedup_axles)
        if has_constituents:
            suppressed_groups += 1
        else:
            fallback_groups += 1
            station_count += gcount

    return dedup_axles, station_count, {
        "kept_individual_axles": len(dedup_axles),
        "suppressed_group_annotations": suppressed_groups,
        "fallback_unexpanded_groups": fallback_groups,
    }


def audit_truck_zip(zip_path: str | Path) -> Dict[str, Any]:
    """Read-only audit of Truck.zip — never extracts or modifies original archive."""
    zp = Path(zip_path)
    if not zp.exists():
        raise FileNotFoundError(f"Truck.zip not found: {zp}")

    label_counts: Counter = Counter()
    shape_counts: Counter = Counter()
    axle_dist: Counter = Counter()
    suppressed_total = 0
    fallback_total = 0
    images = 0

    with zipfile.ZipFile(zp, "r") as z:
        json_names = sorted(n for n in z.namelist() if n.lower().endswith(".json"))
        for jn in json_names:
            data = json.loads(z.read(jn).decode("utf-8", errors="replace"))
            w = int(data.get("imageWidth") or 1920)
            h = int(data.get("imageHeight") or 1080)
            axles, tandems, tridems = [], [], []
            for sh in data.get("shapes", []):
                lbl = str(sh.get("label", "")).strip()
                stype = str(sh.get("shape_type", "")).lower()
                label_counts[lbl] += 1
                shape_counts[stype] += 1
                box = _shape_to_xyxy(sh, w, h)
                if box is None:
                    continue
                if lbl == "Axle":
                    axles.append(box)
                elif lbl == "Tandem":
                    tandems.append(box)
                elif lbl == "Tridem":
                    tridems.append(box)
            _, st_cnt, info = deduplicate_axle_annotations(axles, tandems, tridems)
            axle_dist[str(st_cnt)] += 1
            suppressed_total += info["suppressed_group_annotations"]
            fallback_total += info["fallback_unexpanded_groups"]
            images += 1

    return {
        "archive_path": str(zp),
        "total_annotated_images": images,
        "raw_label_counts": dict(label_counts),
        "raw_shape_counts": dict(shape_counts),
        "deduplicated_axle_count_distribution": dict(sorted(axle_dist.items(), key=lambda kv: int(kv[0]))),
        "suppressed_group_overlaps": suppressed_total,
        "fallback_unexpanded_groups": fallback_total,
        "license_note": "Verify original Truck Image Dataset license terms before commercial deployment.",
    }


def export_truck_zip_to_yolo_dataset(
    zip_path: str | Path,
    out_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract Truck.zip into a clean grouped train/val/test YOLO axle-detection dataset."""
    zp = Path(zip_path)
    out = Path(out_dir)
    for sp in ("train", "val", "test"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zp, "r") as z:
        names = set(z.namelist())
        json_names = sorted(n for n in names if n.lower().endswith(".json"))
        # Group by timestamp prefix before '_color' so same recording stays in one split
        groups: Dict[str, List[str]] = {}
        for jn in json_names:
            key = jn.split("_color")[0].split("-")[0]
            groups.setdefault(key, []).append(jn)

        gkeys = sorted(groups.keys())
        random.Random(seed).shuffle(gkeys)
        n_total = len(json_names)
        split_map: Dict[str, str] = {}
        c_tr, c_va = 0, 0
        for gk in gkeys:
            items = groups[gk]
            if c_tr < n_total * train_ratio:
                sp = "train"
                c_tr += len(items)
            elif c_va < n_total * val_ratio:
                sp = "val"
                c_va += len(items)
            else:
                sp = "test"
            for it in items:
                split_map[it] = sp

        counts = {"train": 0, "val": 0, "test": 0}
        total_axles = 0
        for jn in json_names:
            sp = split_map[jn]
            data = json.loads(z.read(jn).decode("utf-8", errors="replace"))
            img_name = Path(jn).with_suffix(".jpg").name
            if img_name not in names:
                continue
            w = int(data.get("imageWidth") or 1920)
            h = int(data.get("imageHeight") or 1080)
            axles, tandems, tridems = [], [], []
            for sh in data.get("shapes", []):
                lbl = str(sh.get("label", "")).strip()
                box = _shape_to_xyxy(sh, w, h)
                if box is None:
                    continue
                if lbl == "Axle":
                    axles.append(box)
                elif lbl == "Tandem":
                    tandems.append(box)
                elif lbl == "Tridem":
                    tridems.append(box)

            clean_axles, _, _ = deduplicate_axle_annotations(axles, tandems, tridems)
            total_axles += len(clean_axles)

            (out / "images" / sp / img_name).write_bytes(z.read(img_name))
            lines = []
            for x1, y1, x2, y2 in clean_axles:
                xc = (x1 + x2) * 0.5 / w
                yc = (y1 + y2) * 0.5 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (out / "labels" / sp / f"{Path(img_name).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            counts[sp] += 1

    yaml_txt = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: axle\n"
    )
    (out / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    return {"output_dir": str(out), "splits": counts, "total_deduplicated_axle_boxes": total_axles}
