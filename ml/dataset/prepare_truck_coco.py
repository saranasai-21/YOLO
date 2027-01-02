"""Convert LabelMe Downloads/Truck folder (read-only) to leak-free COCO format for RF-DETR training.

Groups consecutive frames by recording prefix (36 unique groups in Truck/) so
near-identical video frames never leak between train / valid / test splits.
Uses deduplicate_axle_annotations() so Tandem/Tridem group boxes are NEVER
double-counted alongside their constituent Axle boxes.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import shutil
from typing import Any, Dict, List

from ml.dataset.truck_zip_converter import _shape_to_xyxy, deduplicate_axle_annotations


ROOT = Path(__file__).resolve().parents[2]


def prepare_truck_coco_dataset(
    source_dir: str | Path = ROOT / "data" / "raw" / "zenodo_trucks" / "real",
    output_dir: str | Path = ROOT / "data" / "truck_axle_coco",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    src = Path(source_dir)
    out = Path(output_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source Truck folder not found: {src}")

    json_files = sorted(src.glob("*.json"))
    groups: Dict[str, List[Path]] = {}
    for jf in json_files:
        # Group consecutive frames from same clip (e.g., 'GOPR6698', '20170911155030')
        gkey = jf.stem.split("_color")[0].split("-")[0]
        groups.setdefault(gkey, []).append(jf)

    gkeys = sorted(groups.keys())
    random.Random(seed).shuffle(gkeys)

    total_imgs = len(json_files)
    split_for_file: Dict[Path, str] = {}
    split_groups: Dict[str, List[str]] = {"train": [], "valid": [], "test": []}
    c_tr, c_va = 0, 0
    for gk in gkeys:
        items = groups[gk]
        if c_tr < total_imgs * train_ratio:
            sp = "train"
            c_tr += len(items)
        elif c_va < total_imgs * val_ratio:
            sp = "valid"
            c_va += len(items)
        else:
            sp = "test"
        split_groups[sp].append(gk)
        for it in items:
            split_for_file[it] = sp

    coco: Dict[str, Dict[str, Any]] = {}
    for sp in ("train", "valid", "test"):
        (out / sp).mkdir(parents=True, exist_ok=True)
        coco[sp] = {
            "info": {"description": "Truck Axle Detection (deduplicated LabelMe, grouped clip split)"},
            "licenses": [{"id": 1, "name": "CC BY 4.0 - Marcomini & Cunha, doi:10.5281/zenodo.17128113"}],
            "categories": [{"id": 1, "name": "axle", "supercategory": "wheel_assembly"}],
            "images": [],
            "annotations": [],
        }

    ann_id = 1
    img_id = 1
    split_stats: Dict[str, Dict[str, Any]] = {
        sp: {"images": 0, "axle_boxes": 0, "suppressed_groups": 0, "fallback_groups": 0, "axle_count_dist": Counter()}
        for sp in ("train", "valid", "test")
    }
    skipped_missing_img = 0

    for jf in json_files:
        sp = split_for_file[jf]
        img_path = jf.with_suffix(".jpg")
        if not img_path.exists():
            skipped_missing_img += 1
            continue

        data = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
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

        clean_axles, station_count, info = deduplicate_axle_annotations(axles, tandems, tridems)

        dest_img = out / sp / img_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        coco[sp]["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        for x1, y1, x2, y2 in clean_axles:
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            coco[sp]["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1

        st = split_stats[sp]
        st["images"] += 1
        st["axle_boxes"] += len(clean_axles)
        st["suppressed_groups"] += info["suppressed_group_annotations"]
        st["fallback_groups"] += info["fallback_unexpanded_groups"]
        st["axle_count_dist"][str(station_count)] += 1
        img_id += 1

    summary: Dict[str, Any] = {
        "source_dir": str(src),
        "output_dir": str(out),
        "unique_recording_groups": len(gkeys),
        "skipped_missing_images": skipped_missing_img,
        "splits": {},
    }
    for sp in ("train", "valid", "test"):
        ann_path = out / sp / "_annotations.coco.json"
        ann_path.write_text(json.dumps(coco[sp]), encoding="utf-8")
        st = split_stats[sp]
        summary["splits"][sp] = {
            "groups": len(split_groups[sp]),
            "images": st["images"],
            "axle_boxes": st["axle_boxes"],
            "suppressed_group_overlaps": st["suppressed_groups"],
            "fallback_unexpanded_groups": st["fallback_groups"],
            "axle_count_dist": dict(sorted(st["axle_count_dist"].items(), key=lambda kv: int(kv[0]))),
        }

    (out / "split_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(prepare_truck_coco_dataset(), indent=2))
