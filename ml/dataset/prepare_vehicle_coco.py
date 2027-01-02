"""Build the vehicle-detector dataset from the UVH-26 subset (CC BY 4.0).

train = official train images; valid (500) and test (1,000) come only from the
official validation images, which the current production detector never saw.
Images are hard-linked, so no extra disk space is used.
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "uvh26"
OUT = ROOT / "data" / os.environ.get("VEH_DATA", "vehicle_coco")  # valid/test are the same images in every version
N_VALID = 500


def write(split: str, src: Path, coco: dict, ids: set[int], cats: dict[int, int], names: list[str]) -> None:
    d = OUT / split
    d.mkdir(parents=True, exist_ok=True)
    images, anns, seen, bad = [], [], Counter(), 0
    size = {}
    for im in coco["images"]:
        if im["id"] in ids:
            dst = d / im["file_name"]
            if not dst.exists():
                os.link(src / im["file_name"], dst)
            images.append({k: im[k] for k in ("id", "file_name", "width", "height")})
            size[im["id"]] = (im["width"], im["height"])
    for a in coco["annotations"]:
        if a["image_id"] not in size:
            continue
        w, h = size[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)
        if x2 - x1 < 2 or y2 - y1 < 2:
            bad += 1
            continue
        c = cats[a["category_id"]]
        seen[names[c - 1]] += 1
        anns.append({"id": len(anns) + 1, "image_id": a["image_id"], "category_id": c, "iscrowd": 0,
                     "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
    out = {"info": coco["info"], "images": images, "annotations": anns,
           "categories": [{"id": i + 1, "name": n, "supercategory": "vehicle"} for i, n in enumerate(names)]}
    (d / "_annotations.coco.json").write_text(json.dumps(out), encoding="utf-8")
    print(split, len(images), "images", len(anns), "boxes", bad, "invalid dropped", dict(seen), flush=True)


def main() -> None:
    tr = json.loads((RAW / "UVH-26-Train" / "subset.coco.json").read_text(encoding="utf-8"))
    va = json.loads((RAW / "UVH-26-Val" / "subset.coco.json").read_text(encoding="utf-8"))
    ordered = sorted(tr["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in ordered]
    assert [c["name"] for c in sorted(va["categories"], key=lambda c: c["id"])] == names
    cats = {c["id"]: i + 1 for i, c in enumerate(ordered)}
    ids = sorted(i["id"] for i in va["images"])
    random.Random(42).shuffle(ids)
    write("train", RAW / "UVH-26-Train" / "images", tr, {i["id"] for i in tr["images"]}, cats, names)
    write("valid", RAW / "UVH-26-Val" / "images", va, set(ids[:N_VALID]), cats, names)
    write("test", RAW / "UVH-26-Val" / "images", va, set(ids[N_VALID:]), cats, names)
    (OUT / "classes.json").write_text(json.dumps(names, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
