"""Build data/type_crops (vehicle-type classifier set) from real UVH-26 CCTV boxes.

Common types come from UVH-26 labels; tractor / trailer / Others come from the visually sorted
crops in data/processed. UVH "Others" boxes that nobody sorted are left out, not guessed.
Each crop keeps a margin round the box so training can jitter it like a real detector does.
Rare-type images from the official UVH Val split are all test; no image is in two splits.

    python -m ml.dataset.prepare_type_crops
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random

import cv2

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT, PROC = ROOT / "data/vehicle_coco", ROOT / "data/type_crops", ROOT / "data/processed"
MARGIN, MIN_SIDE = 0.15, 32
CAP = {"train": 2500, "valid": 400, "test": 10**9}
TYPE = {**dict.fromkeys(["Hatchback", "Sedan", "SUV", "MUV", "Van"], "car_jeep_van"),
        "Two-wheeler": "two_wheeler", "Three-wheeler": "three_wheeler", "Mini-bus": "minibus",
        "Tempo-traveller": "minibus", "Bus": "bus", "Bicycle": "cycle", "LCV": "lcv_or_pickup", "Truck": "truck"}
RARE = {"Tractor": "tractor", "Tractor Trailor": "tractor_trailer", "Others (Pls. Specify)": "others",
        "LCV": "lcv_or_pickup", "3 Axle Truck": "truck"}
CLASSES = ["car_jeep_van", "two_wheeler", "three_wheeler", "minibus", "bus", "cycle",
           "lcv_or_pickup", "truck", "tractor", "tractor_trailer", "others"]


def rare_rows() -> list[dict]:
    rows = []
    for folder in ("tractor_uvh26", "others_uvh26"):
        for r in csv.DictReader((PROC / folder / "labels.csv").open(encoding="utf-8")):
            r["group"] = f"{folder}_{r.get('same_vehicle_group') or r['source_image']}"
            rows.append(r)
    return rows


def main() -> None:
    rng = random.Random(42)
    rare = rare_rows()
    val_groups = {r["group"] for r in rare if r["source_split"] == "Val"}
    by_type = defaultdict(set)
    for r in rare:
        if r["source_split"] == "Train" and r["group"] not in val_groups:
            by_type[RARE[r["label"]]].add(r["group"])
    valid_groups = set()
    for t in ("tractor", "tractor_trailer", "others"):
        g = sorted(by_type[t]); rng.shuffle(g); valid_groups |= set(g[:max(2, round(len(g) * 0.15))])

    items, rare_split = [], {}
    for r in rare:
        if r["source_split"] == "Val":
            s = "test"
        elif r["group"] in val_groups:
            continue  # same vehicle is in test
        else:
            s = "valid" if r["group"] in valid_groups else "train"
        key = (r["source_split"], r["source_image"])
        if rare_split.setdefault(key, s) != s:
            continue
        items.append((s, RARE[r["label"]], key, [float(r[k]) for k in "xywh"]))

    pool = defaultdict(list)
    for split in ("train", "valid", "test"):
        d = json.loads((SRC / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in d["categories"]}
        files = {i["id"]: i["file_name"] for i in d["images"]}
        origin = "Train" if split == "train" else "Val"
        for a in d["annotations"]:
            t, key = TYPE.get(names[a["category_id"]]), (origin, files[a["image_id"]])
            if t and min(a["bbox"][2:]) >= MIN_SIDE and rare_split.get(key, split) == split:
                pool[split, t].append((split, t, key, a["bbox"]))
    for (split, _), v in sorted(pool.items()):
        rng.shuffle(v); items += v[:CAP[split]]

    # where each source image lives on disk
    paths = {}
    for split in ("train", "valid", "test"):
        for p in (SRC / split).glob("*.jpg"):
            paths["Train" if split == "train" else "Val", p.name] = p
    per_image = defaultdict(list)
    for n, it in enumerate(items):
        per_image[it[2]].append((n, it))
    for s in ("train", "valid", "test"):
        for c in CLASSES:
            (OUT / s / c).mkdir(parents=True, exist_ok=True)

    def cut(job):
        key, boxes = job
        if key not in paths:
            return [("missing", key)]
        img, rows = cv2.imread(str(paths[key])), []
        H, W = img.shape[:2]
        for n, (s, t, _, (x, y, w, h)) in boxes:
            x1, y1 = max(0, int(x - w * MARGIN)), max(0, int(y - h * MARGIN))
            x2, y2 = min(W, int(x + w * (1 + MARGIN)) + 1), min(H, int(y + h * (1 + MARGIN)) + 1)
            crop, k = img[y1:y2, x1:x2], 384 / max(x2 - x1, y2 - y1)
            k = min(k, 1.0)
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
            rel = f"{s}/{t}/{key[0].lower()}_{Path(key[1]).stem}_{n}.jpg"
            cv2.imwrite(str(OUT / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append([rel, s, t, "/".join(key), *(round(max(0.0, v) * k, 1) for v in (x - x1, y - y1)),
                         round(w * k, 1), round(h * k, 1)])
        return rows

    with ThreadPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(cut, per_image.items()) for r in rs]
    missing = [r for r in rows if r[0] == "missing"]
    rows = [r for r in rows if r[0] != "missing"]
    with (OUT / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["crop", "split", "type", "source", "bx", "by", "bw", "bh"]); w.writerows(rows)
    (OUT / "classes.json").write_text(json.dumps(CLASSES, indent=1))
    srcs = defaultdict(set)
    for r in rows:
        srcs[r[3]].add(r[1])
    n = Counter((r[1], r[2]) for r in rows)
    print(f"{'type':<17}{'train':>7}{'valid':>7}{'test':>7}")
    for c in CLASSES:
        print(f"{c:<17}" + "".join(f"{n[s, c]:>7}" for s in ("train", "valid", "test")))
    print("images in two splits:", sum(len(v) > 1 for v in srcs.values()), "| source image not found:", len(missing))


if __name__ == "__main__":
    main()
