"""Where do detector scores get lost? Per-class AP, recall by size, merged types. Valid split only.

    python -m ml.evaluation.diagnose_detectors
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
from collections import Counter

import numpy as np
from pycocotools.cocoeval import COCOeval

from ml.evaluation import compare_detectors as C

# Report groups: the four car body types share one column in the ATCC sheet.
GROUP = {1: 1, 2: 1, 3: 1, 4: 1, 13: 1, 10: 10, 11: 10}


def per_class(gt, dets):
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(dets), "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
    p = e.eval["precision"][:, :, :, 0, 2]  # IoU, recall, class
    ap = lambda a: float(a[a > -1].mean()) if (a > -1).any() else float("nan")
    return {c: (ap(p[:, :, i]), ap(p[0, :, i])) for i, c in enumerate(e.params.catIds)}, e.stats


def merged(gt, dets):
    g = copy.deepcopy(gt)
    for a in g.dataset["annotations"]:
        a["category_id"] = GROUP.get(a["category_id"], a["category_id"])
    keep = {a["category_id"] for a in g.dataset["annotations"]}
    g.dataset["categories"] = [c for c in g.dataset["categories"] if c["id"] in keep]
    with contextlib.redirect_stdout(io.StringIO()):
        g.createIndex()
    d = [{**x, "category_id": GROUP.get(x["category_id"], x["category_id"])} for x in dets]
    return C.coco_map(g, [{k: x[k] for k in ("image_id", "category_id", "score", "bbox")} for x in d])


def matches(gt, dets, thr):
    """Found share by box height (px, original image) and the most common type mix-ups, IoU 0.5."""
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    by = {}
    for d in dets:
        if d["score"] >= thr:
            by.setdefault(d["image_id"], []).append(d)
    found, total, mix = Counter(), Counter(), Counter()
    xy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    for i in gt.getImgIds():
        g = gt.loadAnns(gt.getAnnIds(imgIds=i))
        p = sorted(by.get(i, []), key=lambda d: -d["score"])
        used = set()
        if g and p:
            m = C.iou(np.array([xy(d["bbox"]) for d in p]), np.array([xy(a["bbox"]) for a in g]))
            for k in range(len(p)):
                j = next((j for j in np.argsort(-m[k]) if m[k, j] >= 0.5 and j not in used), None)
                if j is not None:
                    used.add(j)
                    a, b = names[g[j]["category_id"]], names[p[k]["category_id"]]
                    if a != b:
                        mix[f"{a} -> {b}"] += 1
        for j, a in enumerate(g):
            h = a["bbox"][3]
            s = "<40px" if h < 40 else "40-80px" if h < 80 else "80-160px" if h < 160 else ">160px"
            total[s] += 1
            found[s] += j in used
    return {s: (found[s], total[s]) for s in ("<40px", "40-80px", "80-160px", ">160px")}, mix.most_common(8)


def main():
    res = {}
    for name, load, thr in (("current", C.load_old, 0.35), ("new", lambda: C.load_new(1), float(os.environ.get("NEW_THR", "0.45")))):
        gt, dets, _ = C.predict(load(), "valid")
        pc, st = per_class(gt, dets)
        res[name] = pc
        print(f"\n== {name}: mAP50-95 {st[0]:.3f} mAP50 {st[1]:.3f} | merged report types: "
              "mAP50-95 %.3f mAP50 %.3f" % merged(gt, dets))
        size, mix = matches(gt, dets, thr)
        print("found by height:", {k: f"{f}/{t} = {f / max(t, 1):.1%}" for k, (f, t) in size.items()})
        print("type mix-ups:", mix)
    n = Counter(a["category_id"] for a in gt.dataset["annotations"])
    train = __import__("json").loads((C.DATA / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    nt = Counter(a["category_id"] for a in train["annotations"])
    print(f"\n{'type':<16}{'train':>7}{'valid':>7}{'cur AP50':>10}{'new AP50':>10}{'cur AP':>8}{'new AP':>8}")
    for c in gt.dataset["categories"]:
        o, w = res["current"][c["id"]], res["new"][c["id"]]
        print(f"{c['name']:<16}{nt[c['id']]:>7}{n[c['id']]:>7}{o[1]:>10.3f}{w[1]:>10.3f}{o[0]:>8.3f}{w[0]:>8.3f}")


if __name__ == "__main__":
    main()
