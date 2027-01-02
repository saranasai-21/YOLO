"""Type accuracy on the app detector's own boxes: detector label vs new classifier.

Override rule (which detector labels, what confidence) is chosen on valid, reported on test.
Also writes contact sheets of the user's camera frames for a visual check.

    python -m ml.evaluation.compare_types
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import os

import cv2
import numpy as np
import torch

from backend.commercial_classifier import _build_backbone
from backend.config_loader import load_config
from backend.detector import RTDETRv2Detector
from ml.dataset.prepare_type_crops import RARE, TYPE, rare_rows
from ml.evaluation.compare_detectors import DATA, ROOT, iou

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


TAG = "_v2" if os.getenv("TYPE_VERSION") == "2" else ""
NOT_GENERAL = {"tata_magic", "not_vehicle"}  # have their own stricter rules in backend/type_decision.py


class Net:
    def __init__(self):
        ck = torch.load(ROOT / f"models/vehicle_type_classifier{TAG}.pt", map_location="cuda", weights_only=False)
        self.names, self.size = ck["class_names"], ck["imgsz"]
        self.m = _build_backbone(ck["backbone"], len(self.names)); self.m.load_state_dict(ck["model_state_dict"])
        self.m.cuda().eval()

    def __call__(self, img, boxes):
        xs = []
        for b in boxes:
            x1, y1, x2, y2 = (max(0, int(round(float(v)))) for v in b)
            c = cv2.cvtColor(img[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)], cv2.COLOR_BGR2RGB)
            xs.append((cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - MEAN) / STD)
        if not xs:
            return [], []
        with torch.no_grad(), torch.autocast("cuda"):
            p = self.m(torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).cuda()).float().softmax(1)
        s, i = p.max(1)
        return [self.names[k] for k in i.tolist()], s.tolist()


def collect(det, net, split):
    d = json.loads((DATA / split / "_annotations.coco.json").read_text(encoding="utf-8"))
    names, rare, anns = {c["id"]: c["name"] for c in d["categories"]}, defaultdict(list), defaultdict(list)
    for r in rare_rows():
        if r["source_split"] == "Val":
            rare[r["source_image"]].append(([float(r[k]) for k in "xywh"], RARE[r["label"]]))
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    out = []  # truth, detector type, classifier type, classifier confidence
    for im in d["images"]:
        g = []
        for a in anns[im["id"]]:
            t = TYPE.get(names[a["category_id"]])
            t = next((rt for rb, rt in rare[im["file_name"]] if np.allclose(rb, a["bbox"], atol=1.5)), t)
            g.append((a["bbox"], t))
        img = cv2.imread(str(DATA / split / im["file_name"])); r = det.detect(img)
        if not g or not len(r.xyxy):
            continue
        lab, conf = net(img, r.xyxy)
        gb = np.array([[x, y, x + w, y + h] for (x, y, w, h), _ in g]); m, used = iou(r.xyxy, gb), set()
        for k in np.argsort(-r.scores):
            j = next((j for j in np.argsort(-m[k]) if m[k, j] >= 0.5 and j not in used), None)
            if j is not None:
                used.add(j)
                if g[j][1]:
                    out.append((g[j][1], TYPE.get(r.class_names[k], "others"), lab[k], conf[k]))
    return out


def rule(rows, trig, thr):
    return [(t, c if d in trig and p >= thr and c not in NOT_GENERAL else d) for t, d, c, p in rows]


def summary(pairs):
    n, ok, pred = Counter(t for t, _ in pairs), Counter(t for t, p in pairs if t == p), Counter(p for _, p in pairs)
    return {"accuracy": sum(ok.values()) / len(pairs), "mean_recall": float(np.mean([ok[c] / n[c] for c in n])),
            "recall": {c: f"{ok[c]}/{n[c]} {ok[c] / n[c]:.1%}" for c in n},
            "precision": {c: f"{ok[c] / pred[c]:.1%}" for c in pred}}


def cameras(det, net):
    for cam in sorted((ROOT / "data/interim/my_cctv_frames").iterdir()):
        files = sorted(cam.glob("*.jpg")) if cam.is_dir() else []
        tiles, n = [], Counter()
        for f in files[::2]:
            img = cv2.imread(str(f)); r = det.detect(img)
            keep = [i for i, b in enumerate(r.xyxy) if min(b[2] - b[0], b[3] - b[1]) >= 60]
            lab, conf = net(img, r.xyxy[keep])
            for i, l, c in zip(keep, lab, conf):
                old = TYPE.get(r.class_names[i], "others"); n[f"{old}->{l}"] += 1
                x1, y1, x2, y2 = r.xyxy[i].astype(int).clip(0)
                t = cv2.resize(img[y1:y2, x1:x2], (200, 150))
                t = cv2.copyMakeBorder(t, 0, 34, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 90) if old != l else (40, 40, 40))
                cv2.putText(t, f"app {old}", (4, 164), 0, 0.42, (255, 255, 255), 1)
                cv2.putText(t, f"new {l} {c:.2f}", (4, 180), 0, 0.42, (255, 255, 255), 1)
                tiles.append((old == l, t))
        print(cam.name, "nearby boxes", len(tiles), n.most_common(25))
        tiles.sort(key=lambda x: x[0]); tiles = [t for _, t in tiles][:48]
        if tiles:
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
            p = ROOT / f"data/interim/type_check_{cam.name}.jpg"
            cv2.imwrite(str(p), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))


def main():
    det, net = RTDETRv2Detector(load_config(ROOT / "config.yaml")), Net()
    va = collect(det, net, "valid")
    allc = set(net.names)
    trigs = {"all": allc, "heavy+others": {"minibus", "bus", "lcv_or_pickup", "truck", "others"},
             "lcv+truck+others": {"lcv_or_pickup", "truck", "others"}, "others": {"others"}}
    best = max(((k, t) for k in trigs for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)),
               key=lambda kt: summary(rule(va, trigs[kt[0]], kt[1]))["accuracy"])
    for k in trigs:
        print("valid", k, [round(summary(rule(va, trigs[k], t))["accuracy"], 4) for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)])
    te = collect(det, net, "test")
    res = {"rule_from_valid": best, "app_now": summary([(t, d) for t, d, _, _ in te]),
           "classifier_only": summary(rule(te, allc, 0)), "best_rule": summary(rule(te, trigs[best[0]], best[1]))}
    (ROOT / f"models/type_comparison{TAG}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    if not TAG:
        cameras(det, net)


if __name__ == "__main__":
    main()
