"""Phase 3: train the vehicle-type classifier (ConvNeXt-Tiny, BSD-3 torchvision) on data/type_crops.

Output models/vehicle_type_classifier.pt loads in backend/commercial_classifier.py unchanged.
Thresholds and the best round use valid only; test is scored once at the end.
Env: TYPE_EPOCHS (12), TYPE_BATCH_SIZE (48). Resumes from models/vehicle_type_run/last.pt.
"""
from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.models as tvm
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[2]
V2 = os.getenv("TYPE_VERSION") == "2"  # 2 = adds the user's cameras, Tata Magic and not_vehicle; starts from version 1
TAG = "_v2" if V2 else ""
DATA, RUN = ROOT / f"data/type_crops{TAG}", ROOT / f"models/vehicle_type{TAG}_run"
V1_BEST = ROOT / "models/vehicle_type_classifier.pt"
BEST = ROOT / f"models/vehicle_type_classifier{TAG}.pt"
OWN_WEIGHT = 3.0
EPOCHS, BS, SIZE = int(os.getenv("TYPE_EPOCHS", 8 if V2 else 12)), int(os.getenv("TYPE_BATCH_SIZE", 48)), 224
RARE = {"tractor", "tractor_trailer", "others"}
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class Crops(Dataset):
    def __init__(self, split: str, classes: list[str], train: bool) -> None:
        rows = [r for r in csv.DictReader((DATA / "crops.csv").open(encoding="utf-8")) if r["split"] == split]
        self.items = [(r["crop"], classes.index(r["type"]), *(float(r[k]) for k in ("bx", "by", "bw", "bh"))) for r in rows]
        self.own = [r.get("own") == "1" for r in rows]
        self.train = train
        self.aug = T.Compose([T.RandomHorizontalFlip(), T.ColorJitter(0.35, 0.35, 0.3, 0.04), T.RandomGrayscale(0.1),
                              T.RandomApply([T.GaussianBlur(5, (0.3, 1.8))], 0.2)])
        self.out = T.Compose([T.ToTensor(), NORM])
        self.erase = T.RandomErasing(0.2, scale=(0.02, 0.15))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        rel, y, x, t, w, h = self.items[i]
        im = Image.open(DATA / rel).convert("RGB")
        j = [random.uniform(-0.1, 0.1) for _ in range(4)] if self.train else [0] * 4
        box = (max(0, x + j[0] * w), max(0, t + j[1] * h),
               min(im.width, x + w + j[2] * w), min(im.height, t + h + j[3] * h))
        im = im.crop(tuple(int(round(v)) for v in box))
        if self.train and random.random() < 0.25:  # look like a distant vehicle
            k = random.uniform(32, 90) / max(im.size)
            if k < 1:
                im = im.resize((max(8, int(im.width * k)), max(8, int(im.height * k))), Image.BILINEAR)
        im = im.resize((SIZE, SIZE), Image.BILINEAR)  # same squash as the app
        out = self.out(self.aug(im) if self.train else im)
        return (self.erase(out) if self.train else out), y


def score(model, loader, n: int) -> np.ndarray:
    model.eval(); cm = np.zeros((n, n), int)
    with torch.no_grad(), torch.autocast("cuda"):
        for x, y in loader:
            p = model(x.cuda(non_blocking=True)).argmax(1).cpu().numpy()
            np.add.at(cm, (y.numpy(), p), 1)
    return cm


def report(cm: np.ndarray, classes: list[str]) -> dict:
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1); pre = cm.diagonal() / np.maximum(cm.sum(0), 1)
    common = [i for i, c in enumerate(classes) if c not in RARE and cm[i].sum() > 0]
    return {"accuracy": float(cm.trace() / cm.sum()), "common_recall": float(rec[common].mean()),
            "all_recall": float(rec.mean()),
            "per_class": {c: {"images": int(cm[i].sum()), "recall": float(rec[i]), "precision": float(pre[i])}
                          for i, c in enumerate(classes)}}


def main() -> None:
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.backends.cudnn.benchmark = True
    RUN.mkdir(parents=True, exist_ok=True)
    classes = json.loads((DATA / "classes.json").read_text()); n = len(classes)
    tr, va, te = Crops("train", classes, True), Crops("valid", classes, False), Crops("test", classes, False)
    count = np.bincount([i[1] for i in tr.items], minlength=n)
    sampler = WeightedRandomSampler([count[i[1]] ** -0.5 * (OWN_WEIGHT if o else 1.0) for i, o in zip(tr.items, tr.own)], len(tr))
    tl = DataLoader(tr, BS, sampler=sampler, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)
    vl = DataLoader(va, 96, num_workers=2, pin_memory=True, persistent_workers=True)

    model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT, stochastic_depth_prob=0.2)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, n)
    if V2:
        old = torch.load(V1_BEST, map_location="cpu", weights_only=False)
        sd, k = old["model_state_dict"], len(old["class_names"])
        assert old["class_names"] == classes[:k]
        for name in ("classifier.2.weight", "classifier.2.bias"):
            full = model.state_dict()[name].clone(); full[:k] = sd[name]; sd[name] = full
        model.load_state_dict(sd)
    model.cuda(); ema = copy.deepcopy(model).requires_grad_(False)
    head = list(model.classifier.parameters()); ids = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in ids], "lr": 1e-4},
                             {"params": head, "lr": 1e-3}], weight_decay=0.05)
    steps = len(tl) * EPOCHS
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 1e-3], total_steps=steps, pct_start=0.08)
    scaler, loss_fn = torch.amp.GradScaler("cuda"), nn.CrossEntropyLoss(label_smoothing=0.05)
    start, best, it, log = 0, -1.0, 0, RUN / "metrics.csv"
    last = RUN / "last.pt"
    if last.exists():
        s = torch.load(last, map_location="cuda", weights_only=False)
        for o, k in ((model, "model"), (ema, "ema"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            o.load_state_dict(s[k])
        start, best, it = s["epoch"] + 1, s["best"], s["it"]
        print(f"Resuming at round {start + 1}", flush=True)
    else:
        log.write_text("epoch,loss,accuracy,common_recall,all_recall,minutes\n")
    print(f"{len(tr)} train / {len(va)} valid / {len(te)} test crops, {len(tl)} steps a round", flush=True)

    for ep in range(start, EPOCHS):
        model.train(); t0, total = time.time(), 0.0
        for k, (x, y) in enumerate(tl):
            with torch.autocast("cuda"):
                loss = loss_fn(model(x.cuda(non_blocking=True)), y.cuda(non_blocking=True))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); it += 1; total += loss.item()
            d = min(0.999, (1 + it) / (10 + it))
            with torch.no_grad():
                for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
                    a.lerp_(b, 1 - d) if a.dtype.is_floating_point else a.copy_(b)
            if (k + 1) % 50 == 0:
                print(f"round {ep + 1}/{EPOCHS} step {k + 1}/{len(tl)} loss {total / (k + 1):.3f} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        r = report(score(ema, vl, n), classes)
        with log.open("a") as f:
            f.write(f"{ep},{total / len(tl):.4f},{r['accuracy']:.4f},{r['common_recall']:.4f},"
                    f"{r['all_recall']:.4f},{(time.time() - t0) / 60:.2f}\n")
        print(f"== round {ep + 1}: accuracy {r['accuracy']:.3f} common types {r['common_recall']:.3f}", flush=True)
        if r["common_recall"] > best:
            best = r["common_recall"]
            torch.save({"backbone": "convnext_tiny", "imgsz": SIZE, "class_names": classes,
                        "model_state_dict": ema.state_dict(), "round": ep + 1, "data": "UVH-26 (CC BY 4.0)"}, BEST)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "best": best,
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "it": it}, last)

    ck = torch.load(BEST, map_location="cuda", weights_only=False); ema.load_state_dict(ck["model_state_dict"])
    cm_v = score(ema, vl, n)
    cm_t = score(ema, DataLoader(te, 96, num_workers=2, pin_memory=True), n)
    out = {"best_round": ck["round"], "classes": classes, "valid": report(cm_v, classes), "test": report(cm_t, classes),
           "test_confusion": cm_t.tolist(), "train_counts": dict(zip(classes, count.tolist()))}
    if V2:
        own = Crops("owntest", classes, False)
        cm_o = score(ema, DataLoader(own, 96, num_workers=2, pin_memory=True), n)
        out["own_cameras"], out["own_confusion"] = report(cm_o, classes), cm_o.tolist()
        print("OWN CAMERAS", json.dumps(out["own_cameras"], indent=1))
    (ROOT / f"models/vehicle_type{TAG}_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["test"], indent=1)); print("Saved", BEST.relative_to(ROOT), flush=True)
    last.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
