"""Two-phase 21-class vehicle classifier trainer (BSD-3-Clause backbones).

Upgraded anti-overfitting recipe:
- Stronger pretrained backbone (`convnext_tiny`, `efficientnet_v2_s`, `resnet50`, or `resnet18`)
- Higher resolution (`imgsz=288` default for clearer truck/axle details)
- Stage 1 warmup (freeze backbone, train head only) -> Stage 2 unfreeze with differential LR
- RandAugment + RandomResizedCrop + RandomErasing + Mixup (alpha=0.2) + label smoothing 0.10
- CUDA mixed precision (AMP fp16) for speed & low VRAM on RTX 3050 4 GB
- 2-view Test-Time Augmentation (original + horizontal flip) on val & held-out test set
- Only replaces existing active weights if new held-out test accuracy beats previous best!

Live monitoring:
- Streams current phase, training script file, **exact current image file being trained**,
  epoch, loss, val accuracy, ETA, and logs to `models/training_live_status.json`
  for the web UI (`GET /api/training-status`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def dhash(pil_img: Image.Image, hash_size: int = 8) -> np.ndarray:
    g = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


class FolderDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, int, str]], transform) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, y, rel = self.items[idx]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return self.transform(rgb), y, rel


class LiveStatusWriter:
    def __init__(self, status_path: Path, meta: Dict[str, Any]) -> None:
        self.path = status_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state: Dict[str, Any] = {
            "status": "running",
            "phase": "Validating Dataset",
            "script_file": str(Path(__file__).resolve()),
            "current_file": "-",
            "hyperparameters": meta,
            "progress": 0.0,
            "epoch": 0,
            "total_epochs": 0,
            "train_loss": None,
            "val_acc": None,
            "best_val_acc": None,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "eta_sec": None,
            "history": [],
            "full_fit_history": [],
            "logs": [],
            "test_metrics": None,
        }
        self._flush()

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self.state["logs"].append(line)
        if len(self.state["logs"]) > 220:
            self.state["logs"] = self.state["logs"][-220:]
        self.state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._flush()

    def update(self, **kwargs: Any) -> None:
        self.state.update(kwargs)
        self.state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._flush()

    def _flush(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(self.path)


def compute_grouped_splits(
    records: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int, str]], List[Tuple[Path, int, str]], List[Tuple[Path, int, str]], int]:
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = np.stack([r["dhash"] for r in records], axis=0)
    near_pairs = 0
    for i in range(n):
        dists = np.sum(hashes[i + 1:] != hashes[i], axis=1)
        for j_off in np.where(dists <= 4)[0]:
            near_pairs += 1
            union(i, i + 1 + int(j_off))

    groups_by_cls: Dict[int, List[List[Tuple[Path, int, str]]]] = defaultdict(list)
    bucket: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(records):
        bucket[find(i)].append(r)

    for grp in bucket.values():
        dom_cls = Counter(g["class_idx"] for g in grp).most_common(1)[0][0]
        groups_by_cls[dom_cls].append([(g["path"], g["class_idx"], g["rel"]) for g in grp])

    rng = random.Random(seed)
    train_items, val_items, test_items = [], [], []
    for c_idx in sorted(groups_by_cls.keys()):
        grps = groups_by_cls[c_idx]
        rng.shuffle(grps)
        total_c = sum(len(g) for g in grps)
        t_target = max(1, int(round(total_c * 0.70)))
        v_target = max(1, int(round(total_c * 0.15)))
        c_tr, c_va, c_te = 0, 0, 0
        for g in grps:
            if c_tr < t_target:
                train_items.extend(g)
                c_tr += len(g)
            elif c_va < v_target:
                val_items.extend(g)
                c_va += len(g)
            else:
                test_items.extend(g)
                c_te += len(g)
        if c_te == 0 and len(grps) >= 3:
            test_items.append(train_items.pop())

    return train_items, val_items, test_items, near_pairs


def build_model(backbone: str, num_classes: int, dropout: float = 0.30) -> Tuple[nn.Module, List[nn.Parameter], List[nn.Parameter]]:
    name = backbone.lower()
    if name == "convnext_tiny":
        model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        head_params = list(model.classifier.parameters())
        head_ids = {id(p) for p in head_params}
        body_params = [p for p in model.parameters() if id(p) not in head_ids]
        return model, body_params, head_params
    if name == "efficientnet_v2_s":
        model = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.DEFAULT)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        head_params = list(model.classifier.parameters())
        head_ids = {id(p) for p in head_params}
        body_params = [p for p in model.parameters() if id(p) not in head_ids]
        return model, body_params, head_params
    if name == "resnet50":
        model = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        head_params = list(model.fc.parameters())
        head_ids = {id(p) for p in head_params}
        body_params = [p for p in model.parameters() if id(p) not in head_ids]
        return model, body_params, head_params
    model = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    return model, body_params, head_params


def build_plain_classifier_for_save(backbone: str, num_classes: int, state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip nn.Sequential Dropout wrapper keys (.1.weight -> .weight) so inference model loads cleanly."""
    clean = {}
    for k, v in state_dict.items():
        if backbone.lower() == "convnext_tiny":
            k = k.replace("classifier.2.1.", "classifier.2.")
        elif backbone.lower() == "efficientnet_v2_s":
            k = k.replace("classifier.1.1.", "classifier.1.")
        else:
            k = k.replace("fc.1.", "fc.")
        clean[k] = v
    return clean


def evaluate_model_tta(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    min_class_score: float = 0.50,
    use_tta: bool = True,
) -> Dict[str, Any]:
    model.eval()
    k = len(class_names)
    cm = np.zeros((k, k), dtype=np.int64)
    total, correct = 0, 0
    amp_enabled = device.type == "cuda"

    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(x)
                if use_tta:
                    logits = (logits + model(torch.flip(x, dims=[3]))) * 0.5
            preds = logits.argmax(dim=1).cpu().numpy()
            for t, p in zip(y.numpy(), preds):
                cm[int(t), int(p)] += 1
                total += 1
                if t == p:
                    correct += 1

    per_class, precs, recs, f1s, sups, flagged = {}, [], [], [], [], []
    for i, cname in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        below = f1 < min_class_score
        if below:
            flagged.append(cname)
        per_class[cname] = {
            "support": sup, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "below_threshold": below,
        }
        precs.append(prec); recs.append(rec); f1s.append(f1); sups.append(sup)

    weighted_f1 = float(np.sum(np.array(f1s) * np.array(sups)) / max(np.sum(sups), 1))
    return {
        "test_samples": total,
        "accuracy": round(correct / max(total, 1), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "weighted_f1": round(weighted_f1, 4),
        "min_class_score_threshold": min_class_score,
        "tta_enabled": use_tta,
        "flagged_classes": flagged,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_png(cm: List[List[int]], class_names: List[str], out_path: Path, title_extra: str = "") -> None:
    arr = np.array(cm, dtype=np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    short_names = [c[:18] for c in class_names]
    ax.set_xticklabels(short_names, rotation=48, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title(f"21-Class Held-Out Test Confusion Matrix {title_extra}".strip(), fontsize=12, fontweight="bold")
    thresh = arr.max() * 0.5 if arr.max() > 0 else 1
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = int(arr[i, j])
            if v > 0:
                ax.text(j, i, str(v), ha="center", va="center", color="white" if v > thresh else "black", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    if alpha <= 0 or random.random() > 0.5:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx], y, y[idx], lam


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "Dataset"))
    parser.add_argument("--backbone", default="convnext_tiny", choices=["convnext_tiny", "efficientnet_v2_s", "resnet50", "resnet18"])
    parser.add_argument("--epochs-eval", type=int, default=26)
    parser.add_argument("--freeze-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=288)
    parser.add_argument("--lr-head", type=float, default=8e-4)
    parser.add_argument("--lr-body", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--label-smoothing", type=float, default=0.10)
    parser.add_argument("--mixup-alpha", type=float, default=0.20)
    parser.add_argument("--min-class-score", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    status_path = ROOT / "models" / "training_live_status.json"
    out_weights = ROOT / "models" / "roadworks_classifier.pt"
    out_metrics = ROOT / "models" / "roadworks_classifier_metrics.json"
    out_cm_png = ROOT / "outputs" / "reports" / "dataset21_confusion_matrix.png"

    prev_test_acc = 0.0
    if out_metrics.exists():
        try:
            prev_test_acc = float(json.loads(out_metrics.read_text(encoding="utf-8")).get("test_metrics", {}).get("accuracy", 0.0))
        except Exception:
            prev_test_acc = 0.0

    hparams = {
        "backbone": args.backbone,
        "imgsz": args.imgsz,
        "batch_size": args.batch_size,
        "epochs_eval": args.epochs_eval,
        "freeze_epochs": args.freeze_epochs,
        "lr_head": args.lr_head,
        "lr_body": args.lr_body,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "mixup_alpha": args.mixup_alpha,
        "tta": True,
        "previous_test_acc": prev_test_acc,
    }
    live = LiveStatusWriter(status_path, hparams)
    ds_root = Path(args.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    live.log(f"Script: {Path(__file__).name} | Backbone: {args.backbone} | imgsz={args.imgsz} | bs={args.batch_size} | lr_body={args.lr_body} lr_head={args.lr_head} | device={device} (AMP={amp_enabled})")
    live.log(f"Previous active held-out test accuracy to beat: {prev_test_acc*100:.2f}%")

    class_dirs = sorted([d for d in ds_root.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    records: List[Dict[str, Any]] = []
    counts_per_class: Dict[str, int] = {}
    corrupt_files: List[str] = []
    md5_seen: Dict[str, str] = {}
    dups_dropped: List[Dict[str, Any]] = []

    for c_idx, cd in enumerate(class_dirs):
        c_cnt = 0
        for f in sorted(cd.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                continue
            try:
                raw = f.read_bytes()
                h = hashlib.md5(raw).hexdigest()
                with Image.open(f) as im:
                    im.verify()
                if h in md5_seen:
                    dups_dropped.append({"dropped": str(f.relative_to(ds_root)), "kept": md5_seen[h]})
                    continue
                with Image.open(f) as im:
                    dh = dhash(im.convert("RGB"))
                rel = str(f.relative_to(ds_root)).replace("\\", "/")
                md5_seen[h] = rel
                records.append({"path": f, "class_idx": c_idx, "class_name": cd.name, "dhash": dh, "rel": rel})
                c_cnt += 1
            except Exception as exc:
                corrupt_files.append(f"{f.relative_to(ds_root)}: {exc}")
        counts_per_class[cd.name] = c_cnt

    train_items, val_items, test_items, near_pairs = compute_grouped_splits(records, seed=args.seed)
    live.log(f"Validated {len(records)} unique images across {len(class_names)} classes | split: train={len(train_items)}, val={len(val_items)}, test={len(test_items)} (near_dup_pairs={near_pairs})")

    train_tf = T.Compose([
        T.RandomResizedCrop(args.imgsz, scale=(0.65, 1.0)),
        T.RandomHorizontalFlip(0.5),
        T.RandAugment(num_ops=2, magnitude=7),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.20, scale=(0.02, 0.12)),
    ])
    eval_tf = T.Compose([
        T.Resize((args.imgsz, args.imgsz)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def _class_weights(items):
        cnt = Counter(y for _, y, _ in items)
        total = len(items)
        return torch.tensor([total / max(len(class_names) * cnt.get(i, 1), 1) for i in range(len(class_names))], dtype=torch.float32, device=device)

    tr_loader = DataLoader(FolderDataset(train_items, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(FolderDataset(val_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(FolderDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model_a, body_a, head_a = build_model(args.backbone, len(class_names), dropout=args.dropout)
    model_a.to(device)
    crit_a = nn.CrossEntropyLoss(weight=_class_weights(train_items), label_smoothing=args.label_smoothing)
    scaler_a = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # Start with backbone frozen for warmup epochs
    for p in body_a:
        p.requires_grad = False
    opt_a = torch.optim.AdamW(head_a, lr=args.lr_head, weight_decay=args.weight_decay)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, args.freeze_epochs))

    best_val_acc = -1.0
    best_epoch = args.epochs_eval
    best_state_a = None
    history_a: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    live.update(phase=f"Phase A ({args.backbone}): Warmup + Fine-Tune Eval", total_epochs=args.epochs_eval, progress=2.0)

    for ep in range(1, args.epochs_eval + 1):
        if ep == args.freeze_epochs + 1:
            for p in body_a:
                p.requires_grad = True
            opt_a = torch.optim.AdamW([
                {"params": body_a, "lr": args.lr_body},
                {"params": head_a, "lr": args.lr_head * 0.5},
            ], weight_decay=args.weight_decay)
            sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, args.epochs_eval - args.freeze_epochs))
            live.log(f"[Phase A] Unfroze full {args.backbone} backbone (lr_body={args.lr_body}, lr_head={args.lr_head*0.5})")

        model_a.train()
        running_loss = 0.0
        for b_i, (x, y, rels) in enumerate(tr_loader):
            if b_i % 6 == 0 and rels:
                live.update(current_file=f"Dataset/{rels[0]}")
            x, y = x.to(device), y.to(device)
            xm, ya, yb, lam = mixup_batch(x, y, args.mixup_alpha)
            opt_a.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model_a(xm)
                loss = lam * crit_a(logits, ya) + (1.0 - lam) * crit_a(logits, yb)
            scaler_a.scale(loss).backward()
            scaler_a.step(opt_a)
            scaler_a.update()
            running_loss += float(loss.item())
        sched_a.step()
        tr_loss = running_loss / max(len(tr_loader), 1)

        # Val with TTA
        va_res = evaluate_model_tta(model_a, va_loader, device, class_names, use_tta=True)
        va_acc = va_res["accuracy"]
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_epoch = ep
            best_state_a = {k: v.detach().cpu().clone() for k, v in model_a.state_dict().items()}

        history_a.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_acc": round(va_acc, 4)})
        elapsed = time.perf_counter() - t0
        eta = (elapsed / ep) * (args.epochs_eval - ep)
        live.update(
            epoch=ep,
            progress=round(2.0 + 55.0 * (ep / args.epochs_eval), 1),
            train_loss=round(tr_loss, 4),
            val_acc=round(va_acc, 4),
            best_val_acc=round(best_val_acc, 4),
            eta_sec=round(eta, 1),
            history=history_a,
        )
        live.log(f"[Phase A] Ep {ep:02d}/{args.epochs_eval:02d} | loss={tr_loss:.4f} | val_acc(TTA)={va_acc*100:.1f}% (best={best_val_acc*100:.1f}% @ ep{best_epoch})")

    model_a.load_state_dict(best_state_a)
    test_metrics = evaluate_model_tta(model_a, te_loader, device, class_names, min_class_score=args.min_class_score, use_tta=True)
    live.update(test_metrics={k: v for k, v in test_metrics.items() if k != "confusion_matrix"})
    live.log(
        f"[Phase A Test Set (TTA)] Acc={test_metrics['accuracy']*100:.2f}% (prev={prev_test_acc*100:.2f}%) | "
        f"Macro P/R/F1={test_metrics['macro_precision']:.3f}/{test_metrics['macro_recall']:.3f}/{test_metrics['macro_f1']:.3f} | "
        f"Flagged: {len(test_metrics['flagged_classes'])}/21"
    )

    if test_metrics["accuracy"] < prev_test_acc:
        live.update(status="completed", phase=f"Finished (Kept previous better model: {prev_test_acc*100:.2f}% > {test_metrics['accuracy']*100:.2f}%)", progress=100.0, eta_sec=0)
        live.log("Did NOT overwrite active model because new held-out test accuracy did not beat previous best.")
        return

    save_confusion_matrix_png(test_metrics["confusion_matrix"], class_names, out_cm_png, title_extra=f"({args.backbone}, {test_metrics['accuracy']*100:.1f}%)")

    # ---- PHASE B: Fit winning config on ALL 775 images ----
    full_items = [(r["path"], r["class_idx"], r["rel"]) for r in records]
    full_epochs = max(10, min(args.epochs_eval, best_epoch))
    live.update(phase=f"Phase B ({args.backbone}): Full Fit on ALL {len(full_items)} Images", epoch=0, total_epochs=full_epochs, progress=60.0)
    live.log(f"[Phase B] Fitting {args.backbone} on EVERY image ({len(full_items)}/775) for {full_epochs} epochs")

    full_loader = DataLoader(FolderDataset(full_items, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    model_b, body_b, head_b = build_model(args.backbone, len(class_names), dropout=args.dropout)
    model_b.to(device)
    crit_b = nn.CrossEntropyLoss(weight=_class_weights(full_items), label_smoothing=args.label_smoothing)
    scaler_b = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for p in body_b:
        p.requires_grad = False
    opt_b = torch.optim.AdamW(head_b, lr=args.lr_head, weight_decay=args.weight_decay)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, args.freeze_epochs))

    history_b: List[Dict[str, Any]] = []
    t1 = time.perf_counter()
    for ep in range(1, full_epochs + 1):
        if ep == args.freeze_epochs + 1:
            for p in body_b:
                p.requires_grad = True
            opt_b = torch.optim.AdamW([
                {"params": body_b, "lr": args.lr_body},
                {"params": head_b, "lr": args.lr_head * 0.5},
            ], weight_decay=args.weight_decay)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, full_epochs - args.freeze_epochs))
        model_b.train()
        running_loss = 0.0
        for b_i, (x, y, rels) in enumerate(full_loader):
            if b_i % 6 == 0 and rels:
                live.update(current_file=f"Dataset/{rels[0]}")
            x, y = x.to(device), y.to(device)
            xm, ya, yb, lam = mixup_batch(x, y, args.mixup_alpha)
            opt_b.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model_b(xm)
                loss = lam * crit_b(logits, ya) + (1.0 - lam) * crit_b(logits, yb)
            scaler_b.scale(loss).backward()
            scaler_b.step(opt_b)
            scaler_b.update()
            running_loss += float(loss.item())
        sched_b.step()
        tr_loss = running_loss / max(len(full_loader), 1)
        history_b.append({"epoch": ep, "train_loss": round(tr_loss, 4)})
        elapsed = time.perf_counter() - t1
        eta = (elapsed / ep) * (full_epochs - ep)
        live.update(
            epoch=ep,
            progress=round(60.0 + 38.0 * (ep / full_epochs), 1),
            train_loss=round(tr_loss, 4),
            eta_sec=round(eta, 1),
            full_fit_history=history_b,
        )
        live.log(f"[Phase B ALL {len(full_items)}] Ep {ep:02d}/{full_epochs:02d} | loss={tr_loss:.4f} | eta={eta:.0f}s")

    clean_sd = build_plain_classifier_for_save(args.backbone, len(class_names), model_b.state_dict())
    torch.save({
        "backbone": args.backbone,
        "model_state_dict": clean_sd,
        "class_names": class_names,
        "imgsz": args.imgsz,
        "trained_on_all_images": len(full_items),
        "phase_a_best_val_acc": round(best_val_acc, 4),
        "phase_a_test_acc": test_metrics["accuracy"],
    }, str(out_weights))

    report = {
        "model_path": str(out_weights),
        "model_type": f"21-Class {args.backbone} Classifier (Held-out eval + full fit on ALL {len(full_items)} images)",
        "backbone": args.backbone,
        "hyperparameters": hparams,
        "dataset_source": str(ds_root),
        "backbone_license": "BSD-3-Clause (torchvision)",
        "wheel_box_labels_found": False,
        "validation": {
            "total_valid_images": len(records),
            "counts_per_class": counts_per_class,
            "root_ignored_files": [],
            "corrupt_files": corrupt_files,
            "exact_duplicates_dropped": dups_dropped,
            "near_duplicate_pairs_count": near_pairs,
        },
        "splits": {
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_items),
            "final_full_fit_images": len(full_items),
        },
        "best_val_accuracy": round(best_val_acc, 4),
        "best_epoch_selected": best_epoch,
        "full_fit_epochs": full_epochs,
        "test_metrics": test_metrics,
        "confusion_matrix_png": str(out_cm_png),
        "training_history": history_a,
        "full_fit_history": history_b,
    }
    out_metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
    live.update(status="completed", phase=f"Complete! {args.backbone} saved (Test Acc={test_metrics['accuracy']*100:.1f}%, ALL {len(full_items)} images trained)", progress=100.0, eta_sec=0)
    live.log(f"DONE! Beat previous best ({prev_test_acc*100:.2f}% -> {test_metrics['accuracy']*100:.2f}%) | Saved -> {out_weights.name}")


if __name__ == "__main__":
    main()
