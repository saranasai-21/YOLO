"""Phase 2: fine-tune RF-DETR Small (Apache-2.0) as the 14-class vehicle detector.

Resumes from last.ckpt after an interruption. Run through scripts/run_gpu_safe.py.
Does not touch the production detector; that changes only after a test comparison.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
V2 = os.environ.get("VEH_VERSION") == "2"  # 2 = more images, 960x576 input, continues from the Phase 2 model
DATA = ROOT / "data" / ("vehicle_coco_v2" if V2 else "vehicle_coco")
OUT = ROOT / "models" / ("rfdetr_vehicle_v2_run" if V2 else "rfdetr_vehicle_run")
FINAL = ROOT / "models" / ("rfdetr_vehicle_v2_best.pth" if V2 else "rfdetr_vehicle_best.pth")
SIZE = (576, 960)  # height, width


def main() -> None:
    from rfdetr import RFDETRSmall

    OUT.mkdir(parents=True, exist_ok=True)
    bs = int(os.environ.get("VEH_BATCH_SIZE", "4"))
    last = OUT / "last.ckpt"
    extra = {"resume": str(last)} if last.exists() else {}
    print("Resume:", last if extra else "no, fresh start", flush=True)
    model = (RFDETRSmall(pretrain_weights=str(ROOT / "models" / "rfdetr_vehicle_best.pth"), resolution=SIZE, num_classes=14)
             if V2 else RFDETRSmall())
    if V2:
        extra["multi_scale"] = False  # fixed size keeps graphics memory predictable
        extra.update(lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.02})  # Phase 2 never slowed down
    model.train(
        dataset_dir=str(DATA), output_dir=str(OUT),
        epochs=int(os.environ.get("VEH_EPOCHS", "8" if V2 else "15")),
        batch_size=bs, grad_accum_steps=max(1, 16 // bs),
        lr=5e-5 if V2 else 1e-4, lr_encoder=5e-5 if V2 else 1.5e-4, warmup_epochs=1.0, weight_decay=1e-4,
        use_ema=True, ema_decay=0.993, early_stopping=True, early_stopping_patience=4,
        checkpoint_interval=100 if V2 else 5, num_workers=2, run_test=False, tensorboard=False,
        seed=42, class_names=json.loads((DATA / "classes.json").read_text(encoding="utf-8")), **extra,
    )
    best = next(p for p in (OUT / "checkpoint_best_total.pth", OUT / "checkpoint_best_ema.pth",
                            OUT / "checkpoint_best_regular.pth") if p.exists())
    shutil.copy2(best, FINAL)
    print("Saved", FINAL.name, "from", best.name, flush=True)


if __name__ == "__main__":
    main()
