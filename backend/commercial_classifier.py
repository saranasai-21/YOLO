"""Active second-stage vehicle classifier trained on Dataset/ (01..21).

Supports loading ResNet-18, ResNet-50, EfficientNet-V2-S, or ConvNeXt-Tiny
checkpoints automatically from the saved `backbone` metadata field.
Never guesses below `min_confidence`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.config_loader import resolve_path

logger = logging.getLogger(__name__)


def _build_backbone(backbone: str, num_classes: int):
    import torch.nn as nn
    import torchvision.models as tvm

    name = (backbone or "resnet18").lower()
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=None)
        in_f = m.classifier[2].in_features
        m.classifier[2] = nn.Linear(in_f, num_classes)
        return m
    if name == "efficientnet_v2_s":
        m = tvm.efficientnet_v2_s(weights=None)
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, num_classes)
        return m
    if name == "resnet50":
        m = tvm.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    m = tvm.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


class CommercialVehicleClassifier:
    """Loads the persisted active classifier and exposes metrics."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        ccfg = cfg.get("commercial_classifier", {})
        self.enabled: bool = bool(ccfg.get("enabled", True))
        self.min_conf: float = float(ccfg.get("min_confidence", 0.70))
        self.trigger_raw_classes: set[str] = set(ccfg.get("trigger_raw_classes", ["Truck", "LCV", "Others"]))
        self.label_mapping: Dict[str, str] = dict(ccfg.get("label_mapping", {}))

        self.weights_path: Path = resolve_path(cfg, ccfg.get("weights_path", "models/roadworks_classifier.pt"))
        self.metrics_path: Path = resolve_path(cfg, ccfg.get("metrics_path", "models/roadworks_classifier_metrics.json"))

        self.model = None
        self.transform = None
        self.class_names: List[str] = []
        self.backbone_name: str = "resnet18"
        self.device_str = "cpu"
        self.torch = None
        night = ccfg.get("night_weights_path")
        self.night_path: Optional[Path] = resolve_path(cfg, night) if night else None
        self._weights: Dict[bool, Any] = {}
        self._night = False
        self._load_if_available()

    def _load_if_available(self) -> None:
        if not self.enabled:
            return
        if not self.weights_path.exists():
            logger.warning("Vehicle-type classifier file is missing (%s); using detector types only.", self.weights_path)
            return
        try:
            import torch
            import torchvision.transforms as T

            self.torch = torch
            self.device_str = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = torch.load(str(self.weights_path), map_location=self.device_str, weights_only=False)
            self.class_names = list(ckpt.get("class_names", []))
            self.backbone_name = str(ckpt.get("backbone", "resnet18"))
            imgsz = int(ckpt.get("imgsz", 224))
            if not self.class_names:
                return

            model = _build_backbone(self.backbone_name, len(self.class_names))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device_str)
            model.eval()
            self.model = model
            self.transform = T.Compose([
                T.Resize((imgsz, imgsz)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            logger.info(
                "Loaded active classifier %s (%s, %d classes, imgsz=%d) on %s",
                self.weights_path.name, self.backbone_name, len(self.class_names), imgsz, self.device_str,
            )
        except Exception as exc:
            logger.warning("Could not load commercial classifier %s: %s", self.weights_path, exc)
            self.model = None

    def use_night(self, night: bool) -> bool:
        """Switch between the day and the night weights. Returns True when the night weights are in use."""
        night = bool(night and self.model is not None and self.night_path and self.night_path.exists())
        if self.model is None or night == self._night:
            return self._night
        if night not in self._weights:
            path = self.night_path if night else self.weights_path
            ckpt = self.torch.load(str(path), map_location=self.device_str, weights_only=False)
            if list(ckpt.get("class_names", [])) != self.class_names or ckpt.get("backbone") != self.backbone_name:
                logger.warning("Night type model does not match the day model; keeping the day model.")
                return self._night
            self._weights[night] = ckpt["model_state_dict"]
        self.model.load_state_dict(self._weights[night])
        self._night = night
        return night

    @property
    def is_ready(self) -> bool:
        return self.enabled and self.model is not None

    def predict_probs(self, frame_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> Optional[np.ndarray]:
        """Probability for every class, or None when the box is too small."""
        if not self.is_ready or bbox_xyxy is None:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_xyxy]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 24 or y2 - y1 < 24:
            return None
        rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        t = self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device_str)
        with self.torch.no_grad():
            return self.torch.softmax(self.model(t).float(), dim=1)[0].cpu().numpy()

    def classify_crop(self, frame_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> Tuple[Optional[str], float, Optional[str]]:
        if not self.is_ready or bbox_xyxy is None:
            return None, 0.0, None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 24 or y2 - y1 < 24:
            return None, 0.0, None

        crop_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        t = self.transform(Image.fromarray(crop_rgb)).unsqueeze(0).to(self.device_str)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(t), dim=1)[0]
            conf_t, idx_t = probs.max(dim=0)
        conf = float(conf_t.item())
        raw_lbl = self.class_names[int(idx_t.item())]
        if conf < self.min_conf:
            return None, conf, raw_lbl
        mapped = self.label_mapping.get(raw_lbl)
        return mapped, conf, raw_lbl

    def get_metrics(self) -> Optional[Dict[str, Any]]:
        if not self.metrics_path.exists():
            return None
        try:
            return json.loads(self.metrics_path.read_text(encoding="utf-8"))
        except Exception:
            return None
