"""Separate RF-DETR bounding-box axle detector (with honest pilot & VRAM gating)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ml.axle_geometry.geometry import cluster_axle_stations


class RFDETRAxleDetector:
    """Runs a dedicated RF-DETR axle-box detector on zoomed commercial vehicle crops."""

    def __init__(self, weights_path: Optional[str | Path] = None, conf_thresh: float = 0.40) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.conf_thresh = conf_thresh
        self._model = None

    @property
    def is_ready(self) -> bool:
        return self.weights_path is not None and self.weights_path.exists()

    def load(self) -> None:
        if not self.is_ready:
            raise FileNotFoundError(
                "No fine-tuned RF-DETR axle checkpoint found yet. "
                "Export Truck.zip with `ml/dataset/truck_zip_converter.py`, train on cloud GPU, and register it in Model Registry."
            )
        from rfdetr import RFDETRSmall  # type: ignore[import-not-found]
        self._model = RFDETRSmall(pretrain_weights=str(self.weights_path))

    def detect_axles_in_crop(self, crop_bgr: np.ndarray) -> Dict[str, Any]:
        if self._model is None:
            self.load()
        ch, cw = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        det = self._model.predict(rgb, threshold=self.conf_thresh)
        boxes = det.xyxy.astype(np.float32)
        scores = det.confidence.astype(np.float32)
        stations: List[float] = cluster_axle_stations(boxes, crop_w=cw, crop_h=ch)
        return {
            "boxes_xyxy": boxes.tolist(),
            "scores": scores.tolist(),
            "station_x_positions": stations,
            "station_count": len(stations),
            "mean_confidence": float(np.mean(scores)) if len(scores) else 0.0,
        }
