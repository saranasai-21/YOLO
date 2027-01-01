"""Apache-2.0 RF-DETR Large vehicle detector adapter with honest VRAM preflight.

NEVER silently downsizes the model or image resolution.
If `rfdetr` is not installed or local GPU VRAM (e.g., RTX 3050 4 GB) cannot fit
RF-DETR Large, preflight returns a clear structured status requesting approval
for cloud GPU inference or a smaller explicitly chosen variant.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def check_rfdetr_large_feasibility(min_recommended_vram_gb: float = 8.0) -> Dict[str, Any]:
    """Honest local preflight check for RF-DETR Large without modifying settings."""
    pkg_installed = importlib.util.find_spec("rfdetr") is not None
    cuda_ok, gpu_name, vram_gb = False, None, 0.0
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass

    fits_comfortably = cuda_ok and vram_gb >= min_recommended_vram_gb
    return {
        "architecture": "RF-DETR Large (Apache-2.0)",
        "package_installed": pkg_installed,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "recommended_vram_gb": min_recommended_vram_gb,
        "fits_local_gpu_comfortably": fits_comfortably,
        "status": "READY" if (pkg_installed and fits_comfortably) else "NEEDS_APPROVAL_OR_CLOUD_GPU",
        "recommendation": (
            "Ready for local RF-DETR Large inference."
            if (pkg_installed and fits_comfortably)
            else f"Local GPU ({gpu_name or 'CPU'}, {vram_gb:.1f} GB VRAM) is below recommended {min_recommended_vram_gb:.0f} GB for RF-DETR Large. "
                 "Use cloud NVIDIA GPU (T4/L4/A100) for training & heavy runs, OR explicitly approve testing a smaller RF-DETR variant / keeping active UVH-26 RT-DETRv2-S baseline locally. "
                 "No silent downsizing performed."
        ),
    }


class RFDETRLargeVehicleDetector:
    """Lazy wrapper around Roboflow RF-DETR Large (Apache-2.0)."""

    def __init__(self, weights_path: Optional[str | Path] = None, conf_thresh: float = 0.35) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.conf_thresh = conf_thresh
        self._model = None

    def load(self) -> None:
        check = check_rfdetr_large_feasibility()
        if not check["package_installed"]:
            raise RuntimeError("`rfdetr` package is not installed. Run `pip install rfdetr` in a dedicated env.")
        from rfdetr import RFDETRLarge  # type: ignore[import-not-found]
        kwargs = {}
        if self.weights_path and self.weights_path.exists():
            kwargs["pretrain_weights"] = str(self.weights_path)
        self._model = RFDETRLarge(**kwargs)

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        if self._model is None:
            self.load()
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det = self._model.predict(rgb, threshold=self.conf_thresh)
        return {
            "xyxy": det.xyxy.astype(np.float32),
            "scores": det.confidence.astype(np.float32),
            "class_ids": det.class_id.astype(np.int32),
        }
