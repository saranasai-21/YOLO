"""Compact 2-tier side-view wheel/axle detector (trained weights -> Apache-2.0 Grounding DINO)."""

from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.config_loader import resolve_path

logger = logging.getLogger(__name__)


class WheelPositionDetector:
    """Counts one-side wheel/axle positions (dual tyre = 1). Returns 'Unverified' when uncertain."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        w = cfg.get("wheel_detection", {})
        z = w.get("zero_shot", {})
        self.enabled = bool(w.get("enabled", True))
        self.backend_pref = str(w.get("backend", "auto")).lower()
        self.conf_thresh = float(w.get("confidence_threshold", 0.65))
        self.nms_iou = float(w.get("nms_iou_threshold", 0.40))
        self.anamorphic_factor = float(w.get("anamorphic_restore_factor", 1.85))
        self.min_aspect_ratio = float(w.get("min_aspect_ratio_side_view", 0.90))
        self.min_w, self.min_h = int(w.get("min_lorry_box_width_px", 80)), int(w.get("min_lorry_box_height_px", 45))
        self.min_consistent = int(w.get("min_consistent_readings", 2))
        self.max_frames_per_track = int(w.get("max_frames_per_track", 12))
        self.unverified_label = str(w.get("unverified_label", "Unverified"))
        self.valid_counts = {int(x) for x in w.get("valid_wheel_positions_one_side", [2, 3, 4, 5, 6, 7, 8])}

        self.zs_enabled = bool(z.get("enabled", True))
        self.zs_model_id = str(z.get("model_id", "IDEA-Research/grounding-dino-tiny"))
        self.zs_prompt = str(z.get("prompt", "wheel . tire ."))
        self.zs_box_thresh = float(z.get("box_threshold", 0.32))
        self.zs_text_thresh = float(z.get("text_threshold", 0.25))
        self.zs_cache_dir = resolve_path(cfg, z.get("local_cache_dir", "models/grounding_dino_tiny"))

        self.weights_path = resolve_path(cfg, "wheel_model_weights")
        self.rfdetr_path = resolve_path(cfg, w.get("rfdetr_weights", "models/rfdetr_axle_best.pth"))
        self.rfdetr_conf = float(w.get("rfdetr_confidence_threshold", 0.25))  # calibrated on valid in Phase 1
        self.rfdetr = None
        self.metrics_path = resolve_path(cfg, w.get("metrics_path", "models/wheel_detector_metrics.json"))
        self.model = self.zs_processor = self.zs_model = self.torch = None
        self.active_backend, self.device_str, self._zs_attempted = "none", "cpu", False
        self._load_if_available()

    def _load_if_available(self) -> None:
        if not self.enabled:
            return
        if self.backend_pref in ("auto", "rfdetr") and self.rfdetr_path.exists():
            try:
                import torch
                from rfdetr import RFDETRSmall  # Apache-2.0

                self.torch, self.device_str = torch, ("cuda" if torch.cuda.is_available() else "cpu")
                self.rfdetr = RFDETRSmall(pretrain_weights=str(self.rfdetr_path))
                self.active_backend = "rfdetr"
                return
            except Exception as exc:
                logger.warning("RF-DETR axle model failed (%s); falling back.", exc)
        if self.backend_pref in ("auto", "trained") and self.weights_path.exists():
            try:
                import torch
                from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
                from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

                self.torch, self.device_str = torch, ("cuda" if torch.cuda.is_available() else "cpu")
                m = fasterrcnn_mobilenet_v3_large_fpn(weights=None)
                m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
                st = torch.load(str(self.weights_path), map_location=self.device_str, weights_only=False)
                m.load_state_dict(st["model_state_dict"] if isinstance(st, dict) and "model_state_dict" in st else st)
                self.model, self.active_backend = m.to(self.device_str).eval(), "trained"
                return
            except Exception as exc:
                logger.warning("Trained wheel weights failed (%s); falling back.", exc)
        if self.backend_pref in ("auto", "grounding_dino") and self.zs_enabled:
            self.active_backend = "grounding_dino"

    def _ensure_zero_shot_loaded(self) -> bool:
        if self.zs_model is not None:
            return True
        if self._zs_attempted or not self.zs_enabled:
            return False
        self._zs_attempted = True
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self.torch, self.device_str = torch, ("cuda" if torch.cuda.is_available() else "cpu")
            self.zs_cache_dir.mkdir(parents=True, exist_ok=True)
            self.zs_processor = AutoProcessor.from_pretrained(self.zs_model_id, cache_dir=str(self.zs_cache_dir))
            m = AutoModelForZeroShotObjectDetection.from_pretrained(self.zs_model_id, cache_dir=str(self.zs_cache_dir))
            try:
                m.to(self.device_str)
            except RuntimeError:
                torch.cuda.empty_cache()
                self.device_str = "cpu"
                m.to("cpu")
            self.zs_model, self.active_backend = m.eval(), "grounding_dino"
            return True
        except Exception as exc:
            logger.warning("Zero-shot wheel detector unavailable: %s", exc)
            self.active_backend = "none"
            return False

    @property
    def is_ready(self) -> bool:
        return self.enabled and (self.rfdetr is not None or self.model is not None or (self.zs_enabled and self.active_backend == "grounding_dino"))

    @property
    def active_conf_threshold(self) -> float:
        if self.rfdetr is not None:
            return self.rfdetr_conf
        return self.conf_thresh if self.model is not None else self.zs_box_thresh

    def _restore_scale(self, shape: Tuple[int, ...]) -> float:
        return self.anamorphic_factor if shape[1] <= shape[0] and self.anamorphic_factor > 1.05 else 1.0

    def is_side_view_candidate(self, box: np.ndarray, scale_x: float = 1.0) -> bool:
        w, h = float(box[2] - box[0]) * scale_x, float(box[3] - box[1])
        return w >= self.min_w and h >= self.min_h and (w / max(h, 1.0)) >= self.min_aspect_ratio

    def _collapse_wheel_boxes(self, boxes: np.ndarray, scores: np.ndarray, cw: int, ch: int, thresh: float) -> Tuple[Optional[int], float]:
        if len(boxes) == 0:
            return None, 0.0
        xywh = np.column_stack([boxes[:, 0], boxes[:, 1], np.maximum(1.0, boxes[:, 2] - boxes[:, 0]), np.maximum(1.0, boxes[:, 3] - boxes[:, 1])])
        idxs = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), thresh, self.nms_iou)
        if len(idxs) == 0:
            return None, 0.0
        idxs = np.asarray(idxs).reshape(-1)
        boxes, scores = boxes[idxs], scores[idxs]
        keep = ((boxes[:, 1] + boxes[:, 3]) * 0.5 >= ch * 0.45) & ((boxes[:, 2] - boxes[:, 0]) <= cw * 0.45) & ((boxes[:, 3] - boxes[:, 1]) <= ch * 0.65)
        boxes, scores = boxes[keep], scores[keep]
        if len(boxes) == 0:
            return None, 0.0

        xs = np.sort((boxes[:, 0] + boxes[:, 2]) * 0.5)
        min_sep = max(14.0, cw * 0.08)
        count, last_x = 1, xs[0]
        for x in xs[1:]:
            if x - last_x >= min_sep:
                count, last_x = count + 1, x
        conf = float(np.mean(scores))
        return (int(count), conf) if (count in self.valid_counts and conf >= thresh) else (None, conf)

    def detect_wheel_positions_one_side(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> Tuple[Optional[int], float]:
        scale_x = self._restore_scale(frame_bgr.shape)
        if not self.is_ready or not self.is_side_view_candidate(bbox, scale_x):
            return None, 0.0
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = max(0, int(bbox[0])), max(0, int(bbox[1])), min(w, int(bbox[2])), min(h, int(bbox[3]))
        crop = frame_bgr[y1:y2, x1:x2]
        if scale_x > 1.05:
            crop = cv2.resize(crop, (max(crop.shape[1], int(round(crop.shape[1] * scale_x))), crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        ch, cw = crop.shape[:2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        if self.rfdetr is not None:
            d = self.rfdetr.predict(Image.fromarray(rgb), threshold=self.rfdetr_conf)
            return self._collapse_wheel_boxes(d.xyxy, d.confidence, cw, ch, self.rfdetr_conf)

        if self.model is not None:
            t = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device_str)
            with self.torch.no_grad():
                pred = self.model([t])[0]
            keep = (pred["labels"].cpu().numpy() == 1) & (pred["scores"].cpu().numpy() >= self.conf_thresh)
            return self._collapse_wheel_boxes(pred["boxes"].cpu().numpy()[keep], pred["scores"].cpu().numpy()[keep], cw, ch, self.conf_thresh)

        if not self._ensure_zero_shot_loaded():
            return None, 0.0
        inp = {k: v.to(self.device_str) if hasattr(v, "to") else v for k, v in self.zs_processor(images=Image.fromarray(rgb), text=self.zs_prompt, return_tensors="pt").items()}
        with self.torch.no_grad():
            try:
                out = self.zs_model(**inp)
            except RuntimeError:
                self.torch.cuda.empty_cache()
                self.device_str = "cpu"
                self.zs_model.to("cpu")
                inp = {k: v.to("cpu") if hasattr(v, "to") else v for k, v in inp.items()}
                out = self.zs_model(**inp)
        res = self.zs_processor.post_process_grounded_object_detection(out, inp.get("input_ids"), threshold=self.zs_box_thresh, text_threshold=self.zs_text_thresh, target_sizes=[(ch, cw)])[0]
        return self._collapse_wheel_boxes(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), cw, ch, self.zs_box_thresh)

    def resolve_track_wheel_status(self, readings: List[int], confidences: List[float]) -> str:
        if not self.is_ready:
            return self.unverified_label
        valid = [r for r, c in zip(readings, confidences) if r in self.valid_counts and c >= self.active_conf_threshold]
        if len(valid) < self.min_consistent:
            return self.unverified_label
        val, freq = Counter(valid).most_common(1)[0]
        return str(val) if freq >= self.min_consistent else self.unverified_label

    @staticmethod
    def map_axle_count_to_category(count: int) -> Optional[str]:
        if count == 2:
            return "2-Axle Truck"
        if count == 3:
            return "3-Axle Truck"
        if 4 <= count <= 6:
            return "4-6 Axle Truck"
        if count >= 7:
            return "7+ Axle Truck"
        return None

    def get_metrics(self) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self.metrics_path.read_text(encoding="utf-8")) if self.metrics_path.exists() else None
        except Exception:
            return None
