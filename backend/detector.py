"""RT-DETRv2 vehicle detector using Hugging Face iisc-aim/UVH-26 (Apache-2.0).

Features:
- Uses official lyuwenyu/RT-DETR (`rtdetrv2_pytorch`) deploy architecture.
- Runs on CUDA GPU when available, otherwise falls back cleanly to CPU.
- Supports batched GPU inference with automatic batch-size reduction on CUDA OOM
  followed by seamless CPU fallback, plus bounded retry on transient failures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import logging
import sys
import time

import cv2
import numpy as np

from backend.config_loader import resolve_path

logger = logging.getLogger(__name__)


UVH26_CLASSES: List[str] = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "Tempo-traveller",
    "Bicycle",
    "Van",
    "Others",
]


@dataclass
class DetectionResult:
    xyxy: np.ndarray        # (N, 4) float32
    scores: np.ndarray      # (N,) float32
    class_ids: np.ndarray   # (N,) int32
    class_names: List[str]  # length N


class RTDETRv2Detector:
    """Wrapper around iisc-aim/UVH-26 RT-DETRv2 PyTorch weights with OOM fallback."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        mcfg = cfg["model"]
        rcfg = cfg.get("reliability", {})

        self.hf_repo_id: str = mcfg["hf_repo_id"]
        self.variant: str = mcfg.get("variant", "RT-DETRv2-S")
        self.weights_filename: str = mcfg["weights_filename"]
        self.config_filename: str = mcfg["config_filename"]
        self.classes_filename: str = mcfg.get("classes_filename", "uvh_classes.txt")
        self.conf_thresh: float = float(mcfg["confidence_threshold"])
        self.iou_thresh: float = float(mcfg["iou_threshold"])
        self.input_size: int = int(mcfg["input_size"])
        self.big_box_ratio: float = float(mcfg.get("big_box_ratio", 0.35))
        self.big_box_conf: float = float(mcfg.get("big_box_min_confidence", 0.60))
        self.use_fp16: bool = bool(mcfg.get("use_fp16_on_gpu", False))
        self.device_pref: str = str(mcfg.get("device", "auto")).lower()

        self.max_retries: int = int(rcfg.get("max_retries", 3))
        self.retry_delay_sec: float = float(rcfg.get("retry_delay_seconds", 0.5))
        self.initial_batch_size: int = max(1, int(rcfg.get("initial_batch_size", 4)))

        self.local_dir: Path = resolve_path(cfg, "local_weights_path")
        self.repo_dir: Path = resolve_path(cfg, "rtdetr_repo_path")
        self.device_str: str = "cpu"
        self.batch_size: int = 1
        self.fallback_events: List[str] = []
        self.torch = None
        self.model = None
        self.transform = None
        self.id2label: Dict[int, str] = {i: name for i, name in enumerate(UVH26_CLASSES)}

        self._init_device()
        self._load_model()

    def _init_device(self) -> None:
        import torch  # BSD-3-Clause

        self.torch = torch
        if self.device_pref in ("cuda", "auto") and torch.cuda.is_available():
            self.device_str = "cuda"
            self.batch_size = self.initial_batch_size
        else:
            self.device_str = "cpu"
            self.batch_size = 1
        logger.info("RTDETRv2Detector using device=%s batch_size=%d", self.device_str, self.batch_size)

    def _ensure_files_downloaded(self) -> tuple[Path, Path, Path]:
        from huggingface_hub import hf_hub_download  # Apache-2.0

        self.local_dir.mkdir(parents=True, exist_ok=True)
        weights_path = self.local_dir / self.weights_filename
        config_path = self.local_dir / self.config_filename
        classes_path = self.local_dir / self.classes_filename

        for rel, local_p in [
            (self.weights_filename, weights_path),
            (self.config_filename, config_path),
            (self.classes_filename, classes_path),
        ]:
            if not local_p.exists():
                last_err = None
                for attempt in range(1, self.max_retries + 1):
                    try:
                        logger.info("Downloading %s (attempt %d/%d)...", rel, attempt, self.max_retries)
                        hf_hub_download(
                            repo_id=self.hf_repo_id,
                            filename=rel,
                            local_dir=str(self.local_dir),
                        )
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        time.sleep(self.retry_delay_sec * attempt)
                if last_err is not None:
                    raise RuntimeError(f"Failed downloading {rel} from {self.hf_repo_id}: {last_err}") from last_err
        return weights_path, config_path, classes_path

    def _load_model(self) -> None:
        import torch
        import torch.nn as nn
        import yaml

        weights_path, config_path, classes_path = self._ensure_files_downloaded()

        if classes_path.exists():
            names = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            names = list(UVH26_CLASSES)

        if not self.repo_dir.exists():
            raise RuntimeError(
                f"RT-DETRv2 source repo not found at {self.repo_dir}. "
                "Clone https://github.com/lyuwenyu/RT-DETR (Apache-2.0) into models/rtdetr_repo."
            )

        repo_str = str(self.repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from src.core import YAMLConfig

        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "ema" in checkpoint:
            state = checkpoint["ema"]["module"]
        elif isinstance(checkpoint, dict) and "model" in checkpoint:
            state = checkpoint["model"]
        else:
            state = checkpoint

        effective_cfg_path = config_path
        raw_yaml = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        num_classes = len(names)
        if "decoder.enc_score_head.weight" in state:
            num_classes = int(state["decoder.enc_score_head.weight"].shape[0])

        # UVH-26 RT-DETRv2 checkpoints store COCO 1-indexed labels (0=background, 1..14=uvh_classes)
        if num_classes >= len(names) + 1:
            self.id2label = {0: "Others", **{i + 1: n for i, n in enumerate(names)}}
        else:
            self.id2label = {i: n for i, n in enumerate(names)}

        if isinstance(raw_yaml, dict) and "model_variants" in raw_yaml:
            variant_name = raw_yaml.get("active_model_variant", "r18vd")
            variant_block = raw_yaml["model_variants"].get(variant_name, {})
            for comp_key in ("PResNet", "HybridEncoder", "RTDETRTransformerv2"):
                if comp_key in variant_block:
                    block = dict(variant_block[comp_key])
                    if comp_key == "PResNet":
                        block["pretrained"] = False
                    raw_yaml[comp_key] = block
            raw_yaml["num_classes"] = num_classes
            effective_cfg_path = self.local_dir / f"_resolved_{config_path.name}"
            effective_cfg_path.write_text(yaml.safe_dump(raw_yaml, sort_keys=False), encoding="utf-8")

        ycfg = YAMLConfig(str(effective_cfg_path), resume=str(weights_path))
        ycfg.model.load_state_dict(state)

        class DeployModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = ycfg.model.deploy()
                self.postprocessor = ycfg.postprocessor.deploy()

            def forward(self, images, orig_target_sizes):
                outputs = self.model(images)
                return self.postprocessor(outputs, orig_target_sizes)

        self.model = DeployModel().to(self.device_str)
        self.model.eval()
        logger.info("Loaded UVH-26 %s from %s on %s", self.variant, weights_path, self.device_str)

    def _fallback_to_cpu(self, reason: str) -> None:
        msg = f"Falling back from GPU to CPU ({reason})"
        logger.warning(msg)
        self.fallback_events.append(msg)
        self.device_str = "cpu"
        self.batch_size = 1
        self.model = self.model.to("cpu")
        if self.torch.cuda.is_available():
            try:
                self.torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _is_oom_error(exc: BaseException) -> bool:
        if isinstance(exc, MemoryError):
            return True
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return "outofmemory" in name or "out of memory" in msg or "cuda error: out of memory" in msg

    def _postprocess_single(self, labels_t, boxes_t, scores_t, frame_area: float = 0.0) -> DetectionResult:
        labels_np = labels_t.detach().cpu().numpy().astype(np.int32)
        boxes_np = boxes_t.detach().cpu().numpy().astype(np.float32)
        scores_np = scores_t.detach().cpu().numpy().astype(np.float32)

        mask = scores_np >= self.conf_thresh
        if frame_area > 0:  # a box over a big part of the picture with low confidence is empty road or glare
            area = (boxes_np[:, 2] - boxes_np[:, 0]) * (boxes_np[:, 3] - boxes_np[:, 1]) / frame_area
            mask &= (area <= self.big_box_ratio) | (scores_np >= self.big_box_conf)
        boxes_np = boxes_np[mask]
        scores_np = scores_np[mask]
        labels_np = labels_np[mask]

        if len(boxes_np) == 0:
            return DetectionResult(
                xyxy=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                class_ids=np.zeros((0,), dtype=np.int32),
                class_names=[],
            )

        keep = self._nms(boxes_np, scores_np, self.iou_thresh)
        boxes_np = boxes_np[keep]
        scores_np = scores_np[keep]
        labels_np = labels_np[keep]
        names = [self.id2label.get(int(cid), "Others") for cid in labels_np]
        return DetectionResult(xyxy=boxes_np, scores=scores_np, class_ids=labels_np, class_names=names)

    def detect_batch(self, frames_bgr: List[np.ndarray]) -> List[DetectionResult]:
        """Run batched detection with automatic OOM batch reduction -> CPU fallback & retries."""
        if not frames_bgr:
            return []

        results: List[DetectionResult] = []
        idx = 0
        while idx < len(frames_bgr):
            bs = min(self.batch_size, len(frames_bgr) - idx)
            chunk = frames_bgr[idx : idx + bs]

            attempt = 0
            while True:
                attempt += 1
                try:
                    tensors = []
                    sizes = []
                    sz = (self.input_size, self.input_size)
                    for f in chunk:
                        h, w = f.shape[:2]
                        resized = cv2.resize(f, sz, interpolation=cv2.INTER_LINEAR)
                        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                        t = self.torch.from_numpy(rgb)
                        tensors.append(t)
                        sizes.append([w, h])

                    im_data = self.torch.stack(tensors, dim=0).to(self.device_str).permute(0, 3, 1, 2).float().div(255.0)
                    orig_size = self.torch.tensor(sizes, dtype=self.torch.int64, device=self.device_str)

                    with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.use_fp16 and self.device_str == "cuda"):
                        labels, boxes, scores = self.model(im_data, orig_size)

                    for bi in range(len(chunk)):
                        results.append(self._postprocess_single(labels[bi], boxes[bi], scores[bi], float(sizes[bi][0] * sizes[bi][1])))
                    idx += len(chunk)
                    break

                except Exception as exc:
                    if self.device_str == "cuda" and self._is_oom_error(exc):
                        try:
                            self.torch.cuda.empty_cache()
                        except Exception:
                            pass
                        if self.batch_size > 1:
                            new_bs = max(1, self.batch_size // 2)
                            msg = f"CUDA OOM at batch_size={self.batch_size}; reducing to {new_bs}"
                            logger.warning(msg)
                            self.fallback_events.append(msg)
                            self.batch_size = new_bs
                            bs = min(self.batch_size, len(frames_bgr) - idx)
                            chunk = frames_bgr[idx : idx + bs]
                            continue
                        self._fallback_to_cpu("CUDA OOM even at batch_size=1")
                        bs = 1
                        chunk = frames_bgr[idx : idx + 1]
                        continue

                    if attempt < self.max_retries:
                        logger.warning("Detection attempt %d/%d failed (%s); retrying...", attempt, self.max_retries, exc)
                        time.sleep(self.retry_delay_sec * attempt)
                        continue
                    raise

        return results

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        return self.detect_batch([frame_bgr])[0]

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
        if len(boxes) == 0:
            return []
        xywh = boxes.copy()
        xywh[:, 2] = boxes[:, 2] - boxes[:, 0]
        xywh[:, 3] = boxes[:, 3] - boxes[:, 1]
        idxs = cv2.dnn.NMSBoxes(
            bboxes=xywh.tolist(),
            scores=scores.tolist(),
            score_threshold=0.0,
            nms_threshold=iou_thresh,
        )
        if len(idxs) == 0:
            return []
        return [int(i) for i in np.array(idxs).reshape(-1)]

    def map_to_report_category(self, raw_class_name: str) -> str:
        mapping = self.cfg.get("class_mapping", {})
        return str(mapping.get(raw_class_name, mapping.get("Others", mapping.get("Other", "Other"))))
