"""Preflight diagnostics before starting video processing.

Checks:
- Video existence, readability, codec/container & ffmpeg auto-conversion capability
- Python dependencies (OpenCV, PyTorch, torchvision, trackers, supervision, openpyxl, PyYAML, EasyOCR)
- RT-DETRv2 model weights, config, classes & repository presence (plus wheel weights info)
- GPU / CUDA availability & VRAM
- Disk free space & write/delete permissions on all output folders

Returns plain-English issues and exact suggested fixes for any failed check.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
import shutil
from typing import Any, Dict, List

from backend.config_loader import ensure_output_dirs, resolve_path
from backend.video_utils import has_ffmpeg, probe_video_cv2

logger = logging.getLogger(__name__)


def _check_pkg(mod_name: str) -> bool:
    try:
        importlib.import_module(mod_name)
        return True
    except Exception:
        return False


def run_preflight_checks(cfg: Dict[str, Any], video_paths: List[str | Path]) -> Dict[str, Any]:
    checks: List[Dict[str, str]] = []
    has_blocking_error = False

    def add_check(name: str, status: str, detail: str, fix: str = "") -> None:
        nonlocal has_blocking_error
        if status == "error":
            has_blocking_error = True
        checks.append({"name": name, "status": status, "detail": detail, "fix": fix})

    # 1. Core Python dependencies
    required = [
        ("cv2", "opencv-python"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("supervision", "supervision"),
        ("trackers", "trackers"),
        ("openpyxl", "openpyxl"),
        ("yaml", "PyYAML"),
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
    ]
    missing = [pip_name for mod, pip_name in required if not _check_pkg(mod)]
    if missing:
        add_check(
            "Dependencies",
            "error",
            f"Missing required package(s): {', '.join(missing)}",
            f"Run: .\\.venv\\Scripts\\python.exe -m pip install {' '.join(missing)}",
        )
    else:
        add_check("Dependencies", "ok", "All core packages installed.")

    # Optional OCR dependency check
    ocr_enabled = bool(cfg.get("ocr", {}).get("enabled", True))
    ocr_engine = str(cfg.get("ocr", {}).get("engine", "easyocr")).lower()
    if ocr_enabled and not _check_pkg(ocr_engine):
        add_check(
            "Timestamp OCR",
            "warn",
            f"OCR engine '{ocr_engine}' is not installed; timestamps will rely on filename/manual entry or be marked 'Time unverified'.",
            f"Run: .\\.venv\\Scripts\\python.exe -m pip install {ocr_engine}",
        )
    else:
        add_check("Timestamp OCR", "ok", f"OCR engine '{ocr_engine}' ready.")

    # 2. GPU / CUDA check
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            add_check("Compute Device", "ok", f"CUDA GPU available: {name} ({vram_gb:.1f} GB VRAM).")
        else:
            add_check(
                "Compute Device",
                "warn",
                "CUDA GPU not active in PyTorch; running on CPU (slower on long videos).",
                "For RTX GPU speed, install CUDA PyTorch from https://pytorch.org/get-started/locally/ inside .venv.",
            )
    except Exception as exc:
        add_check("Compute Device", "warn", f"Could not query GPU ({exc}); falling back to CPU.")

    # 3. Model weights & RT-DETRv2 repo check
    mcfg = cfg["model"]
    local_dir = resolve_path(cfg, "local_weights_path")
    repo_dir = resolve_path(cfg, "rtdetr_repo_path")
    weights_path = local_dir / mcfg["weights_filename"]
    config_path = local_dir / mcfg["config_filename"]

    if not repo_dir.exists():
        add_check(
            "RT-DETRv2 Source",
            "error",
            f"RT-DETRv2 source directory missing at {repo_dir}.",
            f"Clone https://github.com/lyuwenyu/RT-DETR.git into {repo_dir.parent}",
        )
    else:
        add_check("RT-DETRv2 Source", "ok", "RT-DETRv2 source repository present.")

    if weights_path.exists() and config_path.exists():
        add_check("Vehicle Model Weights", "ok", f"Found {mcfg['variant']} weights ({weights_path.name}).")
    else:
        add_check(
            "Vehicle Model Weights",
            "warn",
            f"Weights not yet cached locally at {weights_path}; will attempt Hugging Face download on start.",
            f"Ensure internet connectivity or place {mcfg['weights_filename']} in {local_dir}.",
        )

    wheel_path = resolve_path(cfg, "wheel_model_weights")
    axle_path = resolve_path(cfg, cfg.get("wheel_detection", {}).get("rfdetr_weights", "models/rfdetr_axle_best.pth"))
    if axle_path.exists():
        add_check("Lorry Wheel Weights", "ok", f"Trained axle detector found: {axle_path.name}")
    elif wheel_path.exists():
        add_check("Lorry Wheel Weights", "ok", f"Trained wheel detector found: {wheel_path.name}")
    else:
        add_check(
            "Lorry Wheel Weights",
            "warn",
            "Trained wheel detector weights not found; lorries will be recorded as 'Unverified'.",
            "Run scripts/extract_lorry_frames.py -> label -> scripts/train_wheel_detector.py when ready.",
        )

    # 4. Disk space & output directory write permissions
    out_dirs = ensure_output_dirs(cfg)
    min_free_mb = float(cfg.get("reliability", {}).get("min_free_disk_mb", 500))
    try:
        usage = shutil.disk_usage(str(out_dirs["outputs_dir"]))
        free_mb = usage.free / (1024 * 1024)
        if free_mb < min_free_mb:
            add_check(
                "Disk Space",
                "error",
                f"Low disk space ({free_mb:.0f} MB free, need at least {min_free_mb:.0f} MB).",
                "Free up disk space or move outputs_dir in config.yaml to a larger drive.",
            )
        else:
            add_check("Disk Space", "ok", f"{free_mb / 1024:.1f} GB free space available.")
    except Exception as exc:
        add_check("Disk Space", "warn", f"Could not verify free disk space: {exc}")

    perm_failed = []
    for k in ("outputs_dir", "reports_dir", "snapshots_dir", "annotated_videos_dir", "checkpoints_dir"):
        d = out_dirs[k]
        probe = d / ".write_probe.tmp"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except Exception as exc:
            perm_failed.append(f"{d}: {exc}")
    if perm_failed:
        add_check(
            "Output Permissions",
            "error",
            f"Cannot write to output directory: {'; '.join(perm_failed)}",
            "Check Windows folder permissions or close Excel/video files currently locking outputs/.",
        )
    else:
        add_check("Output Permissions", "ok", "All output directories are writable.")

    # 5. Video & codec checks
    ffmpeg_ok = has_ffmpeg()
    default_fps = float(cfg.get("video", {}).get("default_fps_fallback", 25.0))
    video_infos: List[Dict[str, Any]] = []

    if not video_paths:
        add_check("Input Videos", "error", "No input video paths provided.", "Select a video file or folder in Step 1.")
    else:
        for vp_raw in video_paths:
            vp = Path(vp_raw)
            if not vp.exists():
                add_check(f"Video: {vp.name}", "error", f"File not found: {vp}", "Check the file path and try again.")
                continue
            if vp.stat().st_size == 0:
                add_check(
                    f"Video: {vp.name}",
                    "error",
                    f"File is empty (0 bytes): {vp.name}",
                    "Re-export the recording from the DVR or exclude this corrupted file.",
                )
                continue

            readable, fps, total_frames, w, h, err = probe_video_cv2(vp, default_fps=default_fps)
            if readable:
                video_infos.append({
                    "name": vp.name, "readable": True, "fps": fps or default_fps,
                    "total_frames": total_frames, "width": w, "height": h,
                })
                note = f"{w}x{h} @ {fps or default_fps:.1f} fps"
                if total_frames > 0:
                    note += f", {total_frames} frames"
                else:
                    note += " (duration header missing — will stream until EOF)"
                if fps <= 0.0:
                    add_check(
                        f"Video: {vp.name}",
                        "warn",
                        f"{note} — missing FPS metadata (will convert or assume {default_fps:.0f} fps).",
                        "FFmpeg will auto-remux if needed." if ffmpeg_ok else "Install FFmpeg (`winget install Gyan.FFmpeg`).",
                    )
                else:
                    add_check(f"Video: {vp.name}", "ok", note)
            else:
                if ffmpeg_ok:
                    add_check(
                        f"Video: {vp.name}",
                        "warn",
                        f"Needs conversion ({err}). FFmpeg will automatically convert to MP4 before counting.",
                    )
                    video_infos.append({"name": vp.name, "readable": False, "needs_conversion": True})
                else:
                    add_check(
                        f"Video: {vp.name}",
                        "error",
                        f"Unsupported/corrupted video ({err}) and FFmpeg is not installed.",
                        "Install FFmpeg (`winget install Gyan.FFmpeg`) or convert the file to H.264 .mp4.",
                    )

    return {
        "ok": not has_blocking_error,
        "checks": checks,
        "video_infos": video_infos,
    }
