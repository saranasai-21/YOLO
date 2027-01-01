"""Configuration loader with zero hardcoded application defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config in {path}")
    cfg["_config_path"] = str(path.resolve())
    cfg["_root_dir"] = str(path.resolve().parent)
    return cfg


def resolve_path(cfg: Dict[str, Any], key_or_rel: str) -> Path:
    """Resolve a path from cfg['paths'][key_or_rel] or a relative path string."""
    root = Path(cfg["_root_dir"])
    raw = cfg.get("paths", {}).get(key_or_rel, key_or_rel)
    p = Path(raw)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def ensure_output_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    keys = [
        "models_dir",
        "data_dir",
        "outputs_dir",
        "snapshots_dir",
        "annotated_videos_dir",
        "reports_dir",
        "checkpoints_dir",
        "lorry_frames_dir",
        "wheel_labels_dir",
    ]
    resolved: Dict[str, Path] = {}
    for k in keys:
        p = resolve_path(cfg, k)
        p.mkdir(parents=True, exist_ok=True)
        resolved[k] = p
    return resolved


def save_config(cfg: Dict[str, Any], config_path: str | Path | None = None) -> None:
    path = Path(config_path) if config_path else Path(cfg.get("_config_path", DEFAULT_CONFIG_PATH))
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=False, allow_unicode=True)
