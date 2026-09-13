"""Speaker consistency for in-meeting participant streams."""
from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from .audio import ChunkConfig, FileAudioProvider, VadConfig
from .embedder import build_embedder
from .enrollment import EnrollConfig
from .pipeline import Config, Pipeline
from .policy import PolicyConfig
from .schemas import Result, Status, Turn, read_turns, write_results
from .scoring import ScoringConfig

__all__ = [
    "ChunkConfig",
    "Config",
    "EnrollConfig",
    "FileAudioProvider",
    "Pipeline",
    "PolicyConfig",
    "Result",
    "ScoringConfig",
    "Status",
    "Turn",
    "VadConfig",
    "build_embedder",
    "load_config",
    "read_turns",
    "write_results",
]

__version__ = "0.1.0"


def _apply(obj: Any, data: dict[str, Any]) -> Any:
    """Recursively overlay a dict onto a nested dataclass instance."""
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | Path | None) -> Config:
    cfg = Config()
    if path is None:
        return cfg
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        try:
            import yaml  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("PyYAML required for .yaml config; use .json instead") from exc
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    return _apply(cfg, data)
