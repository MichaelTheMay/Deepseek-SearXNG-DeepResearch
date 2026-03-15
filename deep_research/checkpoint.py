"""Save/resume interrupted batch runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from config import settings


def _checkpoint_dir() -> Path:
    p = Path(settings.output_dir) / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def checkpoint_key(csv_path: str, template: str, mode: str = "narrative") -> str:
    h = hashlib.sha256(f"{csv_path}:{template}:{mode}".encode()).hexdigest()[:12]
    return f"{Path(csv_path).stem}_{h}"


def save_checkpoint(key: str, completed_rows: dict[int, Any]) -> Path:
    path = _checkpoint_dir() / f"{key}.json"
    path.write_text(json.dumps(completed_rows, indent=2), encoding="utf-8")
    return path


def load_checkpoint(key: str) -> dict[int, Any]:
    path = _checkpoint_dir() / f"{key}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in data.items()}
    return {}


def clear_checkpoint(key: str) -> None:
    path = _checkpoint_dir() / f"{key}.json"
    if path.exists():
        path.unlink()
