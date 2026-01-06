"""General utility helpers for the backend project."""

import json
import uuid
from pathlib import Path
from datetime import datetime
from typing import Any, Dict


def generate_id(prefix: str = "") -> str:
    """Generate a short unique identifier with optional prefix."""
    return f"{prefix}{uuid.uuid4().hex}"


def ensure_dir(path: str) -> Path:
    """Ensure directory exists and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_write_json(path: str, data: Dict[str, Any], indent: int = 2) -> None:
    """Write JSON to a file atomically."""
    p = Path(path)
    ensure_dir(p.parent.as_posix())
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    tmp.replace(p)


def timestamp_now_iso() -> str:
    """Return current timestamp in ISO format."""
    return datetime.utcnow().isoformat() + "Z"
