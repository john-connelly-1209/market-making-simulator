"""Config loading, hashing and time helpers."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
NS = 1_000_000_000


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml (``path``, else $MMS_CONFIG, else the repo root copy)."""
    p = Path(path or os.environ.get("MMS_CONFIG") or ROOT / "config.yaml")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(obj: Any) -> str:
    """Stable 12-hex-char hash of any JSON-serialisable object."""
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def path(cfg: dict, key: str) -> Path:
    """Resolve a configured path relative to the repo root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def iso_to_ns(s: str) -> int:
    """Parse an RFC3339 timestamp with up to nanosecond precision to UTC ns."""
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1]
    if "." in s:
        base, frac = s.split(".", 1)
        frac = (frac + "000000000")[:9]
    else:
        base, frac = s, "0"
    dt = datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) * NS + int(frac)


def ns_to_dt(ns: int) -> datetime:
    """UTC ns to timezone-aware datetime (microsecond resolution)."""
    return datetime.fromtimestamp(ns / NS, tz=timezone.utc)
