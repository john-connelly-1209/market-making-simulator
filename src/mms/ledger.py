"""Append-only trial ledger (README 8.3). Rows are never deleted or rewritten."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ROOT, config_hash

FIELDS = [
    "timestamp", "git_commit", "config_hash", "product", "strategy", "params", "fill_model", "fee_scenario",
    "latency_ms", "split", "dates", "total_pnl", "pnl_per_fill", "hourly_ratio", "n_fills", "n_hours",
    "spread_pnl", "adverse_pnl", "inventory_pnl", "fees", "inv_std", "inv_max",
    "markout_1s", "markout_5s", "markout_10s", "markout_30s", "markout_60s", "spread_capture_per_unit", "note",
]


def git_commit() -> str:
    """Current commit hash (with '-dirty' if the tree has changes), or 'nogit'."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                           timeout=10)
        if h.returncode != 0:
            return "uncommitted"
        d = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return h.stdout.strip() + ("-dirty" if d.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def append_trial(path: Path, *, cfg: dict, product: str, params: dict, fee_scenario: str, split: str,
                 dates: list[str], summary: dict, note: str = "") -> dict:
    """Append one simulation run to the ledger. Returns the row written."""
    row = {k: "" for k in FIELDS}
    row.update({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_hash": config_hash(cfg),
        "product": product,
        "strategy": params.get("strategy", ""),
        "params": json.dumps({k: v for k, v in params.items() if k not in ("strategy", "fill_model", "latency_ms")},
                             sort_keys=True, default=str),
        "fill_model": params.get("fill_model", ""),
        "fee_scenario": fee_scenario,
        "latency_ms": params.get("latency_ms", ""),
        "split": split,
        "dates": ",".join(dates),
        "note": note,
    })
    for k in FIELDS:
        if k in summary:
            row[k] = summary[k]
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def read_trials(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path)
