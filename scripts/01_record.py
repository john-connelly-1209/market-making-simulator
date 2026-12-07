"""Phase 1: record Coinbase level2 + market_trades + heartbeats to data/raw.

    python scripts/01_record.py                       # record configured products until Ctrl+C
    python scripts/01_record.py --hours 0.1           # short test recording
    python scripts/01_record.py --products BTC-USD

Run on a machine that does not sleep (see reports/phase1.md). Safe to restart:
leftover spool files from a crash are converted on startup, and new files never
overwrite old ones.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from mms.config import load_config, path
from mms.recorder import record


def disk_usage(raw_root) -> dict[str, float]:
    out = {}
    for p in raw_root.glob("product=*"):
        out[p.name[8:]] = sum(f.stat().st_size for f in p.rglob("*.parquet")) / 1e6
    return out


def keep_awake() -> None:
    """On Windows, ask the OS not to sleep while recording (closing a laptop lid may still sleep it)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    keep_awake()
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="*")
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours (default: run forever)")
    ap.add_argument("--no-checkpoints", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    raw = path(cfg, "raw")
    logs = path(cfg, "logs")
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(logs / "recorder.log"), logging.StreamHandler(sys.stdout)])
    products = a.products or cfg["recorder"]["products"]
    dur = None if a.hours is None else a.hours * 3600
    try:
        recs = asyncio.run(record(cfg, raw, products, dur, checkpoints=not a.no_checkpoints))
        for r in recs:
            logging.info("%s: %d messages, %d gap events", r.product, r.n_msgs, r.n_gaps)
    except KeyboardInterrupt:
        logging.info("stopped by user")
    for p, mb in disk_usage(raw).items():
        logging.info("disk: %s %.1f MB raw parquet", p, mb)


if __name__ == "__main__":
    main()
