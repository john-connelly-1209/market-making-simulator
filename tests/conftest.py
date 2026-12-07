from __future__ import annotations

import json
from pathlib import Path

import pytest

from mms.book import build_product
from mms.config import load_config
from mms.events import available_dates, load
from mms.recorder import hour_key, spool_to_parquet
from mms.synthetic import SyntheticMarket, synthetic_config

PRODUCT = "SYN-USD"


def write_raw(rows, raw_root: Path, product: str = PRODUCT, run: str = "test") -> None:
    """Store raw rows exactly as the recorder does: hourly spool -> Parquet."""
    by_hour: dict[str, list] = {}
    for r in rows:
        by_hour.setdefault(hour_key(r[0]), []).append(r)
    spool_dir = raw_root / "_spool" / product
    spool_dir.mkdir(parents=True, exist_ok=True)
    for hk, rs in by_hour.items():
        sp = spool_dir / f"{hk}_{run}.jsonl"
        with open(sp, "w", encoding="utf-8") as f:
            for recv, conn, msg in rs:
                f.write(json.dumps({"recv_ns": recv, "conn_id": conn, "msg": msg}) + "\n")
        spool_to_parquet(sp, raw_root, product)


@pytest.fixture(scope="session")
def cfg():
    return synthetic_config(load_config())


@pytest.fixture(scope="session")
def synth(tmp_path_factory, cfg):
    """20 minutes of synthetic market, recorded and processed through the real pipeline."""
    root = tmp_path_factory.mktemp("synth")
    mkt = SyntheticMarket(seed=1)
    rows = mkt.generate(1200)
    write_raw(rows, root / "raw")
    build_product(root / "raw", root / "processed", PRODUCT, cfg)
    dates = available_dates(root / "processed", PRODUCT)
    md = load(root / "processed", PRODUCT, dates, cfg)
    return {"root": root, "market": mkt, "rows": rows, "md": md, "dates": dates}
