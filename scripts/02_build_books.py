"""Phase 2: rebuild books, trades and gaps from raw files; verify the trade side convention.

    python scripts/02_build_books.py [--products BTC-USD ETH-USD]

Writes data/processed/<product>/... and reports/phase2_build.json. Raw files are
only read. The side convention found here must match ``side_convention`` in
config.yaml before any simulation will run.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from mms.book import build_product, verify_side_convention
from mms.config import load_config, path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="*")
    a = ap.parse_args()
    cfg = load_config()
    raw, proc = path(cfg, "raw"), path(cfg, "processed")
    products = a.products or [p.name[8:] for p in raw.glob("product=*")]
    report = {}
    for p in products:
        print(f"[{p}] building ...", flush=True)
        out = build_product(raw, proc, p, cfg)
        seg, gaps, ck = out["segments"], out["gaps"], out["checkpoints"]
        # side convention: sample every hour's trades against that hour's BBO
        conv = {"n": 0, "buy_at_bid": 0, "buy_at_ask": 0, "sell_at_bid": 0, "sell_at_ask": 0, "inside": 0}
        for h in sorted((proc / p).glob("date=*/hour=*")):
            tr, bbo = pd.read_parquet(h / "trades.parquet"), pd.read_parquet(h / "bbo.parquet")
            if len(tr) and len(bbo):
                r = verify_side_convention(tr, bbo)
                for k in conv:
                    conv[k] += r[k]
        maker = conv["buy_at_bid"] + conv["sell_at_ask"]
        taker = conv["buy_at_ask"] + conv["sell_at_bid"]
        frac = maker / max(maker + taker, 1)
        conv["maker_frac"] = frac
        conv["convention"] = "maker" if frac > 0.9 else "taker" if frac < 0.1 else "unclear"
        configured = cfg["products"].get(p, {}).get("side_convention", "unverified")
        report[p] = {
            "segments": int(len(seg)),
            "gaps": int(len(gaps)),
            "gap_seconds": float(gaps.duration_s.sum()) if len(gaps) else 0.0,
            "gap_reasons": gaps.reason.str.split().str[0].value_counts().to_dict() if len(gaps) else {},
            "checkpoints": int(len(ck)),
            "checkpoints_matched": int(ck.matched.sum()) if len(ck) else 0,
            "side_convention": conv,
            "configured_convention": configured,
        }
        print(json.dumps(report[p], indent=2, default=str))
        if conv["convention"] == "unclear":
            print(f"[{p}] WARNING: side convention unclear; do not simulate until resolved")
        elif configured != conv["convention"]:
            print(f"[{p}] ACTION: data says side = {conv['convention']} side; set products.{p}.side_convention "
                  f"in config.yaml (currently {configured!r})")
    rp = path(cfg, "reports") / "phase2_build.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {rp}")


if __name__ == "__main__":
    main()
