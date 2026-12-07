"""Load processed tables and build one merged, time-ordered event stream.

Event kinds, in tie-break order at equal timestamps:

    GAP (0)    book becomes invalid (start of a recorded gap)
    TRADE (1)  public trade print
    BOOK (2)   one level change
    BBO (3)    top-of-book state after a level2 message

Trades sort before book changes at the same exchange timestamp so the queue
fill model can attribute a level decrease to the trade that caused it. Times
are exchange event times (UTC ns). ``market_trades`` are delivered in 250 ms
batches, but their exchange timestamps are exact, so ordering by exchange time
is correct for fills; the delivery delay only matters for trade-derived
features, which use past windows of minutes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GAP, TRADE, BOOK, BBO = 0, 1, 2, 3


@dataclass
class MarketData:
    """Columnar market data for one product over a time range. Prices USD, sizes base units."""

    product: str
    tick: float
    bbo: pd.DataFrame          # ts_ns, seg, bid_px1.., bid_sz1.., ask_px1.., ask_sz1..
    trades: pd.DataFrame       # ts_ns, price, size, aggressor (+1 buyer-initiated, -1 seller)
    book_updates: pd.DataFrame | None   # ts_ns, seg, side, price_tick, qty, is_snapshot
    gaps: pd.DataFrame         # start_ns, end_ns

    @property
    def start_ns(self) -> int:
        return int(self.bbo.ts_ns.iloc[0])

    @property
    def end_ns(self) -> int:
        return int(self.bbo.ts_ns.iloc[-1])

    def mid(self) -> np.ndarray:
        return (self.bbo.bid_px1.to_numpy() + self.bbo.ask_px1.to_numpy()) / 2.0


def aggressor_from_side(side_raw: np.ndarray, convention: str) -> np.ndarray:
    """Convert published trade side to aggressor side (+1 buyer-initiated)."""
    if convention == "maker":
        return -side_raw.astype(np.int8)
    if convention == "taker":
        return side_raw.astype(np.int8)
    raise ValueError(f"side convention must be verified as 'maker' or 'taker', got {convention!r}")


def available_dates(processed_root: Path, product: str) -> list[str]:
    """Dates (YYYY-MM-DD) with processed data."""
    return sorted(p.name[5:] for p in (processed_root / product).glob("date=*") if p.is_dir())


def load(processed_root: Path, product: str, dates: list[str], cfg: dict,
         with_book: bool = True) -> MarketData:
    """Load processed tables for ``dates`` (inclusive) into a MarketData."""
    pdir = processed_root / product
    parts: dict[str, list[pd.DataFrame]] = {"bbo": [], "trades": [], "book_updates": []}
    names = ["bbo", "trades"] + (["book_updates"] if with_book else [])
    for d in dates:
        for h in sorted((pdir / f"date={d}").glob("hour=*")):
            for n in names:
                f = h / f"{n}.parquet"
                if f.exists():
                    parts[n].append(pd.read_parquet(f))
    bbo = pd.concat(parts["bbo"], ignore_index=True).sort_values("ts_ns", kind="stable").reset_index(drop=True)
    tr = pd.concat(parts["trades"], ignore_index=True).sort_values(["ts_ns", "trade_id"], kind="stable")
    t0, t1 = bbo.ts_ns.iloc[0], bbo.ts_ns.iloc[-1]
    tr = tr[(tr.ts_ns >= t0) & (tr.ts_ns <= t1)].reset_index(drop=True)
    conv = cfg["products"][product].get("side_convention", "unverified")
    tr["aggressor"] = aggressor_from_side(tr.side_raw.to_numpy(), conv)
    bu = None
    if with_book:
        frames = parts["book_updates"]
        first_hour = next(iter(sorted((pdir / f"date={dates[0]}").glob("hour=*"))), None)
        if first_hour is not None and (first_hour / "book_start.parquet").exists():
            bs = pd.read_parquet(first_hour / "book_start.parquet")
            frames = [bs] + frames            # state carried over from before the first loaded hour
        bu = pd.concat(frames, ignore_index=True).sort_values("ts_ns", kind="stable").reset_index(drop=True)
    gf = pdir / "gaps.parquet"
    gaps = pd.read_parquet(gf) if gf.exists() else pd.DataFrame(columns=["start_ns", "end_ns"])
    gaps = gaps[(gaps.end_ns >= t0) & (gaps.start_ns <= t1)].reset_index(drop=True)
    return MarketData(product, cfg["products"][product]["tick"], bbo, tr, bu, gaps)


@dataclass
class EventStream:
    """Merged event stream: parallel arrays ``ts`` and ``kind`` plus ``ref`` (row index into the source table)."""

    ts: np.ndarray
    kind: np.ndarray
    ref: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)


def merge_events(md: MarketData, include_book: bool = True) -> EventStream:
    """Merge gaps, trades, book changes and BBO rows into one time-ordered stream."""
    ts_parts, kind_parts, ref_parts = [], [], []

    def add(ts: np.ndarray, kind: int) -> None:
        ts_parts.append(ts.astype(np.int64))
        kind_parts.append(np.full(len(ts), kind, dtype=np.int8))
        ref_parts.append(np.arange(len(ts), dtype=np.int64))

    # a gap starts just after the last valid message of the ended segment
    add(md.gaps.start_ns.to_numpy().astype(np.int64) + 1, GAP)
    add(md.trades.ts_ns.to_numpy(), TRADE)
    if include_book and md.book_updates is not None:
        add(md.book_updates.ts_ns.to_numpy(), BOOK)
    add(md.bbo.ts_ns.to_numpy(), BBO)
    ts = np.concatenate(ts_parts)
    kind = np.concatenate(kind_parts)
    ref = np.concatenate(ref_parts)
    order = np.lexsort((ref, kind, ts))     # by ts, then kind, then source order
    return EventStream(ts[order], kind[order], ref[order])
