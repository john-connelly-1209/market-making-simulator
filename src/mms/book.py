"""Order book reconstruction from raw level2 snapshot + incremental updates.

Prices are held as integer ticks (``round(price / tick)``) so reconstruction is
exact to the tick (one cent for BTC-USD / ETH-USD). Sizes are base units.

Processed outputs (per product, per UTC hour, under ``data/processed``):

- ``book_updates``: every level change: ts_ns, seg, side (+1 bid / -1 ask), price_tick, qty, is_snapshot
- ``bbo``: top ``levels_out`` levels after every level2 message: ts_ns, seg, bid_px1.., bid_sz1.., ask_px1.., ask_sz1..
- ``trades``: ts_ns, recv_ns, trade_id, price, size, side_raw (+1 'BUY' / -1 'SELL' as published)
- ``segments`` (per product, all time): continuous valid-book periods; gaps lie between them
- ``checkpoints``: independent-snapshot comparisons
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sortedcontainers import SortedDict

from .config import iso_to_ns

BID, ASK = 1, -1


class OrderBook:
    """Price-level order book keyed by integer ticks. Sizes in base units."""

    def __init__(self, tick: float) -> None:
        self.tick = tick
        self.bids: SortedDict = SortedDict()   # key -tick so index 0 is best bid
        self.asks: SortedDict = SortedDict()   # key tick so index 0 is best ask

    def to_tick(self, price: float | str) -> int:
        """USD price -> integer ticks."""
        return int(round(float(price) / self.tick))

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()

    def set_level(self, side: int, tick: int, qty: float) -> float:
        """Set size at a level (qty 0 removes it). Returns the previous size."""
        d, k = (self.bids, -tick) if side == BID else (self.asks, tick)
        prev = d.get(k, 0.0)
        if qty <= 0.0:
            d.pop(k, None)
        else:
            d[k] = qty
        return prev

    def size_at(self, side: int, tick: int) -> float:
        """Displayed size (base units) at a price level."""
        return (self.bids.get(-tick, 0.0) if side == BID else self.asks.get(tick, 0.0))

    def best_bid_tick(self) -> int | None:
        return -self.bids.keys()[0] if self.bids else None

    def best_ask_tick(self) -> int | None:
        return self.asks.keys()[0] if self.asks else None

    def top(self, side: int, n: int) -> list[tuple[int, float]]:
        """Top ``n`` levels as (tick, size), best first."""
        if side == BID:
            return [(-k, v) for k, v in islice(self.bids.items(), n)]
        return list(islice(self.asks.items(), n))

    def mid(self) -> float | None:
        """Mid price in USD."""
        b, a = self.best_bid_tick(), self.best_ask_tick()
        if b is None or a is None:
            return None
        return (b + a) * self.tick / 2.0

    def crossed(self) -> bool:
        b, a = self.best_bid_tick(), self.best_ask_tick()
        return b is not None and a is not None and b >= a


def parse_side(s: str) -> int:
    s = s.lower()
    if s in ("bid", "buy"):
        return BID
    if s in ("offer", "ask", "sell"):
        return ASK
    raise ValueError(f"unknown side {s!r}")


@dataclass
class Segment:
    seg: int
    conn_id: str
    start_ns: int
    end_ns: int
    end_reason: str = "open"
    n_msgs: int = 0


@dataclass
class BookBuilder:
    """Stream raw messages (in receive order) into processed tables.

    A segment starts at each level2 snapshot on a main (non-checkpoint)
    connection and ends at a sequence gap, a new connection, or end of data.
    Outside segments the book is not valid and no ``bbo`` rows are written.
    """

    tick: float
    levels_out: int = 5
    checkpoint_levels: int = 10
    checkpoint_window_ns: int = 2_000_000_000

    def __post_init__(self) -> None:
        self.book = OrderBook(self.tick)
        self.seg = -1
        self.valid = False
        self.conn_id: str | None = None
        self.last_seq: int | None = None
        self.last_ts = 0
        self.segments: list[Segment] = []
        self.seen_trades: set[int] = set()
        self.max_trade_id = -1
        self._recent: deque = deque()          # (ts, top-N signature) of main book
        self._pending_ckpt: list[dict] = []
        self.checkpoints: list[dict] = []
        self.reset_outputs()

    def reset_outputs(self) -> None:
        self.upd: dict[str, list] = {k: [] for k in ("ts_ns", "seg", "side", "price_tick", "qty", "is_snapshot")}
        self.bbo: list[tuple] = []
        self.trd: dict[str, list] = {k: [] for k in ("ts_ns", "recv_ns", "trade_id", "price", "size", "side_raw")}

    # ------------------------------------------------------------------------------
    def _end_segment(self, reason: str) -> None:
        if self.valid and self.segments:
            s = self.segments[-1]
            s.end_ns = self.last_ts
            s.end_reason = reason
        self.valid = False

    def process(self, recv_ns: int, conn_id: str, seq: int, raw: str) -> None:
        """Consume one raw message."""
        if conn_id.startswith("ckpt-"):
            self._process_checkpoint(recv_ns, raw)
            return
        if conn_id != self.conn_id:
            self._end_segment("conn_end")
            self.conn_id, self.last_seq = conn_id, None
        if seq >= 0:
            if self.last_seq is not None and seq != self.last_seq + 1:
                self._end_segment(f"seq_gap {self.last_seq}->{seq}")
            self.last_seq = seq
        try:
            m = json.loads(raw)
        except ValueError:
            self._end_segment("unparseable")
            return
        ch = m.get("channel")
        if ch == "l2_data":
            self._process_l2(m)
        elif ch == "market_trades":
            self._process_trades(m, recv_ns)

    def _process_l2(self, m: dict) -> None:
        for ev in m.get("events", []):
            snap = ev.get("type") == "snapshot"
            ups = ev.get("updates", [])
            if not ups:
                continue
            ts = max(iso_to_ns(u["event_time"]) for u in ups)
            if snap:
                self._end_segment("resnapshot")
                self.book.clear()
                self.seg += 1
                self.valid = True
                self.last_ts = ts
                self.segments.append(Segment(self.seg, self.conn_id or "", ts, ts))
                self._recent.clear()
            elif not self.valid:
                continue
            ts = max(ts, self.last_ts)            # keep time monotone within a segment
            self.last_ts = ts
            for u in ups:
                side = parse_side(u["side"])
                tk = self.book.to_tick(u["price_level"])
                q = float(u["new_quantity"])
                self.book.set_level(side, tk, q)
                self.upd["ts_ns"].append(ts)
                self.upd["seg"].append(self.seg)
                self.upd["side"].append(side)
                self.upd["price_tick"].append(tk)
                self.upd["qty"].append(q)
                self.upd["is_snapshot"].append(snap)
            self.segments[-1].n_msgs += 1
            self.segments[-1].end_ns = ts
            self._emit_bbo(ts)

    def _emit_bbo(self, ts: int) -> None:
        n = self.levels_out
        bids = self.book.top(BID, n)
        asks = self.book.top(ASK, n)
        if not bids or not asks:
            return
        row = [ts, self.seg]
        t = self.tick
        row += [round(b[0] * t, 10) for b in bids] + [np.nan] * (n - len(bids))
        row += [b[1] for b in bids] + [0.0] * (n - len(bids))
        row += [round(a[0] * t, 10) for a in asks] + [np.nan] * (n - len(asks))
        row += [a[1] for a in asks] + [0.0] * (n - len(asks))
        self.bbo.append(tuple(row))
        # signature for checkpoint comparison
        sig = (tuple(self.book.top(BID, self.checkpoint_levels)), tuple(self.book.top(ASK, self.checkpoint_levels)))
        self._recent.append((ts, sig))
        while self._recent and self._recent[0][0] < ts - 2 * self.checkpoint_window_ns:
            self._recent.popleft()
        still = []
        for ck in self._pending_ckpt:
            if not ck["matched"] and sig == ck["sig"]:
                ck["matched"] = True
                ck["match_dt_ns"] = ts - ck["ts_ns"]
            if ts <= ck["ts_ns"] + self.checkpoint_window_ns and not ck["matched"]:
                still.append(ck)
            else:
                self.checkpoints.append(ck)
        self._pending_ckpt = still

    def _process_trades(self, m: dict, recv_ns: int) -> None:
        for ev in m.get("events", []):
            for t in ev.get("trades", []):
                tid = int(t["trade_id"])
                if tid in self.seen_trades:
                    continue
                self.seen_trades.add(tid)
                self.max_trade_id = max(self.max_trade_id, tid)
                self.trd["ts_ns"].append(iso_to_ns(t["time"]))
                self.trd["recv_ns"].append(recv_ns)
                self.trd["trade_id"].append(tid)
                self.trd["price"].append(float(t["price"]))
                self.trd["size"].append(float(t["size"]))
                self.trd["side_raw"].append(BID if t["side"].upper() == "BUY" else ASK)
        if len(self.seen_trades) > 500_000:
            cut = self.max_trade_id - 100_000
            self.seen_trades = {x for x in self.seen_trades if x > cut}

    def _process_checkpoint(self, recv_ns: int, raw: str) -> None:
        try:
            m = json.loads(raw)
        except ValueError:
            return
        if m.get("channel") != "l2_data":
            return
        for ev in m.get("events", []):
            if ev.get("type") != "snapshot":
                continue
            ob = OrderBook(self.tick)
            ups = ev.get("updates", [])
            for u in ups:
                ob.set_level(parse_side(u["side"]), ob.to_tick(u["price_level"]), float(u["new_quantity"]))
            ts = max(iso_to_ns(u["event_time"]) for u in ups) if ups else 0
            sig = (tuple(ob.top(BID, self.checkpoint_levels)), tuple(ob.top(ASK, self.checkpoint_levels)))
            ck = {"ts_ns": ts, "recv_ns": recv_ns, "seg": self.seg if self.valid else -1,
                  "sig": sig, "matched": False, "match_dt_ns": None}
            for rts, rsig in self._recent:
                if abs(rts - ts) <= self.checkpoint_window_ns and rsig == sig:
                    ck["matched"] = True
                    ck["match_dt_ns"] = rts - ts
                    break
            if ck["matched"] or not self.valid:
                self.checkpoints.append(ck)
            else:
                self._pending_ckpt.append(ck)

    # ------------------------------------------------------------------------------
    def finish(self) -> None:
        """Close the open segment at end of data."""
        self._end_segment("end_of_data")
        self.checkpoints.extend(self._pending_ckpt)
        self._pending_ckpt = []

    def tables(self) -> dict[str, pd.DataFrame]:
        """Return accumulated output tables and clear the buffers."""
        n = self.levels_out
        cols = (["ts_ns", "seg"] + [f"bid_px{i}" for i in range(1, n + 1)] + [f"bid_sz{i}" for i in range(1, n + 1)]
                + [f"ask_px{i}" for i in range(1, n + 1)] + [f"ask_sz{i}" for i in range(1, n + 1)])
        out = {
            "book_updates": pd.DataFrame(self.upd).astype(
                {"ts_ns": "int64", "seg": "int32", "side": "int8", "price_tick": "int64", "qty": "float64", "is_snapshot": "bool"}),
            "bbo": pd.DataFrame(self.bbo, columns=cols).astype({"ts_ns": "int64", "seg": "int32"}),
            "trades": pd.DataFrame(self.trd).astype(
                {"ts_ns": "int64", "recv_ns": "int64", "trade_id": "int64", "price": "float64", "size": "float64", "side_raw": "int8"}),
        }
        self.reset_outputs()
        return out

    def segments_frame(self) -> pd.DataFrame:
        return pd.DataFrame([s.__dict__ for s in self.segments],
                            columns=["seg", "conn_id", "start_ns", "end_ns", "end_reason", "n_msgs"])

    def checkpoints_frame(self) -> pd.DataFrame:
        rows = [{k: v for k, v in c.items() if k != "sig"} for c in self.checkpoints]
        return pd.DataFrame(rows, columns=["ts_ns", "recv_ns", "seg", "matched", "match_dt_ns"])


# ---------------------------------------------------------------------------------
# Raw file iteration and the build driver
# ---------------------------------------------------------------------------------

def raw_files(raw_root: Path, product: str) -> list[Path]:
    """All raw Parquet files for a product."""
    return sorted((raw_root / f"product={product}").glob("date=*/*.parquet"))


def iter_raw_hours(raw_root: Path, product: str) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield (hour_key, raw rows sorted by receive time) for each recorded hour."""
    groups: dict[str, list[Path]] = {}
    for f in raw_files(raw_root, product):
        hk = f.stem.split("_")[1]
        groups.setdefault(hk, []).append(f)
    for hk in sorted(groups):
        df = pd.concat([pq.read_table(f).to_pandas() for f in groups[hk]], ignore_index=True)
        df = df.sort_values(["recv_ns", "conn_id", "sequence_num"], kind="stable").reset_index(drop=True)
        yield hk, df


def build_product(raw_root: Path, out_root: Path, product: str, cfg: dict) -> dict[str, pd.DataFrame]:
    """Rebuild all processed tables for ``product`` from raw files alone.

    Writes ``out_root/product/date=D/hour=HH/{book_updates,bbo,trades}.parquet`` plus
    ``segments.parquet``, ``gaps.parquet`` and ``checkpoints.parquet`` at product level.
    """
    pc = cfg["products"][product]
    bc = cfg["book"]
    b = BookBuilder(pc["tick"], bc["levels_out"], bc["checkpoint_levels"], bc["checkpoint_window_ms"] * 1_000_000)
    pdir = out_root / product
    for hk, df in iter_raw_hours(raw_root, product):
        _write_book_start(pdir, hk, b)
        for r in df.itertuples(index=False):
            b.process(r.recv_ns, r.conn_id, r.sequence_num, r.raw)
        _write_hour(pdir, hk, b.tables())
    b.finish()
    seg = b.segments_frame()
    gaps = gaps_from_segments(seg)
    ck = b.checkpoints_frame()
    pdir.mkdir(parents=True, exist_ok=True)
    seg.to_parquet(pdir / "segments.parquet", index=False)
    gaps.to_parquet(pdir / "gaps.parquet", index=False)
    ck.to_parquet(pdir / "checkpoints.parquet", index=False)
    return {"segments": seg, "gaps": gaps, "checkpoints": ck}


def _write_book_start(pdir: Path, hk: str, b: BookBuilder) -> None:
    """Full book at the start of an hour, so a day can be loaded without replaying earlier days."""
    d = pdir / f"date={hk[:10]}" / f"hour={hk[11:13]}"
    d.mkdir(parents=True, exist_ok=True)
    rows = {"ts_ns": [], "seg": [], "side": [], "price_tick": [], "qty": [], "is_snapshot": []}
    if b.valid:
        for side in (BID, ASK):
            for tk, q in b.book.top(side, 10**9):
                rows["ts_ns"].append(b.last_ts)
                rows["seg"].append(b.seg)
                rows["side"].append(side)
                rows["price_tick"].append(tk)
                rows["qty"].append(q)
                rows["is_snapshot"].append(True)
    pd.DataFrame(rows).astype({"ts_ns": "int64", "seg": "int32", "side": "int8", "price_tick": "int64",
                               "qty": "float64", "is_snapshot": "bool"}).to_parquet(
        d / "book_start.parquet", index=False, compression="zstd")


def _write_hour(pdir: Path, hk: str, tabs: dict[str, pd.DataFrame]) -> None:
    d = pdir / f"date={hk[:10]}" / f"hour={hk[11:13]}"
    d.mkdir(parents=True, exist_ok=True)
    for name, df in tabs.items():
        if name == "trades":
            df = df.sort_values(["ts_ns", "trade_id"], kind="stable")
        df.to_parquet(d / f"{name}.parquet", index=False, compression="zstd")


def gaps_from_segments(seg: pd.DataFrame) -> pd.DataFrame:
    """Gap intervals (book invalid) between consecutive segments, UTC ns."""
    rows = []
    s = seg.sort_values("seg").reset_index(drop=True)
    for i in range(1, len(s)):
        rows.append({"start_ns": int(s.end_ns[i - 1]), "end_ns": int(s.start_ns[i]),
                     "reason": s.end_reason[i - 1], "duration_s": (s.start_ns[i] - s.end_ns[i - 1]) / 1e9})
    return pd.DataFrame(rows, columns=["start_ns", "end_ns", "reason", "duration_s"])


def verify_side_convention(trades: pd.DataFrame, bbo: pd.DataFrame) -> dict:
    """Infer what ``side`` in market_trades means by comparing prints to the prevailing BBO.

    For each trade, take the last BBO strictly before the trade time. A print at or
    below the bid was a seller hitting the bid (taker SELL); at or above the ask, a
    buyer lifting it (taker BUY). If 'BUY' prints sit at the bid, ``side`` is the
    maker side. Returns counts and the inferred convention ('maker' / 'taker' / 'unclear').
    """
    b = bbo.sort_values("ts_ns")
    idx = np.searchsorted(b.ts_ns.to_numpy(), trades.ts_ns.to_numpy(), side="left") - 1
    ok = idx >= 0
    t = trades[ok]
    bid = b.bid_px1.to_numpy()[idx[ok]]
    ask = b.ask_px1.to_numpy()[idx[ok]]
    at_bid = t.price.to_numpy() <= bid
    at_ask = t.price.to_numpy() >= ask
    buy = t.side_raw.to_numpy() == BID
    res = {
        "n": int(len(t)),
        "buy_at_bid": int((buy & at_bid).sum()), "buy_at_ask": int((buy & at_ask).sum()),
        "sell_at_bid": int((~buy & at_bid).sum()), "sell_at_ask": int((~buy & at_ask).sum()),
        "inside": int((~at_bid & ~at_ask).sum()),
    }
    maker = res["buy_at_bid"] + res["sell_at_ask"]
    taker = res["buy_at_ask"] + res["sell_at_bid"]
    tot = max(maker + taker, 1)
    res["maker_frac"] = maker / tot
    res["convention"] = "maker" if maker / tot > 0.9 else "taker" if taker / tot > 0.9 else "unclear"
    return res
