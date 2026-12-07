"""Synthetic market that emits Coinbase Advanced Trade-format raw messages.

Used by tests (and for pipeline smoke tests), never as research data. The
market has a latent 'true' price; fast market makers re-centre the book on it
immediately, noise takers hit the touch at random, and informed takers trade
in the direction of the future true price, some arriving shortly after a move
(so slow quotes get picked off). The published ``side`` of a trade is the
maker side, matching what was observed live on 2026-10-03.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .config import NS

T0_NS = 1_780_000_000 * NS     # arbitrary fixed start (2026-05-28 UTC), on an hour boundary multiple of 1 s


def _iso(ns: int) -> str:
    s, frac = divmod(ns, NS)
    import time as _t
    return _t.strftime("%Y-%m-%dT%H:%M:%S", _t.gmtime(s)) + f".{frac:09d}Z"


@dataclass
class SyntheticMarket:
    seed: int = 0
    tick: float = 0.01
    start_price: float = 100.0
    step_ms: int = 50
    sigma_ticks: float = 0.35        # true price std per step, ticks
    jump_prob: float = 0.004
    jump_ticks: float = 6.0
    noise_rate: float = 0.25         # noise taker probability per step
    informed_rate: float = 0.08      # informed taker probability per step
    informed_lead_steps: int = 40    # informed traders see the true price this many steps ahead
    levels: int = 15
    product: str = "SYN-USD"
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def generate(self, seconds: float, conn_id: str = "SYN-conn0", t0_ns: int = T0_NS,
                 drop_seq: int | None = None, reconnect_at_s: float | None = None) -> list[tuple[int, str, str]]:
        """Return raw rows (recv_ns, conn_id, raw_json) for ``seconds`` of market.

        drop_seq: omit the message with this sequence number (to test gap detection).
        reconnect_at_s: start a new connection (with fresh snapshot) at this time.
        """
        rng = self.rng
        n = int(seconds * 1000 / self.step_ms)
        steps = rng.normal(0, self.sigma_ticks, n)
        jumps = rng.random(n) < self.jump_prob
        steps[jumps] += rng.choice([-1, 1], jumps.sum()) * self.jump_ticks
        true = self.start_price / self.tick + np.cumsum(steps)
        bids: dict[int, float] = {}
        asks: dict[int, float] = {}
        rows: list[tuple[int, str, str]] = []
        seq = 0
        trade_id = 1
        pending_informed: list[tuple[int, int]] = []    # (step, side)
        conn = conn_id

        def emit(t_ns: int, msg: dict) -> None:
            nonlocal seq
            msg["sequence_num"] = seq
            msg["timestamp"] = _iso(t_ns + 300_000)
            if seq != drop_seq:
                rows.append((t_ns + 2_000_000, conn, json.dumps(msg, separators=(",", ":"))))
            seq += 1

        def px(tk: int) -> str:
            return f"{tk * self.tick:.2f}"

        def snapshot(t_ns: int) -> None:
            ups = [{"side": "bid", "event_time": _iso(t_ns), "price_level": px(k), "new_quantity": f"{v:.8f}"}
                   for k, v in sorted(bids.items(), reverse=True)]
            ups += [{"side": "offer", "event_time": _iso(t_ns), "price_level": px(k), "new_quantity": f"{v:.8f}"}
                    for k, v in sorted(asks.items())]
            emit(t_ns, {"channel": "l2_data", "client_id": "", "events": [
                {"type": "snapshot", "product_id": self.product, "updates": ups}]})
            emit(t_ns, {"channel": "subscriptions", "events": [{"subscriptions": {"level2": [self.product]}}]})

        def size() -> float:
            return round(float(rng.exponential(1.0)) + 0.01, 8)

        def recentre(i: int, ups: list) -> tuple[int, int]:
            tv = true[i]
            bb = int(np.floor(tv - 0.5))
            ba = bb + (1 if rng.random() < 0.7 else 2)
            for k in [k for k in bids if k > bb or k < bb - self.levels]:
                del bids[k]
                ups.append(("bid", k, 0.0))
            for k in [k for k in asks if k < ba or k > ba + self.levels]:
                del asks[k]
                ups.append(("offer", k, 0.0))
            for j in range(self.levels):
                if bb - j not in bids:
                    bids[bb - j] = size()
                    ups.append(("bid", bb - j, bids[bb - j]))
                if ba + j not in asks:
                    asks[ba + j] = size()
                    ups.append(("offer", ba + j, asks[ba + j]))
            return bb, ba

        def take(side: int, qty: float, ups: list, trades: list, t_ns: int) -> None:
            nonlocal trade_id
            book = asks if side > 0 else bids
            while qty > 1e-9 and book:
                k = min(book) if side > 0 else max(book)
                q = min(qty, book[k])
                book[k] = round(book[k] - q, 8)
                qty -= q
                trades.append({"product_id": self.product, "trade_id": str(trade_id), "price": px(k),
                               "size": f"{q:.8f}", "time": _iso(t_ns),
                               "side": "SELL" if side > 0 else "BUY"})   # maker side
                trade_id += 1
                if book[k] <= 1e-9:
                    del book[k]
                    ups.append(("offer" if side > 0 else "bid", k, 0.0))
                else:
                    ups.append(("offer" if side > 0 else "bid", k, book[k]))

        recentre(0, [])
        snapshot(t0_ns)
        reconnect_step = None if reconnect_at_s is None else int(reconnect_at_s * 1000 / self.step_ms)
        for i in range(1, n):
            t_ns = t0_ns + i * self.step_ms * 1_000_000
            if reconnect_step is not None and i == reconnect_step:
                conn, seq = conn + "-r", 0
                snapshot(t_ns)
                continue
            ups: list = []
            trades: list = []
            prev_mid2 = (max(bids) + min(asks)) if bids and asks else None
            bb, ba = recentre(i, ups)
            if ups:                                   # fast makers re-centre first ...
                emit(t_ns, {"channel": "l2_data", "events": [{"type": "update", "product_id": self.product, "updates": [
                    {"side": s, "event_time": _iso(t_ns), "price_level": px(k), "new_quantity": f"{q:.8f}"}
                    for s, k, q in ups]}]})
            ups = []
            t_ns += 1_000_000                         # ... then takers arrive 1 ms later
            if prev_mid2 is not None and (bb + ba) != prev_mid2:
                # informed takers chase the move shortly after the book re-centres
                if rng.random() < 0.5:
                    d = int(rng.integers(1, 10))
                    pending_informed.append((i + d, 1 if (bb + ba) > prev_mid2 else -1))
            for (st, sd) in [p for p in pending_informed if p[0] == i]:
                take(sd, size(), ups, trades, t_ns)
            pending_informed = [p for p in pending_informed if p[0] > i]
            if rng.random() < self.noise_rate:
                take(1 if rng.random() < 0.5 else -1, size() * 0.5, ups, trades, t_ns)
            if rng.random() < self.informed_rate:
                fut = true[min(i + self.informed_lead_steps, n - 1)]
                take(1 if fut > true[i] else -1, size(), ups, trades, t_ns)
            if rng.random() < 0.3:                      # random size changes away from the touch
                book, nm = (bids, "bid") if rng.random() < 0.5 else (asks, "offer")
                if book:
                    k = list(book)[int(rng.integers(0, len(book)))]
                    book[k] = size()
                    ups.append((nm, k, book[k]))
            if trades:
                emit(t_ns, {"channel": "market_trades", "events": [{"type": "update", "trades": trades[::-1]}]})
            if ups:
                emit(t_ns, {"channel": "l2_data", "events": [{"type": "update", "product_id": self.product, "updates": [
                    {"side": s, "event_time": _iso(t_ns), "price_level": px(k), "new_quantity": f"{q:.8f}"}
                    for s, k, q in ups]}]})
            if i % 20 == 0:
                emit(t_ns, {"channel": "heartbeats", "events": [{"heartbeat_counter": i}]})
        self.final_bids, self.final_asks = dict(bids), dict(asks)
        return rows


def synthetic_config(base: dict, product: str = "SYN-USD", tick: float = 0.01) -> dict:
    """Copy of ``base`` config with a synthetic product added (maker-side trade convention)."""
    import copy
    cfg = copy.deepcopy(base)
    cfg["products"][product] = {"tick": tick, "order_size": 0.1, "q_max": 1.0, "side_convention": "maker"}
    return cfg
