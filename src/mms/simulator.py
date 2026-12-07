"""Event-driven market-making simulator (README 6).

Timeline for one quote:

    decision at t_d  ->  strategy sees state as of t_d  ->  quote live at t_d + L

Decisions happen every ``refresh_ms`` and, optionally, whenever the mid moves.
A replacement keeps queue position if the price on that side is unchanged.
Quotes are post-only: a quote that would cross the book when it goes live is
rejected (that side has no order until the next decision). During recorded
gaps all quotes are cancelled and no decisions are made.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .accounting import Account, decompose
from .config import NS
from .events import BBO, BOOK, GAP, TRADE, MarketData, merge_events
from .features import imbalance, microprice
from .fills import FillModel, Order
from .strategies.base import MarketState, Quotes, Strategy

HOUR_NS = 3600 * NS
INF = 1 << 62
EDGE_NS = 5 * NS          # an hour missing at most this much data at an end still counts as whole


@dataclass
class SimParams:
    latency_ms: float = 100.0
    refresh_ms: float = 250.0
    requote_on_mid_move: bool = True
    horizon_s: float = 10.0               # decomposition horizon for adverse selection
    maker_bp: float = 0.0
    taker_bp: float = 0.0
    hard_stop_usd: float | None = None
    hard_stop_cooldown_s: float = 60.0
    imbalance_levels: tuple = (1, 5)

    @classmethod
    def from_config(cls, cfg: dict, fee_scenario: str = "zero", latency_ms: float | None = None) -> "SimParams":
        s, fees = cfg["simulator"], cfg["fees"][fee_scenario]
        return cls(latency_ms=s["latency_ms"] if latency_ms is None else latency_ms, refresh_ms=s["refresh_ms"],
                   requote_on_mid_move=s["requote_on_mid_move"], horizon_s=s["decomposition_horizon_s"],
                   maker_bp=fees["maker_bp"], taker_bp=fees["taker_bp"], hard_stop_usd=cfg["risk"]["hard_stop_usd"],
                   hard_stop_cooldown_s=cfg["risk"]["hard_stop_cooldown_s"],
                   imbalance_levels=tuple(cfg["features"]["imbalance_levels"]))


@dataclass
class SimResult:
    fills: pd.DataFrame             # per fill, with decomposition columns
    totals: dict                    # spread, adverse, inventory, fees, total (USD)
    hourly: pd.DataFrame            # hour_ns (hour start), pnl (USD) over whole clock hours
    inventory_path: pd.DataFrame    # ts_ns, inventory (base units) after each change
    start_ns: int
    end_ns: int
    n_decisions: int
    n_rejects: int
    quoting_s: float                # seconds with the book valid (quoting allowed)
    params: dict = field(default_factory=dict)


def _calib_lookup(calib: dict | None):
    if calib is None:
        return None, None, None, None, None
    s = calib["sigma"]
    it = calib["intensity"]
    return (s.ts_ns.to_numpy(), s.sigma.to_numpy(), it.valid_from_ns.to_numpy(), it.A.to_numpy(), it.k.to_numpy())


def simulate(md: MarketData, strategy: Strategy, fill_model: FillModel, sp: SimParams,
             order_size: float, q_max: float, calib: dict | None = None) -> SimResult:
    """Run one strategy over ``md``. Prices USD, sizes base units, times UTC ns."""
    use_book = fill_model.name == "queue"
    ev = merge_events(md, include_book=use_book)
    tick = md.tick
    lat = int(sp.latency_ms * 1e6)
    refresh = int(sp.refresh_ms * 1e6)
    horizon = int(sp.horizon_s * NS)

    # --- columnar inputs --------------------------------------------------------------
    b = md.bbo
    b_ts = b.ts_ns.to_numpy()
    b_seg = b.seg.to_numpy()
    bid1, ask1 = b.bid_px1.to_numpy(), b.ask_px1.to_numpy()
    bsz1, asz1 = b.bid_sz1.to_numpy(), b.ask_sz1.to_numpy()
    mids = (bid1 + ask1) / 2.0
    micro = microprice(b)
    imbs = {n: imbalance(b, n) for n in sp.imbalance_levels}
    bid1_t = np.rint(bid1 / tick).astype(np.int64)
    ask1_t = np.rint(ask1 / tick).astype(np.int64)
    tr = md.trades
    t_px_t = np.rint(tr.price.to_numpy() / tick).astype(np.int64)
    t_sz = tr["size"].to_numpy()
    t_agg = tr.aggressor.to_numpy()
    if use_book:
        bu = md.book_updates
        u_side, u_tick = bu.side.to_numpy(), bu.price_tick.to_numpy()
        u_qty, u_snap, u_seg = bu.qty.to_numpy(), bu.is_snapshot.to_numpy(), bu.seg.to_numpy()
    sig_ts, sig_v, ak_ts, A_v, k_v = _calib_lookup(calib)

    acct = Account(sp.maker_bp, sp.taker_bp)
    levels = {1: {}, -1: {}}            # displayed size by tick (queue model only)
    prev_snap, prev_useg = False, -1
    orders: dict[int, Order | None] = {1: None, -1: None}
    inflight: deque = deque()
    valid = False
    cur = -1
    cur_seg = -1
    dead_seg = -2
    next_dec = INF
    last_dec_mid = math.nan
    n_dec = n_rej = 0
    cooldown_until = 0
    flat_equity = 0.0
    inv_path = [(int(b_ts[0]), 0.0)]
    hour_marks: list[tuple[int, float]] = []
    next_hour = (int(b_ts[0]) // HOUR_NS + 1) * HOUR_NS
    if int(b_ts[0]) - (next_hour - HOUR_NS) <= EDGE_NS:     # data starts at the top of the hour: count it
        hour_marks.append((next_hour - HOUR_NS, 0.0))
    quoting_ns = 0
    valid_since = 0

    def state_at(t: int) -> MarketState:
        sg = A = k = math.nan
        if sig_ts is not None:
            j = np.searchsorted(sig_ts, t, side="right") - 1
            if j >= 0:
                sg = sig_v[j]
            j = np.searchsorted(ak_ts, t, side="right") - 1
            if j >= 0:
                A, k = A_v[j], k_v[j]
        return MarketState(t, bid1[cur], ask1[cur], bsz1[cur], asz1[cur], mids[cur], micro[cur],
                           {n: imbs[n][cur] for n in imbs}, sg, A, k, acct.inventory, tick, order_size, q_max)

    def decide(t: int) -> None:
        nonlocal next_dec, last_dec_mid, n_dec
        q = None if t < cooldown_until else strategy.quote(state_at(t))
        inflight.append((t + lat, q))
        last_dec_mid = mids[cur]
        next_dec = t + refresh
        n_dec += 1

    def activate(live: int, q: Quotes | None) -> None:
        nonlocal n_rej
        for side in (1, -1):
            px = None if q is None else (q.bid if side > 0 else q.ask)
            sz = 0.0 if q is None else (q.bid_size if side > 0 else q.ask_size)
            if px is None or sz <= 0 or not math.isfinite(px):
                orders[side] = None
                continue
            pt = math.floor(px / tick + 1e-9) if side > 0 else math.ceil(px / tick - 1e-9)
            if (side > 0 and pt >= ask1_t[cur]) or (side < 0 and pt <= bid1_t[cur]):
                orders[side] = None          # post-only reject
                n_rej += 1
                continue
            o = orders[side]
            if o is not None and o.price_tick == pt:
                o.size = sz                  # same price: keep queue position
                continue
            o = Order(side, pt, sz, live)
            if use_book:
                lvl = levels[side].get(pt, 0.0)
            else:
                lvl = (bsz1[cur] if pt == bid1_t[cur] else 0.0) if side > 0 else (asz1[cur] if pt == ask1_t[cur] else 0.0)
            fill_model.on_place(o, lvl)
            orders[side] = o

    def cancel_all() -> None:
        orders[1] = orders[-1] = None
        inflight.clear()

    ts_arr, kind_arr, ref_arr = ev.ts, ev.kind, ev.ref
    for i in range(len(ts_arr)):
        t = int(ts_arr[i])
        # timers due at or before t: activations and scheduled decisions, in time order
        while True:
            ta = inflight[0][0] if inflight else INF
            td = next_dec if valid else INF
            if ta > t and td > t:
                break
            if ta <= td:
                live, q = inflight.popleft()
                if valid:
                    activate(live, q)
            else:
                decide(td)
        while t >= next_hour:
            if cur >= 0:
                hour_marks.append((next_hour, acct.equity(mids[cur])))
            next_hour += HOUR_NS

        k = kind_arr[i]
        r = int(ref_arr[i])
        if k == TRADE:
            for side in (1, -1):
                o = orders[side]
                if o is None:
                    continue
                qty = fill_model.on_trade(o, t, int(t_px_t[r]), float(t_sz[r]), int(t_agg[r]))
                if qty <= 0:
                    continue
                room = q_max - acct.inventory if side > 0 else q_max + acct.inventory
                qty = min(qty, max(room, 0.0))
                if qty <= 1e-12:
                    continue
                acct.fill(t, side, o.price_tick * tick, qty, float(mids[cur]))
                inv_path.append((t, acct.inventory))
                o.size -= qty
                if o.size <= 1e-12:
                    orders[side] = None
                if abs(acct.inventory) < 1e-12:
                    flat_equity = acct.equity(mids[cur])
        elif k == BOOK:
            sd, tk, qn = int(u_side[r]), int(u_tick[r]), float(u_qty[r])
            snap, useg = bool(u_snap[r]), int(u_seg[r])
            if snap and (not prev_snap or useg != prev_useg):
                levels[1].clear()
                levels[-1].clear()
            prev_snap, prev_useg = snap, useg
            lv = levels[sd]
            prev = lv.get(tk, 0.0)
            if qn > 0:
                lv[tk] = qn
            else:
                lv.pop(tk, None)
            o = orders[sd]
            if o is not None and o.price_tick == tk and t >= o.live_ns:
                fill_model.on_level_change(o, t, prev, qn)
        elif k == BBO:
            cur = r
            if b_seg[r] == dead_seg:
                continue                     # stale row from a segment that already ended
            if not valid or b_seg[r] != cur_seg:
                valid, cur_seg = True, int(b_seg[r])
                valid_since = t
                cancel_all()
                decide(t)
            elif sp.requote_on_mid_move and mids[r] != last_dec_mid:
                decide(t)
            if sp.hard_stop_usd is not None and abs(acct.inventory) > 1e-12:
                if acct.equity(mids[r]) - flat_equity < -sp.hard_stop_usd:
                    side = -1 if acct.inventory > 0 else 1
                    px = bid1[r] if side < 0 else ask1[r]
                    acct.fill(t, side, float(px), abs(acct.inventory), float(mids[r]), taker=True)
                    inv_path.append((t, acct.inventory))
                    flat_equity = acct.equity(mids[r])
                    cancel_all()
                    cooldown_until = t + int(sp.hard_stop_cooldown_s * NS)
        elif k == GAP:
            if valid:
                quoting_ns += t - valid_since
                dead_seg = cur_seg
            valid = False
            cancel_all()

    end_ns = int(b_ts[-1])
    if valid:
        quoting_ns += end_ns - valid_since
    fills, totals = decompose(acct.fills_frame(), b_ts, mids, end_ns, horizon)
    totals["cash"] = acct.cash
    totals["inventory_end"] = acct.inventory
    totals["equity_check"] = acct.equity(totals["mid_end"])
    if next_hour - end_ns <= EDGE_NS:                        # data ends at the top of the hour: count it
        hour_marks.append((next_hour, acct.equity(mids[cur])))
    hm = pd.DataFrame(hour_marks, columns=["hour_ns", "equity"])
    hourly = pd.DataFrame({"hour_ns": hm.hour_ns.iloc[:-1].to_numpy() if len(hm) else [],
                           "pnl": np.diff(hm.equity.to_numpy()) if len(hm) else []})
    return SimResult(fills, totals, hourly, pd.DataFrame(inv_path, columns=["ts_ns", "inventory"]),
                     int(b_ts[0]), end_ns, n_dec, n_rej, quoting_ns / NS,
                     {"strategy": strategy.name, **strategy.params(), "fill_model": fill_model.name,
                      "latency_ms": sp.latency_ms, "refresh_ms": sp.refresh_ms, "maker_bp": sp.maker_bp,
                      "taker_bp": sp.taker_bp})
