"""Order book features: mid, microprice, spread, depth, imbalance, volatility.

All functions operate on the processed ``bbo`` table (one row per level2
message). Prices in USD, sizes in base units, times in UTC ns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import NS


def mid(bbo: pd.DataFrame) -> np.ndarray:
    """Mid price, USD."""
    return (bbo.bid_px1.to_numpy() + bbo.ask_px1.to_numpy()) / 2.0


def spread(bbo: pd.DataFrame) -> np.ndarray:
    """Quoted spread, USD."""
    return bbo.ask_px1.to_numpy() - bbo.bid_px1.to_numpy()


def depth(bbo: pd.DataFrame, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Total displayed size (base units) on the top ``n`` levels of each side."""
    b = sum(bbo[f"bid_sz{i}"].to_numpy() for i in range(1, n + 1))
    a = sum(bbo[f"ask_sz{i}"].to_numpy() for i in range(1, n + 1))
    return b, a


def imbalance(bbo: pd.DataFrame, n: int = 1) -> np.ndarray:
    """I = (bid_size - ask_size) / (bid_size + ask_size) over the top ``n`` levels, in [-1, 1]."""
    b, a = depth(bbo, n)
    tot = b + a
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (b - a) / tot, 0.0)


def microprice(bbo: pd.DataFrame) -> np.ndarray:
    """Size-weighted mid (USD): leans toward the side with less depth.

    microprice = (bid * ask_size + ask * bid_size) / (bid_size + ask_size)
    """
    bp, ap = bbo.bid_px1.to_numpy(), bbo.ask_px1.to_numpy()
    bs, as_ = bbo.bid_sz1.to_numpy(), bbo.ask_sz1.to_numpy()
    tot = bs + as_
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (bp * as_ + ap * bs) / tot, (bp + ap) / 2.0)


def asof(ts: np.ndarray, values: np.ndarray, query_ts: np.ndarray, strict: bool = False) -> np.ndarray:
    """Value of a step series at ``query_ts`` (last observation at or before; strictly before if ``strict``).

    Returns NaN where no observation exists yet.
    """
    idx = np.searchsorted(ts, query_ts, side="left" if strict else "right") - 1
    out = np.full(len(query_ts), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def mid_grid(bbo: pd.DataFrame, step_ns: int = NS) -> tuple[np.ndarray, np.ndarray]:
    """Mid sampled on a regular grid (default 1 s): (grid_ts, mid). Grid starts at the first whole step."""
    ts = bbo.ts_ns.to_numpy()
    g0 = (ts[0] // step_ns + 1) * step_ns
    grid = np.arange(g0, ts[-1] + 1, step_ns, dtype=np.int64)
    return grid, asof(ts, mid(bbo), grid)


def sigma_from_grid(grid: np.ndarray, m: np.ndarray, window_s: int,
                    gaps: pd.DataFrame | None = None) -> np.ndarray:
    """Trailing realized volatility of the mid, USD per sqrt(second), from a 1 s mid grid.

    sigma[t] = sqrt(mean of squared 1 s mid changes over (t - window, t]). Uses only data
    at or before t. Changes spanning a recorded gap or a hole in the grid are excluded.
    NaN until half a window of valid changes is available.
    """
    d = np.diff(m, prepend=np.nan)
    if len(grid) > 1:
        d[1:][np.diff(grid) != NS] = np.nan
    if gaps is not None and len(gaps):
        prev = grid - NS
        for s, e in zip(gaps.start_ns.to_numpy(), gaps.end_ns.to_numpy()):
            d[(grid >= s) & (prev <= e)] = np.nan
    valid = np.isfinite(d)
    sq = np.where(valid, d * d, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    cn = np.concatenate([[0], np.cumsum(valid)])
    n = len(d)
    lo = np.maximum(np.arange(n) + 1 - window_s, 0)
    hi = np.arange(n) + 1
    cnt = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = np.sqrt((cs[hi] - cs[lo]) / cnt)
    sig[cnt < window_s // 2] = np.nan
    return sig


def rolling_sigma(bbo: pd.DataFrame, window_s: int, gaps: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(grid_ts, sigma) on a 1 s grid for one block of BBO data. See ``sigma_from_grid``."""
    grid, m = mid_grid(bbo)
    return grid, sigma_from_grid(grid, m, window_s, gaps)


def future_mid_change(bbo: pd.DataFrame, horizon_s: float, at_ts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mid change (USD) from each time to ``horizon_s`` later. Returns (ts, dmid)."""
    ts = bbo.ts_ns.to_numpy()
    m = mid(bbo)
    q = ts if at_ts is None else at_ts
    m0 = asof(ts, m, q)
    m1 = asof(ts, m, q + int(horizon_s * NS))
    m1[q + int(horizon_s * NS) > ts[-1]] = np.nan
    return q, m1 - m0


def trade_markouts(trades: pd.DataFrame, bbo: pd.DataFrame, horizons_s: list[float]) -> pd.DataFrame:
    """Markout of public trades from the taker's perspective, per unit (USD and bp).

    markout_h = aggressor * (mid_{t+h} - mid_before_trade). Positive means the taker
    was right (the passive side was adversely selected).
    """
    ts = bbo.ts_ns.to_numpy()
    m = mid(bbo)
    t = trades.ts_ns.to_numpy()
    m0 = asof(ts, m, t, strict=True)
    out = pd.DataFrame({"ts_ns": t, "size": trades["size"].to_numpy(), "mid0": m0})
    agg = trades.aggressor.to_numpy()
    for h in horizons_s:
        th = t + int(h * NS)
        mh = asof(ts, m, th)
        mh[th > ts[-1]] = np.nan
        out[f"mk_{h}s"] = agg * (mh - m0)
        out[f"mk_{h}s_bp"] = out[f"mk_{h}s"] / m0 * 1e4
    return out
