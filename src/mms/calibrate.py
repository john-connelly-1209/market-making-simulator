"""Rolling, past-only calibration of sigma, A and k (README 5.4).

Fill intensity model: lambda(delta) = A * exp(-k * delta), the per-side rate
(1/s) at which a quote ``delta`` USD from the mid would be reached by a trade.
Estimated from public trades: for each grid distance, count prints at least
``delta`` beyond the prevailing mid in the aggressor's direction, divide by the
window length and by 2 (two sides), and fit log(lambda) = log(A) - k * delta by
least squares.

Everything is computed from compact per-day inputs (a 1 s mid grid and per-trade
distances) so many days can be calibrated without holding full books in memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import NS
from .features import asof, mid, mid_grid, rolling_sigma, sigma_from_grid


def trade_distances(trades: pd.DataFrame, bbo: pd.DataFrame) -> np.ndarray:
    """Signed distance (USD) of each print beyond the mid just before it, in the aggressor's direction."""
    m0 = asof(bbo.ts_ns.to_numpy(), mid(bbo), trades.ts_ns.to_numpy(), strict=True)
    return trades.aggressor.to_numpy() * (trades.price.to_numpy() - m0)


def fit_intensity(dist_usd: np.ndarray, duration_s: float, grid_usd: np.ndarray,
                  min_count: int = 5) -> tuple[float, float, pd.DataFrame]:
    """Fit lambda(delta) = A exp(-k delta). Returns (A [1/s], k [1/USD], table of points used)."""
    d = dist_usd[np.isfinite(dist_usd)]
    counts = np.array([(d >= g).sum() for g in grid_usd])
    lam = counts / duration_s / 2.0
    tab = pd.DataFrame({"delta_usd": grid_usd, "count": counts, "lambda": lam})
    ok = counts >= min_count
    if ok.sum() < 2:
        return np.nan, np.nan, tab
    slope, icpt = np.polyfit(grid_usd[ok], np.log(lam[ok]), 1)
    return float(np.exp(icpt)), float(-slope), tab


def _gap_seconds(gaps: pd.DataFrame | None, lo: int, hi: int) -> float:
    if gaps is None or not len(gaps):
        return 0.0
    gs = np.clip(gaps.start_ns.to_numpy(), lo, hi)
    ge = np.clip(gaps.end_ns.to_numpy(), lo, hi)
    return float((ge - gs).clip(min=0).sum() / NS)


def intensity_from_distances(ts: np.ndarray, dist: np.ndarray, price: np.ndarray, t0: int, t1: int,
                             cfg: dict, gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Re-estimate (A, k) every ``step_s`` from the trailing ``window_s`` of trades.

    The row with ``valid_from_ns = t`` uses trades with ts in [t - window, t) only.
    Gap time inside the window is excluded from the duration.
    """
    c = cfg["calibration"]
    win, step = int(c["window_s"] * NS), int(c["step_s"] * NS)
    rows = []
    for t in range((t0 // step + 1) * step, t1 + 1, step):
        lo, hi = t - win, t
        i0, i1 = np.searchsorted(ts, lo, "left"), np.searchsorted(ts, hi, "left")
        dur = (hi - max(lo, t0)) / NS - _gap_seconds(gaps, max(lo, t0), hi)
        if dur < 0.5 * win / NS or i1 <= i0:
            continue
        mref = float(np.median(price[i0:i1]))
        grid = np.array(c["delta_grid_bp"]) * 1e-4 * mref
        A, k, _ = fit_intensity(dist[i0:i1], dur, grid, c["min_count"])
        rows.append({"valid_from_ns": t, "A": A, "k": k, "n_trades": int(i1 - i0), "duration_s": dur})
    return pd.DataFrame(rows, columns=["valid_from_ns", "A", "k", "n_trades", "duration_s"])


def rolling_intensity(trades: pd.DataFrame, bbo: pd.DataFrame, cfg: dict,
                      gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rolling (A, k) for one block of data."""
    return intensity_from_distances(trades.ts_ns.to_numpy(), trade_distances(trades, bbo), trades.price.to_numpy(),
                                    int(bbo.ts_ns.iloc[0]), int(bbo.ts_ns.iloc[-1]), cfg, gaps)


def calibrate(md, cfg: dict) -> dict[str, pd.DataFrame]:
    """Past-only calibration for one MarketData: sigma on a 1 s grid and rolling (A, k)."""
    g, s = rolling_sigma(md.bbo, cfg["features"]["vol_window_s"], md.gaps)
    return {"sigma": pd.DataFrame({"ts_ns": g, "sigma": s}),
            "intensity": rolling_intensity(md.trades, md.bbo, cfg, md.gaps)}


def calibrate_days(processed_root: Path, product: str, dates: list[str], cfg: dict) -> dict[str, pd.DataFrame]:
    """Calibrate over many days, one day in memory at a time. Estimates are past-only across day boundaries."""
    from .events import load

    grids, mids_, tts, dists, prices, gaps_l = [], [], [], [], [], []
    t0 = t1 = None
    for d in dates:
        md = load(processed_root, product, [d], cfg, with_book=False)
        g, m = mid_grid(md.bbo)
        grids.append(g)
        mids_.append(m)
        tts.append(md.trades.ts_ns.to_numpy())
        dists.append(trade_distances(md.trades, md.bbo))
        prices.append(md.trades.price.to_numpy())
        gaps_l.append(md.gaps)
        t0 = md.start_ns if t0 is None else t0
        t1 = md.end_ns
    grid, m = np.concatenate(grids), np.concatenate(mids_)
    gaps = pd.concat(gaps_l, ignore_index=True).drop_duplicates() if gaps_l else None
    sig = sigma_from_grid(grid, m, cfg["features"]["vol_window_s"], gaps)
    ts = np.concatenate(tts)
    order = np.argsort(ts, kind="stable")
    it = intensity_from_distances(ts[order], np.concatenate(dists)[order], np.concatenate(prices)[order],
                                  t0, t1, cfg, gaps)
    return {"sigma": pd.DataFrame({"ts_ns": grid, "sigma": sig}), "intensity": it}


def save_calibration(cal: dict[str, pd.DataFrame], processed_root: Path, product: str) -> None:
    d = processed_root / product
    cal["sigma"].to_parquet(d / "calibration_sigma.parquet", index=False)
    cal["intensity"].to_parquet(d / "calibration_intensity.parquet", index=False)


def load_calibration(processed_root: Path, product: str) -> dict[str, pd.DataFrame] | None:
    d = processed_root / product
    if not (d / "calibration_sigma.parquet").exists():
        return None
    return {"sigma": pd.read_parquet(d / "calibration_sigma.parquet"),
            "intensity": pd.read_parquet(d / "calibration_intensity.parquet")}
