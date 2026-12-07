"""Performance metrics: markouts, hourly ratios, inventory statistics, deflated Sharpe.

Units: P&L USD; per-unit quantities USD per base unit; bp of mid; inventory base units.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .config import NS
from .features import asof


def fill_markouts(fills: pd.DataFrame, mid_ts: np.ndarray, mids: np.ndarray, horizons_s: list[float],
                  end_ns: int | None = None) -> pd.DataFrame:
    """Per-fill markout per unit: side * (mid_{t+h} - mid_at_fill), USD and bp. NaN past the data end."""
    out = pd.DataFrame(index=fills.index)
    if len(fills) == 0:
        return out
    t = fills.ts_ns.to_numpy()
    m0 = fills.mid.to_numpy()
    end = mid_ts[-1] if end_ns is None else end_ns
    for h in horizons_s:
        th = t + int(h * NS)
        mh = asof(mid_ts, mids, th)
        mh[th > end] = np.nan
        out[f"mk_{h:g}s"] = fills.side.to_numpy() * (mh - m0)
        out[f"mk_{h:g}s_bp"] = out[f"mk_{h:g}s"] / m0 * 1e4
    return out


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(w)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() and np.sum(w[ok]) > 0 else math.nan


def inventory_stats(path: pd.DataFrame, end_ns: int) -> dict:
    """Time-weighted std and max |inventory| of a piecewise-constant inventory path (base units)."""
    ts = path.ts_ns.to_numpy()
    q = path.inventory.to_numpy()
    dt = np.diff(np.append(ts, end_ns)).astype(float)
    dt = np.clip(dt, 0, None)
    if dt.sum() <= 0:
        return {"inv_std": 0.0, "inv_max": float(np.abs(q).max()), "inv_mean": float(q.mean())}
    mu = np.sum(q * dt) / dt.sum()
    var = np.sum((q - mu) ** 2 * dt) / dt.sum()
    return {"inv_std": float(math.sqrt(var)), "inv_max": float(np.abs(q).max()), "inv_mean": float(mu)}


def hourly_ratio(hourly_pnl: np.ndarray) -> float:
    """Mean hourly P&L / std of hourly P&L (not annualised)."""
    x = np.asarray(hourly_pnl, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return math.nan
    return float(x.mean() / x.std(ddof=1))


def summarize(res, mid_ts: np.ndarray, mids: np.ndarray, horizons_s: list[float]) -> dict:
    """Headline statistics for one SimResult."""
    f = res.fills
    tot = res.totals
    n = len(f)
    out = {
        "total_pnl": tot["total"], "spread_pnl": tot["spread"], "adverse_pnl": tot["adverse"],
        "inventory_pnl": tot["inventory"], "fees": tot["fees"],
        "n_fills": n, "volume": float(f["size"].sum()) if n else 0.0,
        "pnl_per_fill": tot["total"] / n if n else math.nan,
        "hourly_ratio": hourly_ratio(res.hourly.pnl.to_numpy()),
        "n_hours": int(len(res.hourly)),
        "n_decisions": res.n_decisions, "n_rejects": res.n_rejects, "quoting_s": res.quoting_s,
    }
    out.update(inventory_stats(res.inventory_path, res.end_ns))
    if n:
        w = f["size"].to_numpy()
        sc = (f.mid.to_numpy() - f.price.to_numpy()) * f.side.to_numpy()
        out["spread_capture_per_unit"] = weighted_mean(sc, w)
        out["spread_capture_bp"] = weighted_mean(sc / f.mid.to_numpy() * 1e4, w)
        mk = fill_markouts(f, mid_ts, mids, horizons_s, res.end_ns)
        for h in horizons_s:
            out[f"markout_{h:g}s"] = weighted_mean(mk[f"mk_{h:g}s"].to_numpy(), w)
            out[f"markout_{h:g}s_bp"] = weighted_mean(mk[f"mk_{h:g}s_bp"].to_numpy(), w)
    return out


def markout_curve(fills: pd.DataFrame, mid_ts: np.ndarray, mids: np.ndarray, horizons_s: list[float],
                  end_ns: int | None = None) -> pd.DataFrame:
    """Size-weighted mean markout per unit (USD and bp) at each horizon."""
    mk = fill_markouts(fills, mid_ts, mids, horizons_s, end_ns)
    w = fills["size"].to_numpy() if len(fills) else np.array([])
    return pd.DataFrame([{"horizon_s": h, "markout_usd": weighted_mean(mk[f"mk_{h:g}s"].to_numpy(), w) if len(fills) else math.nan,
                          "markout_bp": weighted_mean(mk[f"mk_{h:g}s_bp"].to_numpy(), w) if len(fills) else math.nan}
                         for h in horizons_s])


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, sr_var_trials: float,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014), probability the true SR > 0 after selection.

    sr: per-period Sharpe of the selected configuration (here: hourly ratio); n_obs: number of periods;
    n_trials: total configurations tried; sr_var_trials: variance of SR across trials; kurt is non-excess.
    """
    if n_obs < 2 or not math.isfinite(sr):
        return math.nan
    emc = 0.5772156649
    n = max(int(n_trials), 1)
    if n > 1 and sr_var_trials > 0:
        z1 = stats.norm.ppf(1 - 1.0 / n)
        z2 = stats.norm.ppf(1 - 1.0 / (n * math.e))
        sr0 = math.sqrt(sr_var_trials) * ((1 - emc) * z1 + emc * z2)
    else:
        sr0 = 0.0
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr * sr
    if denom <= 0:
        return math.nan
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom)))


def hourly_conditions(hourly: pd.DataFrame, sigma: pd.DataFrame | None) -> pd.DataFrame:
    """Label hours as weekday/weekend and high/low volatility (vs the median hourly sigma)."""
    h = hourly.copy()
    dt = pd.to_datetime(h.hour_ns, unit="ns", utc=True)
    h["weekend"] = dt.dt.dayofweek >= 5
    h["hour_of_day"] = dt.dt.hour
    if sigma is not None and len(sigma):
        s = sigma.dropna()
        hs = s.groupby(s.ts_ns // (3600 * NS) * (3600 * NS)).sigma.mean()
        h["sigma"] = h.hour_ns.map(hs)
        h["high_vol"] = h.sigma > h.sigma.median()
    return h
