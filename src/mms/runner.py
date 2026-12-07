"""Run a configuration over many days and aggregate (one day in memory at a time).

Each day is simulated independently, starting flat; open inventory at the end of
a day is marked to the mid (no liquidation cost). Every run is logged to the
trial ledger.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import load_calibration
from .config import config_hash, path
from .events import available_dates, load
from .fills import make_fill_model
from .ledger import append_trial
from .metrics import fill_markouts, hourly_ratio, weighted_mean
from .simulator import SimParams, simulate
from .strategies import make_strategy


def split_dates(dates: list[str], cfg: dict, split: str) -> list[str]:
    """'train' = first train_frac of days, 'test' = the rest, 'all' = everything."""
    n_train = int(math.floor(len(dates) * cfg["validation"]["train_frac"]))
    if split == "train":
        return dates[:n_train]
    if split == "test":
        return dates[n_train:]
    if split == "all":
        return dates
    raise ValueError(split)


@dataclass
class RunOutput:
    summary: dict
    fills: pd.DataFrame
    hourly: pd.DataFrame
    params: dict


def run(cfg: dict, product: str, dates: list[str], strategy: str, overrides: dict | None = None,
        fill_model: str = "queue", fee_scenario: str = "zero", latency_ms: float | None = None,
        processed: Path | None = None, calib: dict | None = None) -> RunOutput:
    """Simulate ``strategy`` over ``dates`` and aggregate the results."""
    processed = processed or path(cfg, "processed")
    calib = calib if calib is not None else load_calibration(processed, product)
    pc = cfg["products"][product]
    horizons = cfg["features"]["markout_horizons_s"]
    sp = SimParams.from_config(cfg, fee_scenario, latency_ms)
    base_strat = None if strategy == "oracle" else make_strategy(strategy, cfg, overrides)
    fills_l, hourly_l = [], []
    tot = {"spread": 0.0, "adverse": 0.0, "inventory": 0.0, "fees": 0.0, "total": 0.0}
    q_dt = q2_dt = dt_sum = 0.0
    q_max_seen = 0.0
    n_dec = n_rej = 0
    quoting_s = 0.0
    params: dict = {}
    for d in dates:
        md = load(processed, product, [d], cfg, with_book=(fill_model == "queue"))
        strat = base_strat or make_strategy("oracle", cfg, overrides, md=md)
        res = simulate(md, strat, make_fill_model(fill_model, cfg), sp, pc["order_size"], pc["q_max"], calib)
        params = res.params
        mts, mids = md.bbo.ts_ns.to_numpy(), md.mid()
        f = res.fills
        if len(f):
            f = pd.concat([f, fill_markouts(f, mts, mids, horizons, res.end_ns)], axis=1)
            f["date"] = d
            fills_l.append(f)
        hourly_l.append(res.hourly)
        for k in tot:
            tot[k] += res.totals[k]
        ip = res.inventory_path
        dt = np.clip(np.diff(np.append(ip.ts_ns.to_numpy(), res.end_ns)).astype(float), 0, None)
        q = ip.inventory.to_numpy()
        q_dt += float(np.sum(q * dt))
        q2_dt += float(np.sum(q * q * dt))
        dt_sum += float(dt.sum())
        q_max_seen = max(q_max_seen, float(np.abs(q).max()))
        n_dec += res.n_decisions
        n_rej += res.n_rejects
        quoting_s += res.quoting_s
    fills = pd.concat(fills_l, ignore_index=True) if fills_l else pd.DataFrame()
    hourly = pd.concat(hourly_l, ignore_index=True) if hourly_l else pd.DataFrame(columns=["hour_ns", "pnl"])
    n = len(fills)
    mean_q = q_dt / dt_sum if dt_sum else 0.0
    s = {
        "total_pnl": tot["total"], "spread_pnl": tot["spread"], "adverse_pnl": tot["adverse"],
        "inventory_pnl": tot["inventory"], "fees": tot["fees"], "n_fills": n,
        "volume": float(fills["size"].sum()) if n else 0.0,
        "pnl_per_fill": tot["total"] / n if n else math.nan,
        "hourly_ratio": hourly_ratio(hourly.pnl.to_numpy()), "n_hours": int(len(hourly)),
        "inv_std": math.sqrt(max(q2_dt / dt_sum - mean_q ** 2, 0.0)) if dt_sum else 0.0,
        "inv_max": q_max_seen, "inv_mean": mean_q,
        "n_decisions": n_dec, "n_rejects": n_rej, "quoting_s": quoting_s,
    }
    s["spread_capture_per_unit"] = s["spread_capture_bp"] = math.nan
    for h in horizons:
        s[f"markout_{h:g}s"] = s[f"markout_{h:g}s_bp"] = math.nan
    if n:
        w = fills["size"].to_numpy()
        sc = fills.side.to_numpy() * (fills.mid.to_numpy() - fills.price.to_numpy())
        s["spread_capture_per_unit"] = weighted_mean(sc, w)
        s["spread_capture_bp"] = weighted_mean(sc / fills.mid.to_numpy() * 1e4, w)
        for h in horizons:
            s[f"markout_{h:g}s"] = weighted_mean(fills[f"mk_{h:g}s"].to_numpy(), w)
            s[f"markout_{h:g}s_bp"] = weighted_mean(fills[f"mk_{h:g}s_bp"].to_numpy(), w)
    return RunOutput(s, fills, hourly, params)


def reprice_fees(out: RunOutput, cfg: dict, fee_scenario: str) -> RunOutput:
    """Same fills under another fee scenario. Valid only with the hard stop off (fills then do not depend on fees)."""
    if cfg["risk"]["hard_stop_usd"] is not None:
        raise ValueError("fees affect fills when the hard stop is on; re-simulate instead")
    fe = cfg["fees"][fee_scenario]
    f = out.fills.copy()
    s = dict(out.summary)
    hourly = out.hourly.copy()
    if len(f):
        bp = np.where(f.taker.to_numpy(), fe["taker_bp"], fe["maker_bp"])
        new_fee = f.price.to_numpy() * f["size"].to_numpy() * bp * 1e-4
        delta = new_fee - f.fee.to_numpy()
        f["fee"] = new_fee
        s["fees"] = float(new_fee.sum())
        s["total_pnl"] = out.summary["total_pnl"] - float(delta.sum())
        s["pnl_per_fill"] = s["total_pnl"] / len(f)
        hour = f.ts_ns.to_numpy() // (3600 * 10**9) * (3600 * 10**9)
        by_hour = pd.Series(delta).groupby(hour).sum()
        hourly["pnl"] = hourly.pnl - hourly.hour_ns.map(by_hour).fillna(0.0)
        s["hourly_ratio"] = hourly_ratio(hourly.pnl.to_numpy())
    params = {**out.params, "maker_bp": fe["maker_bp"], "taker_bp": fe["taker_bp"]}
    return RunOutput(s, f, hourly, params)


def run_and_log(cfg: dict, product: str, split: str, strategy: str, overrides: dict | None = None,
                fill_model: str = "queue", fee_scenario: str = "zero", latency_ms: float | None = None,
                note: str = "", save: bool = True, processed: Path | None = None) -> RunOutput:
    """``run`` over a named split, append to the trial ledger and save outputs under reports/runs/."""
    processed = processed or path(cfg, "processed")
    dates = split_dates(available_dates(processed, product), cfg, split)
    if not dates:
        raise SystemExit(f"no {split} dates for {product}")
    out = run(cfg, product, dates, strategy, overrides, fill_model, fee_scenario, latency_ms, processed)
    append_trial(path(cfg, "trials"), cfg=cfg, product=product, params=out.params, fee_scenario=fee_scenario,
                 split=split, dates=dates, summary=out.summary, note=note)
    if save:
        rid = config_hash([product, split, out.params, fee_scenario])
        d = path(cfg, "reports") / "runs" / f"{product}_{out.params.get('strategy')}_{split}_{rid}"
        d.mkdir(parents=True, exist_ok=True)
        if len(out.fills):
            out.fills.to_parquet(d / "fills.parquet", index=False)
        out.hourly.to_parquet(d / "hourly.parquet", index=False)
        with open(d / "summary.json", "w") as f:
            json.dump({"params": out.params, "fee_scenario": fee_scenario, "split": split, "dates": dates,
                       "summary": out.summary}, f, indent=2, default=str)
    return out
