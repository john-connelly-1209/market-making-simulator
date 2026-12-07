"""Phase 6: validation on TEST days, and evaluation of the pre-registered hypotheses.

    python scripts/06_validate.py --product BTC-USD [--strategies naive skew avellaneda imbalance]

Runs every strategy (tuned parameters from reports/tuned_params.json) under both
fill models and every latency in config, re-prices each run under all three fee
scenarios (valid because the hard stop is off), runs the oracle and random sanity
strategies, evaluates H1-H6 exactly as written in README Section 2, computes the
deflated Sharpe of the best configuration using the full trial count, and splits
results by volatility and weekday/weekend. Every run is appended to the ledger.

Outputs: reports/validation_<product>.json and .md, reports/figures/validation_*.png
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mms.calibrate import load_calibration
from mms.config import load_config, path
from mms.events import available_dates
from mms.ledger import append_trial, read_trials
from mms.metrics import deflated_sharpe, hourly_conditions, hourly_ratio
from mms.runner import reprice_fees, run_and_log, split_dates

FEES = ["zero", "institutional", "retail"]


def verdict(cond_fn, *vals):
    """True/False, or None ('not evaluable') when any input is missing or NaN (e.g. a strategy had no fills)."""
    if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in vals):
        return None
    return bool(cond_fn(*vals))


def fmt(x, nd=4):
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}g}" if isinstance(x, float) else str(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--strategies", nargs="*", default=["naive", "skew", "avellaneda", "imbalance"])
    a = ap.parse_args()
    cfg = load_config()
    P = a.product
    path(cfg, "reports").mkdir(parents=True, exist_ok=True)
    tuned_p = path(cfg, "reports") / "tuned_params.json"
    tuned = json.loads(tuned_p.read_text()).get(P, {}) if tuned_p.exists() else {}
    base_L = cfg["simulator"]["latency_ms"]
    lats = sorted(set(cfg["simulator"]["latency_grid_ms"]) | {base_L})
    test_dates = split_dates(available_dates(path(cfg, "processed"), P), cfg, "test")
    trials_path = path(cfg, "trials")

    res: dict[tuple, dict] = {}
    outs: dict[tuple, object] = {}
    for fm in ("queue", "conservative"):
        for L in lats:
            for s in a.strategies:
                ov = tuned.get(s, {})
                print(f"run {s} fill={fm} latency={L}ms ...", flush=True)
                o = run_and_log(cfg, P, "test", s, ov, fm, "zero", L, note="validate")
                res[(s, fm, L, "zero")] = o.summary
                outs[(s, fm, L, "zero")] = o
                for fee in FEES[1:]:
                    o2 = reprice_fees(o, cfg, fee)
                    append_trial(trials_path, cfg=cfg, product=P, params=o2.params, fee_scenario=fee, split="test",
                                 dates=test_dates, summary=o2.summary,
                                 note="validate; fees re-priced from zero-fee run")
                    res[(s, fm, L, fee)] = o2.summary
                    outs[(s, fm, L, fee)] = o2

    sanity = {}
    for s in ("oracle", "random"):
        o = run_and_log(cfg, P, "test", s, None, "queue", "zero", base_L, note="sanity")
        sanity[s] = o.summary
    lat_curve = {s: {L: res[(s, "queue", L, "zero")]["total_pnl"] for L in lats} for s in a.strategies}
    sanity["oracle_profitable"] = sanity["oracle"]["total_pnl"] > 0
    sanity["latency_monotone"] = {s: all(np.diff([c[L] for L in lats]) <= 0) for s, c in lat_curve.items()}

    # ---- hypotheses (README Section 2, evaluated as written) ----------------------------
    B = lambda s, fm="queue", fee="zero": res.get((s, fm, base_L, fee))
    H = {}
    if B("naive"):
        n = B("naive")
        H["H1"] = {"pass": verdict(lambda m, c: m < -c, n["markout_10s"], n["spread_capture_per_unit"]),
                   "markout_10s_usd": n["markout_10s"], "half_spread_captured_usd": n["spread_capture_per_unit"]}
    if B("naive") and B("skew"):
        n, k = B("naive"), B("skew")
        inv_red = 1 - k["inv_std"] / n["inv_std"] if n["inv_std"] else math.nan
        sc_drop = ((n["spread_capture_per_unit"] - k["spread_capture_per_unit"]) / n["spread_capture_per_unit"]
                   if n["spread_capture_per_unit"] else math.nan)
        H["H2"] = {"pass": verdict(lambda r, d: r >= 0.5 and d < 0.25, inv_red, sc_drop), "inventory_std_reduction": inv_red,
                   "spread_capture_drop": sc_drop}
    if B("naive") and B("avellaneda"):
        H["H3"] = {"pass": verdict(lambda a_, n_: a_ > n_, B("avellaneda")["hourly_ratio"], B("naive")["hourly_ratio"]),
                   "as_hourly_ratio": B("avellaneda")["hourly_ratio"], "naive_hourly_ratio": B("naive")["hourly_ratio"]}
    if B("avellaneda") and B("imbalance"):
        H["H4"] = {"pass": verdict(lambda a_, b_: a_ > b_, B("imbalance")["markout_10s"], B("avellaneda")["markout_10s"]),
                   "s3_markout_10s": B("imbalance")["markout_10s"], "s2_markout_10s": B("avellaneda")["markout_10s"]}
    if "H3" in H and "H4" in H:
        c = lambda s: B(s, "conservative")
        h3c = verdict(lambda a_, n_: a_ > n_, c("avellaneda")["hourly_ratio"], c("naive")["hourly_ratio"])
        h4c = verdict(lambda a_, b_: a_ > b_, c("imbalance")["markout_10s"], c("avellaneda")["markout_10s"])
        known = None not in (h3c, h4c, H["H3"]["pass"], H["H4"]["pass"])
        H["H5"] = {"pass": (h3c == H["H3"]["pass"] and h4c == H["H4"]["pass"]) if known else None,
                   "h3_ranking_conservative": h3c, "h4_ranking_conservative": h4c,
                   "total_pnl_conservative": {s: c(s)["total_pnl"] for s in a.strategies}}
    no_fills = [s for s in a.strategies if B(s, fee="retail")["n_fills"] == 0]
    H["H6"] = {"pass": None if no_fills else all(B(s, fee="retail")["total_pnl"] < 0 for s in a.strategies),
               "strategies_without_fills": no_fills,
               "retail_total_pnl": {s: B(s, fee="retail")["total_pnl"] for s in a.strategies}}

    # ---- deflated Sharpe ------------------------------------------------------------------
    trials = read_trials(trials_path)
    trials = trials[trials["product"] == P]
    srs = pd.to_numeric(trials.hourly_ratio, errors="coerce").dropna()
    best_key = max((k for k in res if k[3] == "zero" and k[0] in a.strategies),
                   key=lambda k: res[k]["hourly_ratio"] if math.isfinite(res[k]["hourly_ratio"]) else -1e9)
    hp = outs[best_key].hourly.pnl.to_numpy()
    dsr = deflated_sharpe(hourly_ratio(hp), len(hp), len(trials), float(srs.var()) if len(srs) > 1 else 0.0,
                          float(stats.skew(hp)) if len(hp) > 2 else 0.0,
                          float(stats.kurtosis(hp, fisher=False)) if len(hp) > 3 else 3.0)
    dsr_info = {"best_config": list(best_key), "hourly_ratio": res[best_key]["hourly_ratio"], "n_hours": len(hp),
                "n_trials": int(len(trials)), "deflated_sharpe": dsr}

    # ---- by condition ------------------------------------------------------------------------
    cal = load_calibration(path(cfg, "processed"), P)
    cond = {}
    for s in a.strategies:
        h = hourly_conditions(outs[(s, "queue", base_L, "zero")].hourly, cal["sigma"] if cal else None)
        row = {}
        for name, mask in [("weekday", ~h.weekend), ("weekend", h.weekend)] + (
                [("high_vol", h.high_vol), ("low_vol", ~h.high_vol)] if "high_vol" in h else []):
            x = h.pnl[mask].to_numpy()
            row[name] = {"hours": int(len(x)), "mean_hourly_pnl": float(x.mean()) if len(x) else math.nan,
                         "hourly_ratio": hourly_ratio(x)}
        cond[s] = row

    # ---- figures ---------------------------------------------------------------------------
    figs = path(cfg, "figures")
    figs.mkdir(parents=True, exist_ok=True)
    comp = pd.DataFrame({s: {"spread": B(s)["spread_pnl"], "adverse selection": B(s)["adverse_pnl"],
                             "inventory": B(s)["inventory_pnl"], "fees (retail)": -B(s, fee="retail")["fees"]}
                         for s in a.strategies}).T
    ax = comp.plot.bar(figsize=(9, 5))
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(ylabel="P&L (USD)", title=f"{P} P&L decomposition, test days (queue fills, {base_L} ms)")
    plt.tight_layout()
    plt.savefig(figs / f"validation_{P}_decomposition.png", dpi=120)
    plt.close()
    fig, ax = plt.subplots(figsize=(8, 5))
    hs = cfg["features"]["markout_horizons_s"]
    for s in a.strategies:
        ax.plot(hs, [B(s).get(f"markout_{h:g}s_bp", np.nan) for h in hs], marker="o", label=s)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(xscale="log", xlabel="horizon (s)", ylabel="markout per fill (bp)", title=f"{P} markout curves, test days")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / f"validation_{P}_markouts.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, c in lat_curve.items():
        ax.plot(lats, [c[L] for L in lats], marker="o", label=s)
    ax.set(xlabel="latency (ms)", ylabel="total P&L before fees (USD)", title=f"{P} latency sensitivity, test days")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / f"validation_{P}_latency.png", dpi=120)
    plt.close(fig)

    # ---- write -------------------------------------------------------------------------------
    out = {"product": P, "test_dates": test_dates, "tuned_params": tuned, "hypotheses": H, "sanity": sanity,
           "deflated_sharpe": dsr_info, "conditions": cond,
           "runs": [{"strategy": k[0], "fill_model": k[1], "latency_ms": k[2], "fees": k[3], **v} for k, v in res.items()]}
    (path(cfg, "reports") / f"validation_{P}.json").write_text(json.dumps(out, indent=2, default=str))
    cols = ["total_pnl", "pnl_per_fill", "hourly_ratio", "n_fills", "inv_std", "inv_max", "spread_pnl",
            "adverse_pnl", "inventory_pnl", "fees", "markout_10s"]
    lines = [f"# Validation: {P}", "", f"Test days: {test_dates[0]} to {test_dates[-1]} ({len(test_dates)} days). "
             f"Trials in ledger for {P}: {len(trials)}.", "", "## Hypotheses", ""]
    for h, v in H.items():
        lines.append(f"- **{h}: {'NOT EVALUABLE' if v['pass'] is None else 'PASS' if v['pass'] else 'FAIL'}** "
                     + ", ".join(f"{k}={fmt(x) if not isinstance(x, dict) else x}" for k, x in v.items() if k != "pass"))
    lines += ["", f"Deflated Sharpe of best config {best_key}: {fmt(dsr)} (n_trials={len(trials)})", "",
              "## All runs", "", "| strategy | fill | latency | fees | " + " | ".join(cols) + " |",
              "|" + "---|" * (4 + len(cols))]
    for k, v in res.items():
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | " + " | ".join(fmt(v.get(c)) for c in cols) + " |")
    (path(cfg, "reports") / f"validation_{P}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
