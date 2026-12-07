"""Phase 3: understand the market before trading it.

    python scripts/03_explore_microstructure.py [--products BTC-USD] [--split train|all]

Uses training days only by default, so the S3 design decision is not informed by
test days. Writes figures to reports/figures/ and statistics to
reports/phase3_stats.json:

- spread and top-of-book depth distributions
- trade size distribution
- public trade markout curves (taker perspective, 1-60 s)
- imbalance predictive power: OLS of the future mid change on imbalance (1 s grid,
  HAC standard errors), for n = 1 and 5 levels and 1, 5, 10 s horizons (needed for H4)
- volatility by hour of day
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from mms.config import NS, load_config, path
from mms.events import available_dates, load
from mms.features import asof, depth, imbalance, mid, mid_grid, sigma_from_grid, spread, trade_markouts
from mms.runner import split_dates


def explore(cfg: dict, product: str, dates: list[str]) -> dict:
    proc, figs = path(cfg, "processed"), path(cfg, "figures")
    figs.mkdir(parents=True, exist_ok=True)
    fc = cfg["features"]
    tick = cfg["products"][product]["tick"]
    sp_l, d1_l, d5_l, tsz_l, mk_l = [], [], [], [], []
    reg_rows: dict[tuple, list] = {}
    grid_l, gmid_l = [], []
    for d in dates:
        md = load(proc, product, [d], cfg, with_book=False)
        b, tr = md.bbo, md.trades
        # time-weighted samples on a 1 s grid
        g, gm = mid_grid(b)
        grid_l.append(g)
        gmid_l.append(gm)
        ts = b.ts_ns.to_numpy()
        sp_l.append(asof(ts, spread(b), g) / tick)
        bd1, ad1 = depth(b, 1)
        bd5, ad5 = depth(b, 5)
        d1_l.append(asof(ts, (bd1 + ad1) / 2, g))
        d5_l.append(asof(ts, (bd5 + ad5) / 2, g))
        tsz_l.append(tr["size"].to_numpy())
        mk_l.append(trade_markouts(tr, b, fc["markout_horizons_s"]))
        m = mid(b)
        for n in fc["imbalance_levels"]:
            I = asof(ts, imbalance(b, n), g)
            for h in fc["predict_horizons_s"]:
                mh = asof(ts, m, g + int(h * NS))
                mh[g + int(h * NS) > ts[-1]] = np.nan
                dm = (mh - asof(ts, m, g)) / tick          # ticks
                reg_rows.setdefault((n, h), []).append(pd.DataFrame({"I": I, "dm": dm}))
    out: dict = {"product": product, "dates": dates}
    sp = np.concatenate(sp_l)
    sp = sp[np.isfinite(sp)]
    out["spread_ticks"] = {"mean": float(sp.mean()), "median": float(np.median(sp)),
                           "p90": float(np.percentile(sp, 90)), "frac_one_tick": float((np.rint(sp) == 1).mean())}
    d1, d5 = np.concatenate(d1_l), np.concatenate(d5_l)
    out["depth_base_units"] = {"top1_median": float(np.nanmedian(d1)), "top5_median": float(np.nanmedian(d5))}
    tsz = np.concatenate(tsz_l)
    out["trade_size"] = {"n": int(len(tsz)), "mean": float(tsz.mean()), "median": float(np.median(tsz)),
                         "p99": float(np.percentile(tsz, 99))}
    mk = pd.concat(mk_l, ignore_index=True)
    curve = []
    for h in fc["markout_horizons_s"]:
        x = mk[f"mk_{h}s"].to_numpy()
        w = mk["size"].to_numpy()
        ok = np.isfinite(x)
        curve.append({"horizon_s": h, "mean_usd": float(x[ok].mean()), "size_weighted_usd": float(np.average(x[ok], weights=w[ok])),
                      "mean_bp": float(np.nanmean(mk[f"mk_{h}s_bp"]))})
    out["public_markouts_taker"] = curve
    preds = []
    for (n, h), parts in sorted(reg_rows.items()):
        df = pd.concat(parts, ignore_index=True).dropna()
        X = sm.add_constant(df.I.to_numpy())
        fit = sm.OLS(df.dm.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": int(h) + 1})
        q = pd.qcut(df.I, 10, labels=False, duplicates="drop")
        preds.append({"levels": n, "horizon_s": h, "n_obs": int(len(df)), "beta_ticks": float(fit.params[1]),
                      "t_stat_hac": float(fit.tvalues[1]), "r2": float(fit.rsquared),
                      "decile_mean_dm_ticks": df.groupby(q).dm.mean().round(4).tolist()})
    out["imbalance_prediction"] = preds
    grid, gmid = np.concatenate(grid_l), np.concatenate(gmid_l)
    sig = sigma_from_grid(grid, gmid, 300)
    hod = pd.Series(sig, index=pd.to_datetime(grid, unit="ns", utc=True).hour).groupby(level=0).mean()
    out["sigma_by_hour_usd_per_sqrt_s"] = {int(k): float(v) for k, v in hod.items()}

    # ---- figures ---------------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].hist(np.clip(sp, 0, 20), bins=np.arange(0, 21) + 0.5)
    ax[0, 0].set(xlabel="quoted spread (ticks)", ylabel="seconds", title="Spread (time-weighted)")
    ax[0, 1].hist(np.log10(d1[np.isfinite(d1) & (d1 > 0)]), bins=60, alpha=0.6, label="top 1")
    ax[0, 1].hist(np.log10(d5[np.isfinite(d5) & (d5 > 0)]), bins=60, alpha=0.6, label="top 5")
    ax[0, 1].set(xlabel="log10 depth per side (base units)", ylabel="seconds", title="Displayed depth")
    ax[0, 1].legend()
    ax[1, 0].hist(np.log10(tsz[tsz > 0]), bins=80)
    ax[1, 0].set(xlabel="log10 trade size (base units)", ylabel="trades", title="Trade size")
    c = pd.DataFrame(curve)
    ax[1, 1].plot(c.horizon_s, c.mean_bp, marker="o")
    ax[1, 1].axhline(0, color="grey", lw=0.8)
    ax[1, 1].set(xscale="log", xlabel="horizon (s)", ylabel="taker markout (bp)", title="Public trade markouts")
    fig.suptitle(f"{product} microstructure, {dates[0]} to {dates[-1]}")
    fig.tight_layout()
    fig.savefig(figs / f"phase3_{product}_distributions.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for p in preds:
        ax[0].plot(range(len(p["decile_mean_dm_ticks"])), p["decile_mean_dm_ticks"], marker=".",
                   label=f"n={p['levels']}, h={p['horizon_s']}s")
    ax[0].set(xlabel="imbalance decile", ylabel="mean future mid change (ticks)", title="Imbalance vs future mid")
    ax[0].legend(fontsize=7)
    ax[1].bar(hod.index, hod.values)
    ax[1].set(xlabel="hour of day (UTC)", ylabel="sigma (USD / sqrt(s))", title="Volatility by hour")
    fig.tight_layout()
    fig.savefig(figs / f"phase3_{product}_imbalance_vol.png", dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="*")
    ap.add_argument("--split", default="train", choices=["train", "all"])
    a = ap.parse_args()
    cfg = load_config()
    proc = path(cfg, "processed")
    products = a.products or [p.name for p in proc.iterdir() if p.is_dir()]
    res = {}
    for p in products:
        dates = split_dates(available_dates(proc, p), cfg, a.split) or available_dates(proc, p)
        res[p] = explore(cfg, p, dates)
        print(json.dumps({k: v for k, v in res[p].items() if k != "imbalance_prediction"}, indent=2))
        for r in res[p]["imbalance_prediction"]:
            print(f"  imbalance n={r['levels']} h={r['horizon_s']}s: beta={r['beta_ticks']:.4f} ticks "
                  f"t={r['t_stat_hac']:.1f} R2={r['r2']:.4f}")
    rp = path(cfg, "reports") / "phase3_stats.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(res, indent=2))
    print(f"wrote {rp}")


if __name__ == "__main__":
    main()
