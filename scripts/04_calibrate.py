"""Phase 5: rolling, past-only calibration of sigma, A, k over all recorded days.

    python scripts/04_calibrate.py [--products BTC-USD]

Every estimate uses only data before its validity time, so the same series is
safe to use on train and test days. Saves data/processed/<product>/calibration_*.parquet
and a figure of the estimates over time.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mms.calibrate import calibrate_days, save_calibration
from mms.config import load_config, path
from mms.events import available_dates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="*")
    a = ap.parse_args()
    cfg = load_config()
    proc, figs = path(cfg, "processed"), path(cfg, "figures")
    figs.mkdir(parents=True, exist_ok=True)
    products = a.products or [p.name for p in proc.iterdir() if p.is_dir()]
    for p in products:
        dates = available_dates(proc, p)
        cal = calibrate_days(proc, p, dates, cfg)
        save_calibration(cal, proc, p)
        s, it = cal["sigma"], cal["intensity"]
        print(f"[{p}] sigma median {s.sigma.median():.4f} USD/sqrt(s); "
              f"{len(it)} intensity fits, k median {it.k.median():.3f} 1/USD, A median {it.A.median():.3f} 1/s")
        fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        ax[0].plot(pd.to_datetime(s.ts_ns[::60], unit="ns"), s.sigma[::60], lw=0.7)
        ax[0].set(ylabel="sigma (USD / sqrt(s))")
        t = pd.to_datetime(it.valid_from_ns, unit="ns")
        ax[1].plot(t, it.A, ".", ms=3)
        ax[1].set(ylabel="A (fills / s)")
        ax[2].plot(t, it.k, ".", ms=3)
        ax[2].set(ylabel="k (1 / USD)", xlabel="time (UTC)")
        fig.suptitle(f"{p}: rolling past-only calibration")
        fig.tight_layout()
        fig.savefig(figs / f"calibration_{p}.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    main()
