"""Phases 4-5: simulate a strategy, or tune one on training days.

    # one run (logged to reports/trials.csv)
    python scripts/05_simulate.py --product BTC-USD --strategy naive --split test
    python scripts/05_simulate.py --product BTC-USD --strategy avellaneda --set gamma=0.3 mode=stationary

    # tune on TRAIN days only: every grid point is logged; the best hourly ratio is saved
    python scripts/05_simulate.py --product BTC-USD --strategy avellaneda --tune gamma=0.01,0.03,0.1,0.3,1
    python scripts/05_simulate.py --product BTC-USD --strategy imbalance --tune imbalance_skew_usd=0,0.005,0.01

Tuned values are written to reports/tuned_params.json and used by 06_validate.py.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

from mms.config import load_config, path
from mms.runner import run_and_log


def parse_val(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = parse_val(v)
    return out


def load_tuned(cfg: dict) -> dict:
    p = path(cfg, "reports") / "tuned_params.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--strategy", required=True, choices=["naive", "skew", "avellaneda", "imbalance", "random", "oracle"])
    ap.add_argument("--split", default="test", choices=["train", "test", "all"])
    ap.add_argument("--fill-model", default=None, choices=["queue", "conservative"])
    ap.add_argument("--fees", default="zero", choices=["zero", "institutional", "retail"])
    ap.add_argument("--latency", type=float, default=None, help="ms")
    ap.add_argument("--set", nargs="*", default=[], help="parameter overrides key=value")
    ap.add_argument("--tune", nargs="*", default=[], help="grid key=v1,v2,... (train days only)")
    ap.add_argument("--use-tuned", action="store_true", help="apply reports/tuned_params.json")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    cfg = load_config()
    fm = a.fill_model or cfg["fills"]["model"]
    overrides = {}
    if a.use_tuned:
        overrides.update(load_tuned(cfg).get(a.product, {}).get(a.strategy, {}))
    overrides.update(parse_sets(a.set))

    if not a.tune:
        out = run_and_log(cfg, a.product, a.split, a.strategy, overrides, fm, a.fees, a.latency, note=a.note)
        print(json.dumps({"params": out.params, **out.summary}, indent=2, default=str))
        return

    keys = [t.split("=", 1)[0] for t in a.tune]
    values = [[parse_val(x) for x in t.split("=", 1)[1].split(",")] for t in a.tune]
    best, best_ratio = None, -math.inf
    for combo in itertools.product(*values):
        ov = {**overrides, **dict(zip(keys, combo))}
        out = run_and_log(cfg, a.product, "train", a.strategy, ov, fm, a.fees, a.latency,
                          note=f"tune {a.note}".strip(), save=False)
        r = out.summary["hourly_ratio"]
        print(f"{dict(zip(keys, combo))}: hourly_ratio={r:.4f} total={out.summary['total_pnl']:.2f} "
              f"fills={out.summary['n_fills']}")
        if math.isfinite(r) and r > best_ratio:
            best, best_ratio = dict(zip(keys, combo)), r
    if best is None:
        print("no grid point produced a finite hourly ratio; nothing saved")
        return
    p = path(cfg, "reports") / "tuned_params.json"
    tuned = load_tuned(cfg)
    tuned.setdefault(a.product, {}).setdefault(a.strategy, {}).update(best)
    p.write_text(json.dumps(tuned, indent=2))
    print(f"best on train: {best} (hourly_ratio {best_ratio:.4f}); saved to {p}")


if __name__ == "__main__":
    main()
