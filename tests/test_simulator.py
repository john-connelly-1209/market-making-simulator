from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mms.calibrate import calibrate
from mms.config import NS
from mms.events import MarketData
from mms.fills import ConservativeFill, QueueFill
from mms.metrics import summarize
from mms.simulator import SimParams, simulate
from mms.strategies import NaiveStrategy, OracleStrategy, RandomStrategy, make_strategy

H = [1, 5, 10, 30, 60]


def run(md, strat, fm, **kw):
    sp = SimParams(**{"latency_ms": 100, "refresh_ms": 250, **kw})
    return simulate(md, strat, fm, sp, order_size=0.1, q_max=1.0)


@pytest.mark.parametrize("fm", [ConservativeFill(), QueueFill()], ids=["conservative", "queue"])
def test_accounting_identity_end_to_end(synth, fm):
    md = synth["md"]
    res = run(md, NaiveStrategy(0), fm, maker_bp=2.0)
    t = res.totals
    assert len(res.fills) > 20
    assert abs(t["total"] - t["equity_check"]) < 1e-8
    assert abs(t["spread"] + t["adverse"] + t["inventory"] - t["fees"] - t["total"]) < 1e-9
    assert np.all(np.abs(res.fills.inventory_after) <= 1.0 + 1e-9)


def test_no_fills_when_latency_exceeds_data(synth):
    md = synth["md"]
    res = run(md, NaiveStrategy(0), QueueFill(), latency_ms=(md.end_ns - md.start_ns) / 1e6 + 1)
    assert len(res.fills) == 0


def test_fills_only_after_latency(synth):
    """Every fill happens at or after the first moment any quote could be live."""
    md = synth["md"]
    lat = 2000
    res = run(md, NaiveStrategy(0), QueueFill(), latency_ms=lat)
    assert res.fills.ts_ns.min() >= md.start_ns + lat * 1_000_000


def test_oracle_is_wildly_profitable(synth):
    md = synth["md"]
    orc = OracleStrategy(md.bbo.ts_ns.to_numpy(), md.mid(), horizon_s=10)
    res = run(md, orc, QueueFill())
    naive = run(md, NaiveStrategy(0), QueueFill())
    s = summarize(res, md.bbo.ts_ns.to_numpy(), md.mid(), H)
    assert res.totals["total"] > 0
    assert s["markout_10s"] > 0
    assert res.totals["total"] > naive.totals["total"] + abs(naive.totals["total"])


def test_random_strategy_is_adversely_selected(tmp_path, cfg):
    """With only informed takers, random quotes are adversely selected in every run and never beat the oracle.

    Whether random quoting nets a loss depends on the market's spread vs information mix (on this toy
    market it does not reliably), so that check runs on recorded data in scripts/06_validate.py.
    """
    from mms.book import build_product
    from mms.events import available_dates, load
    from mms.synthetic import SyntheticMarket

    from .conftest import PRODUCT, write_raw
    rows = SyntheticMarket(seed=2, noise_rate=0.0, informed_rate=0.3, informed_lead_steps=100).generate(900)
    write_raw(rows, tmp_path / "raw")
    build_product(tmp_path / "raw", tmp_path / "p", PRODUCT, cfg)
    md = load(tmp_path / "p", PRODUCT, available_dates(tmp_path / "p", PRODUCT), cfg)
    results = [run(md, RandomStrategy(0.10, seed=s), QueueFill()) for s in range(10)]
    hz = [10]
    for r in results:
        assert r.totals["adverse"] < 0                                     # adverse selection every time
        assert summarize(r, md.bbo.ts_ns.to_numpy(), md.mid(), hz)["markout_10s"] < 0
    oracle = run(md, OracleStrategy(md.bbo.ts_ns.to_numpy(), md.mid(), 10), QueueFill()).totals["total"]
    assert oracle > max(r.totals["total"] for r in results)


def stale_quote_market():
    """Book jumps up 5 ticks at t=1 s; a buyer sweeps through 100.07 at t=1.2 s."""
    ts = [0, NS, int(1.5 * NS), 3 * NS]
    bbo = pd.DataFrame({"ts_ns": ts, "seg": 0, "bid_px1": [100.00, 100.05, 100.05, 100.05],
                        "ask_px1": [100.01, 100.06, 100.06, 100.06], "bid_sz1": 1.0, "ask_sz1": 1.0})
    tr = pd.DataFrame({"ts_ns": [int(1.2 * NS)], "price": [100.07], "size": [1.0], "aggressor": [1]})
    return MarketData("X", 0.01, bbo, tr, None, pd.DataFrame({"start_ns": [], "end_ns": []}))


def test_profit_falls_as_latency_rises():
    """A slow bot's stale ask is picked off after a jump; a fast bot has already moved it."""
    md = stale_quote_market()
    res = {L: simulate(md, NaiveStrategy(0), ConservativeFill(), SimParams(latency_ms=L, imbalance_levels=(1,)), 0.1, 1.0)
           for L in (0, 100, 500)}
    # 100 ms re-quotes at 1.1 s, before the sweep, so it ties with 0 ms; 500 ms does not
    assert res[0].totals["total"] >= res[100].totals["total"] > res[500].totals["total"]
    assert res[500].fills.price.iloc[0] == 100.01           # filled at the stale price
    assert res[0].fills.price.iloc[0] == 100.06              # moved with the market


def test_no_quotes_during_gap(synth):
    md = synth["md"]
    g0 = md.start_ns + 300 * NS
    g1 = g0 + 120 * NS
    bbo = md.bbo[(md.bbo.ts_ns <= g0) | (md.bbo.ts_ns >= g1)].copy()
    bbo.loc[bbo.ts_ns >= g1, "seg"] = bbo.seg.max() + 1
    g0 = int(bbo.ts_ns[bbo.ts_ns <= g0].iloc[-1])     # as built: gap starts at the last valid row's time
    gaps = pd.DataFrame({"start_ns": [g0], "end_ns": [g1]})
    md2 = MarketData(md.product, md.tick, bbo.reset_index(drop=True), md.trades, None, gaps)
    res = run(md2, NaiveStrategy(0), ConservativeFill())
    f = res.fills
    assert len(f) > 0
    assert not ((f.ts_ns >= g0) & (f.ts_ns < g1)).any()


def test_avellaneda_runs_with_calibration(synth, cfg):
    md = synth["md"]
    c = {**cfg, "calibration": {**cfg["calibration"], "window_s": 300, "step_s": 60},
         "features": {**cfg["features"], "vol_window_s": 120}}
    cal = calibrate(md, c)
    st = make_strategy("avellaneda", cfg, {"gamma": 1.0, "mode": "stationary", "stationary_horizon_s": 60})
    res = simulate(md, st, QueueFill(), SimParams(), 0.1, 1.0, calib=cal)
    assert res.n_decisions > 0
    t = res.totals
    assert abs(t["total"] - t["equity_check"]) < 1e-8
