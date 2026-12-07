from __future__ import annotations

import math

import numpy as np

from mms.runner import reprice_fees, run, split_dates


def test_split_dates(cfg):
    d = [f"2026-01-{i:02d}" for i in range(1, 15)]
    tr, te = split_dates(d, cfg, "train"), split_dates(d, cfg, "test")
    assert len(tr) == 8 and len(te) == 6 and tr + te == d
    assert max(tr) < min(te)


def test_run_aggregates_and_reprices(synth, cfg):
    root = synth["root"] / "processed"
    out = run(cfg, "SYN-USD", synth["dates"], "naive", fill_model="queue", fee_scenario="zero", processed=root)
    s = out.summary
    assert s["n_fills"] == len(out.fills) > 0
    assert abs(s["spread_pnl"] + s["adverse_pnl"] + s["inventory_pnl"] - s["fees"] - s["total_pnl"]) < 1e-9
    assert "markout_10s" in s and math.isfinite(s["spread_capture_per_unit"])
    r = reprice_fees(out, cfg, "retail")
    expected = (out.fills.price * out.fills["size"]).sum() * cfg["fees"]["retail"]["maker_bp"] * 1e-4
    assert abs(r.summary["fees"] - expected) < 1e-9
    assert abs(r.summary["total_pnl"] - (s["total_pnl"] - expected)) < 1e-9
    # direct simulation at retail fees gives the same answer
    direct = run(cfg, "SYN-USD", synth["dates"], "naive", fill_model="queue", fee_scenario="retail", processed=root)
    assert abs(direct.summary["total_pnl"] - r.summary["total_pnl"]) < 1e-9
    np.testing.assert_allclose(direct.hourly.pnl.to_numpy(), r.hourly.pnl.to_numpy(), atol=1e-9)
