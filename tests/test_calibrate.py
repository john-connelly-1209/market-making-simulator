from __future__ import annotations

import numpy as np

from mms.calibrate import calibrate, fit_intensity, rolling_intensity


def test_fit_recovers_exponential():
    rng = np.random.default_rng(0)
    A_true, k_true, dur = 2.0, 40.0, 10_000.0
    # per-side rate of reaching delta = A exp(-k delta): distances of 2*A*dur prints are Exp(k)
    d = rng.exponential(1 / k_true, int(2 * A_true * dur))
    A, k, _ = fit_intensity(d, dur, np.linspace(0, 0.1, 11))
    assert abs(k - k_true) / k_true < 0.05
    assert abs(A - A_true) / A_true < 0.05


def test_rolling_intensity_uses_past_only(synth, cfg):
    md = synth["md"]
    c = {**cfg, "calibration": {**cfg["calibration"], "window_s": 300, "step_s": 60}}
    a = rolling_intensity(md.trades, md.bbo, c)
    assert len(a) > 5
    cut = int(a.valid_from_ns.iloc[len(a) // 2])
    tr2 = md.trades.copy()
    tr2.loc[tr2.ts_ns >= cut, "price"] += 5.0          # corrupt the future
    b = rolling_intensity(tr2, md.bbo, c)
    early_a = a[a.valid_from_ns <= cut].reset_index(drop=True)
    early_b = b[b.valid_from_ns <= cut].reset_index(drop=True)
    assert early_a.equals(early_b)


def test_calibrate_outputs(synth, cfg):
    c = {**cfg, "calibration": {**cfg["calibration"], "window_s": 300, "step_s": 60},
         "features": {**cfg["features"], "vol_window_s": 120}}
    out = calibrate(synth["md"], c)
    assert out["sigma"].sigma.notna().sum() > 100
    it = out["intensity"].dropna()
    assert len(it) > 0 and (it.k > 0).all() and (it.A > 0).all()
