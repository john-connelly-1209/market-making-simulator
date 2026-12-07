from __future__ import annotations

import numpy as np
import pandas as pd

from mms.config import NS
from mms.features import asof, imbalance, microprice, mid, rolling_sigma, spread, trade_markouts


def bbo_frame():
    return pd.DataFrame({"ts_ns": [0, NS, 2 * NS], "seg": [0, 0, 0],
                         "bid_px1": [100.0, 100.0, 100.01], "ask_px1": [100.02, 100.02, 100.03],
                         "bid_sz1": [3.0, 1.0, 1.0], "ask_sz1": [1.0, 1.0, 3.0],
                         "bid_px2": [99.99] * 3, "ask_px2": [100.04] * 3, "bid_sz2": [1.0] * 3, "ask_sz2": [1.0] * 3})


def test_basic_features():
    b = bbo_frame()
    np.testing.assert_allclose(mid(b), [100.01, 100.01, 100.02])
    np.testing.assert_allclose(spread(b), [0.02, 0.02, 0.02])
    np.testing.assert_allclose(imbalance(b, 1), [0.5, 0.0, -0.5])
    np.testing.assert_allclose(imbalance(b, 2), [(4 - 2) / 6, 0.0, (2 - 4) / 6])
    # microprice leans toward the thin side: heavy bids -> closer to the ask
    mp = microprice(b)
    assert mp[0] > mid(b)[0] and mp[2] < mid(b)[2] and abs(mp[1] - mid(b)[1]) < 1e-12


def test_asof_strict():
    ts = np.array([10, 20, 30])
    v = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(asof(ts, v, np.array([5, 20, 25])), [np.nan, 2.0, 2.0])
    np.testing.assert_allclose(asof(ts, v, np.array([20]), strict=True), [1.0])


def test_rolling_sigma_known_value_and_past_only():
    n = 4000
    rng = np.random.default_rng(0)
    m = 100 + np.cumsum(rng.normal(0, 0.5, n))
    b = pd.DataFrame({"ts_ns": np.arange(n) * NS + NS // 2, "bid_px1": m - 0.005, "ask_px1": m + 0.005})
    g, s = rolling_sigma(b, 1800)
    assert abs(np.nanmean(s[-500:]) - 0.5) < 0.05
    # past-only: changing the future does not change earlier estimates
    b2 = b.copy()
    b2.loc[3000:, "bid_px1"] += 50
    b2.loc[3000:, "ask_px1"] += 50
    _, s2 = rolling_sigma(b2, 1800)
    k = np.searchsorted(g, b.ts_ns[3000]) - 1
    np.testing.assert_allclose(s[:k], s2[:k])


def test_trade_markouts_sign():
    b = bbo_frame()
    tr = pd.DataFrame({"ts_ns": [NS // 2], "size": [1.0], "aggressor": [1], "price": [100.02]})
    mk = trade_markouts(tr, b, [1, 1.5])
    assert abs(mk["mk_1s"][0]) < 1e-9             # mid unchanged at t+1s
    assert abs(mk["mk_1.5s"][0] - 0.01) < 1e-9    # buyer was right: mid rose 0.01 by t+1.5s (= 2 s)
