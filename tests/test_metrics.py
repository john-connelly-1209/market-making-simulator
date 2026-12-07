from __future__ import annotations

import math

import numpy as np
import pandas as pd

from mms.metrics import deflated_sharpe, fill_markouts, hourly_ratio, inventory_stats


def test_inventory_stats_time_weighted():
    path = pd.DataFrame({"ts_ns": [0, 10, 40], "inventory": [0.0, 2.0, -1.0]})
    s = inventory_stats(path, 50)
    # q = 0 for 10, 2 for 30, -1 for 10 -> mean 1.0
    assert abs(s["inv_mean"] - 1.0) < 1e-12
    assert abs(s["inv_std"] - math.sqrt((10 * 1 + 30 * 1 + 10 * 4) / 50)) < 1e-12
    assert s["inv_max"] == 2.0


def test_hourly_ratio():
    assert math.isnan(hourly_ratio(np.array([1.0])))
    x = np.array([1.0, 2.0, 3.0])
    assert abs(hourly_ratio(x) - 2.0 / 1.0) < 1e-12


def test_fill_markouts_sign():
    f = pd.DataFrame({"ts_ns": [0, 0], "side": [1, -1], "mid": [100.0, 100.0], "size": [1.0, 1.0]})
    ns = 1_000_000_000
    mk = fill_markouts(f, np.array([0, ns // 2]), np.array([100.0, 99.0]), [1], end_ns=2 * ns)
    assert list(mk["mk_1s"]) == [-1.0, 1.0]       # buyer adversely selected when price falls


def test_deflated_sharpe_penalises_trials():
    one = deflated_sharpe(0.2, 300, 1, 0.01)
    many = deflated_sharpe(0.2, 300, 200, 0.01)
    assert 0 < many < one <= 1
    assert deflated_sharpe(0.0, 300, 1, 0.0) == 0.5
