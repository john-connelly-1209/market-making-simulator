from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mms.events import BBO, BOOK, GAP, TRADE, MarketData, aggressor_from_side, merge_events


def test_aggressor_conversion():
    s = np.array([1, -1], dtype=np.int8)
    assert list(aggressor_from_side(s, "maker")) == [-1, 1]
    assert list(aggressor_from_side(s, "taker")) == [1, -1]
    with pytest.raises(ValueError):
        aggressor_from_side(s, "unverified")


def test_merge_orders_by_time_then_kind():
    bbo = pd.DataFrame({"ts_ns": [10, 20], "seg": [0, 0], "bid_px1": [1.0, 1.0], "ask_px1": [1.01, 1.01],
                        "bid_sz1": [1.0, 1.0], "ask_sz1": [1.0, 1.0]})
    tr = pd.DataFrame({"ts_ns": [20, 5], "price": [1.0, 1.0], "size": [1.0, 1.0], "aggressor": [1, -1]})
    bu = pd.DataFrame({"ts_ns": [20], "seg": [0], "side": [1], "price_tick": [100], "qty": [1.0], "is_snapshot": [False]})
    gaps = pd.DataFrame({"start_ns": [20], "end_ns": [30]})
    ev = merge_events(MarketData("X", 0.01, bbo, tr, bu, gaps))
    assert list(ev.ts) == [5, 10, 20, 20, 20, 21]
    assert list(ev.kind) == [TRADE, BBO, TRADE, BOOK, BBO, GAP]     # gap begins after the last valid row
    assert np.all(np.diff(ev.ts) >= 0)


def test_loaded_data_is_time_ordered(synth):
    md = synth["md"]
    assert md.bbo.ts_ns.is_monotonic_increasing
    assert md.trades.ts_ns.is_monotonic_increasing
    assert set(md.trades.aggressor.unique()) <= {-1, 1}
