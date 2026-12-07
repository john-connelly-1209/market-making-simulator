from __future__ import annotations

import math

from mms.config import NS
from mms.strategies import AvellanedaStoikov, ImbalanceAS, NaiveStrategy, SkewStrategy, make_strategy
from mms.strategies.base import MarketState


def state(q=0.0, **kw):
    d = dict(ts_ns=0, best_bid=100.00, best_ask=100.04, bid_size=1.0, ask_size=1.0, mid=100.02, microprice=100.02,
             imbalance={1: 0.0, 5: 0.0}, sigma=0.05, A=1.0, k=20.0, inventory=q, tick=0.01, order_size=1.0, q_max=3.0)
    d.update(kw)
    return MarketState(**d)


def test_naive_touch_and_inside():
    q = NaiveStrategy(0).quote(state())
    assert (q.bid, q.ask) == (100.00, 100.04)
    q = NaiveStrategy(1).quote(state())
    assert abs(q.bid - 100.01) < 1e-9 and abs(q.ask - 100.03) < 1e-9
    q = NaiveStrategy(1).quote(state(best_ask=100.01, mid=100.005))   # one-tick spread: stay at touch
    assert (q.bid, q.ask) == (100.00, 100.01)


def test_inventory_cap_stops_one_side():
    q = NaiveStrategy(0).quote(state(q=3.0))
    assert q.bid is None and q.ask is not None
    q = NaiveStrategy(0).quote(state(q=-2.5))
    assert q.ask is None or q.ask_size == 0.5
    assert q.bid_size == 1.0


def test_skew_moves_quotes_against_inventory():
    s = SkewStrategy(0.01, 0.02)
    q0, q1 = s.quote(state(q=0)), s.quote(state(q=2))
    assert q1.bid < q0.bid and q1.ask < q0.ask
    assert abs((q0.bid - q1.bid) - 0.04) < 1e-12


def test_avellaneda_formula():
    g, sig, k, tl = 0.5, 0.05, 20.0, 300.0
    st = AvellanedaStoikov(g, mode="stationary", stationary_horizon_s=tl)
    q = st.quote(state(q=1.0))
    r = 100.02 - 1.0 * g * sig**2 * tl
    delta = g * sig**2 * tl + 2 / g * math.log(1 + g / k)
    assert abs(q.bid - (r - delta / 2)) < 1e-12 and abs(q.ask - (r + delta / 2)) < 1e-12


def test_avellaneda_rolling_session_time_left():
    st = AvellanedaStoikov(0.1, session_s=3600, mode="rolling")
    assert st.time_left(0) == 3600
    assert abs(st.time_left(3599 * NS) - 1.0) < 1e-9
    assert st.time_left(3600 * NS) == 3600


def test_avellaneda_waits_for_calibration():
    assert AvellanedaStoikov(0.1).quote(state(k=float("nan"))) is None


def test_imbalance_shifts_toward_predicted_move():
    base = ImbalanceAS(0.5, use_microprice=False, imbalance_skew_usd=0.02, mode="stationary")
    q0 = base.quote(state())
    q1 = base.quote(state(imbalance={1: 1.0, 5: 0.0}))
    assert abs((q1.bid - q0.bid) - 0.02) < 1e-12


def test_factory(cfg):
    for n in ("naive", "skew", "avellaneda", "imbalance", "random"):
        assert make_strategy(n, cfg).name
    assert make_strategy("avellaneda", cfg, {"gamma": 0.3}).gamma == 0.3
