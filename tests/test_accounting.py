from __future__ import annotations

import numpy as np

from mms.accounting import Account, decompose

NS = 1_000_000_000


def hand_built():
    acct = Account(maker_bp=1.0, taker_bp=5.0)
    acct.fill(1 * NS, +1, 99.99, 2.0, 100.00)       # buy 2 below mid
    acct.fill(3 * NS, -1, 100.06, 1.0, 100.05)      # sell 1 above mid
    acct.fill(5 * NS, -1, 99.95, 3.0, 99.97)        # sell 3 below mid (paid the spread)
    acct.fill(6 * NS, +1, 100.10, 2.0, 100.05, taker=True)
    return acct


def test_cash_and_inventory_conserved():
    a = hand_built()
    fees = sum(p * s * bp * 1e-4 for p, s, bp in [(99.99, 2, 1), (100.06, 1, 1), (99.95, 3, 1), (100.10, 2, 5)])
    cash = -99.99 * 2 + 100.06 + 99.95 * 3 - 100.10 * 2 - fees
    assert abs(a.cash - cash) < 1e-9
    assert abs(a.inventory - 0.0) < 1e-12
    assert abs(a.fees - fees) < 1e-12
    f = a.fills_frame()
    assert list(f.inventory_after) == [2.0, 1.0, -2.0, 0.0]


def test_accounting_identity():
    a = hand_built()
    a.fill(7 * NS, +1, 100.0, 0.5, 100.01)           # end with open inventory
    mid_ts = np.array([0, 2, 4, 6, 8, 20]) * NS
    mids = np.array([100.0, 100.05, 99.97, 100.05, 100.2, 100.3])
    for h in (1, 10, 100):
        f, tot = decompose(a.fills_frame(), mid_ts, mids, 20 * NS, h * NS)
        assert abs(tot["total"] - a.equity(100.3)) < 1e-9
        assert abs(f.spread_pnl.sum() + f.adverse_pnl.sum() + f.inventory_pnl.sum() - f.fee.sum() - tot["total"]) < 1e-9
    # spread capture sign: buying below mid is positive
    assert f.spread_pnl.iloc[0] > 0 and f.spread_pnl.iloc[2] < 0
