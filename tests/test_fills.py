from __future__ import annotations

from mms.fills import ConservativeFill, Order, QueueFill

BUY, SELL = 1, -1


def test_conservative_requires_strict_trade_through():
    fm = ConservativeFill()
    bid = Order(BUY, 100, 2.0, live_ns=10)
    assert fm.on_trade(bid, 20, 100, 5.0, SELL) == 0.0          # at the price: no fill
    assert fm.on_trade(bid, 20, 99, 5.0, SELL) == 2.0           # through: capped at quote size
    assert fm.on_trade(bid, 20, 99, 0.5, SELL) == 0.5           # capped at trade size
    assert fm.on_trade(bid, 20, 99, 5.0, BUY) == 0.0            # wrong aggressor
    ask = Order(SELL, 105, 1.0, live_ns=10)
    assert fm.on_trade(ask, 20, 106, 5.0, BUY) == 1.0
    assert fm.on_trade(ask, 20, 105, 5.0, BUY) == 0.0


def test_no_fill_before_live():
    for fm in (ConservativeFill(), QueueFill()):
        o = Order(BUY, 100, 1.0, live_ns=1000)
        fm.on_place(o, 0.0)
        assert fm.on_trade(o, 999, 50, 10.0, SELL) == 0.0
        assert fm.on_trade(o, 1000, 50, 10.0, SELL) == 1.0


def test_queue_consumed_before_fill():
    fm = QueueFill()
    o = Order(BUY, 100, 1.0, live_ns=0)
    fm.on_place(o, 3.0)
    assert fm.on_trade(o, 1, 100, 2.0, SELL) == 0.0 and o.queue_ahead == 1.0
    assert fm.on_trade(o, 2, 100, 1.5, SELL) == 0.5
    assert o.queue_ahead == 0.0


def test_queue_trade_explains_book_decrease():
    fm = QueueFill()
    o = Order(BUY, 100, 1.0, live_ns=0)
    fm.on_place(o, 4.0)
    fm.on_trade(o, 1, 100, 1.0, SELL)              # queue 4 -> 3
    fm.on_level_change(o, 1, 4.0, 3.0)             # same volume leaves the book: not a cancel
    assert o.queue_ahead == 3.0


def test_queue_cancellations_pro_rata():
    fm = QueueFill()
    o = Order(BUY, 100, 1.0, live_ns=0)
    fm.on_place(o, 2.0)
    fm.on_level_change(o, 1, 2.0, 4.0)             # 2 joins behind
    assert o.queue_ahead == 2.0
    fm.on_level_change(o, 2, 4.0, 2.0)             # 2 cancelled; half came from ahead
    assert abs(o.queue_ahead - 1.0) < 1e-12
    fm.on_level_change(o, 3, 2.0, 0.0)             # level emptied: nothing can be ahead
    assert o.queue_ahead == 0.0


def test_queue_trade_through_fills_outright():
    fm = QueueFill()
    o = Order(SELL, 100, 1.0, live_ns=0)
    fm.on_place(o, 50.0)
    assert fm.on_trade(o, 1, 101, 0.3, BUY) == 0.3
