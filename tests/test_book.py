from __future__ import annotations

import json

import numpy as np

from mms.book import ASK, BID, BookBuilder, OrderBook, build_product, gaps_from_segments, verify_side_convention
from mms.synthetic import SyntheticMarket

from .conftest import PRODUCT, write_raw


def feed(rows, tick=0.01, **kw) -> BookBuilder:
    b = BookBuilder(tick, **kw)
    for recv, conn, msg in rows:
        b.process(recv, conn, json.loads(msg).get("sequence_num", -1), msg)
    b.finish()
    return b


def test_orderbook_basics():
    ob = OrderBook(0.01)
    ob.set_level(BID, ob.to_tick("100.01"), 2.0)
    ob.set_level(BID, ob.to_tick("100.00"), 1.0)
    ob.set_level(ASK, ob.to_tick("100.03"), 3.0)
    assert ob.best_bid_tick() == 10001 and ob.best_ask_tick() == 10003
    assert abs(ob.mid() - 100.02) < 1e-12
    ob.set_level(BID, 10001, 0.0)
    assert ob.best_bid_tick() == 10000
    assert ob.top(BID, 5) == [(10000, 1.0)]
    assert ob.size_at(ASK, 10003) == 3.0 and not ob.crossed()


def test_tick_conversion_exact_for_awkward_floats():
    ob = OrderBook(0.01)
    for s in ["84834.63", "0.07", "1.15", "99999.99", "3005.29"]:
        assert ob.to_tick(s) * 1 == int(s.replace(".", ""))


def test_reconstruction_matches_final_book_exactly():
    m = SyntheticMarket(seed=3)
    rows = m.generate(120)
    b = feed(rows)
    got_b = {k: v for k, v in b.book.top(BID, 10**6)}
    got_a = {k: v for k, v in b.book.top(ASK, 10**6)}
    assert got_b.keys() == m.final_bids.keys() and got_a.keys() == m.final_asks.keys()
    for k in got_b:
        assert abs(got_b[k] - m.final_bids[k]) < 1e-8
    for k in got_a:
        assert abs(got_a[k] - m.final_asks[k]) < 1e-8
    assert len(b.segments) == 1 and not b.book.crossed()


def test_book_matches_fresh_snapshot_at_checkpoints():
    """Independent snapshots taken mid-stream must match the reconstructed book to the cent."""
    m = SyntheticMarket(seed=4)
    rows = m.generate(60)
    # second market instance with same seed replays the same book; take snapshots of its state
    checkpoints = []
    for cut in (300, 700, 1100):
        m2 = SyntheticMarket(seed=4)
        sub = m2.generate(60)
        # book state after message `cut` = rebuild prefix, then emit as an independent snapshot
        pre = feed(sub[:cut])
        ts_ns = pre.last_ts
        ups = [{"side": "bid", "event_time": _iso(ts_ns), "price_level": f"{k*0.01:.2f}", "new_quantity": f"{v:.8f}"}
               for k, v in pre.book.top(BID, 10**6)]
        ups += [{"side": "offer", "event_time": _iso(ts_ns), "price_level": f"{k*0.01:.2f}", "new_quantity": f"{v:.8f}"}
                for k, v in pre.book.top(ASK, 10**6)]
        msg = json.dumps({"channel": "l2_data", "sequence_num": 0, "events": [{"type": "snapshot", "updates": ups}]})
        checkpoints.append((sub[cut - 1][0] + 1, "ckpt-x", msg))
    allrows = sorted(rows + checkpoints, key=lambda r: r[0])
    b = feed(allrows)
    ck = b.checkpoints_frame()
    assert len(ck) == 3 and ck.matched.all()


def _iso(ns):
    from mms.synthetic import _iso as f
    return f(ns)


def test_sequence_gap_detected_on_dropped_message():
    m = SyntheticMarket(seed=5)
    rows = m.generate(60, drop_seq=200)
    b = feed(rows)
    assert len(b.segments) == 1
    assert b.segments[0].end_reason.startswith("seq_gap 199->201")
    assert not b.valid


def test_reconnect_starts_new_segment_and_gap_table():
    m = SyntheticMarket(seed=6)
    rows = m.generate(60, reconnect_at_s=30)
    b = feed(rows)
    assert len(b.segments) == 2
    g = gaps_from_segments(b.segments_frame())
    assert len(g) == 1 and g.reason[0] == "conn_end" and g.duration_s[0] >= 0


def test_trades_deduplicated_across_connections():
    m = SyntheticMarket(seed=7)
    rows = m.generate(30)
    trade_msgs = [r for r in rows if '"market_trades"' in r[2]]
    dup = [(rows[-1][0] + 1, "other-conn", trade_msgs[-1][2])]
    b = feed(rows + dup)
    tab = b.tables()["trades"]
    assert tab.trade_id.is_unique


def test_side_convention_verified_as_maker(synth):
    md = synth["md"]
    tr = md.trades.copy()
    res = verify_side_convention(tr, md.bbo)
    assert res["convention"] == "maker" and res["n"] > 100


def test_build_is_reproducible_from_raw(tmp_path, cfg):
    rows = SyntheticMarket(seed=8).generate(90)
    write_raw(rows, tmp_path / "raw")
    import pandas as pd
    outs = []
    for k in range(2):
        build_product(tmp_path / "raw", tmp_path / f"p{k}", PRODUCT, cfg)
        outs.append(pd.concat([pd.read_parquet(f) for f in sorted((tmp_path / f"p{k}").rglob("bbo.parquet"))]))
    assert outs[0].equals(outs[1])
    assert np.all(outs[0].bid_px1 < outs[0].ask_px1)
