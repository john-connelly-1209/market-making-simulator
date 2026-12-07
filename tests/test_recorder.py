from __future__ import annotations

import asyncio
import json

import pyarrow.parquet as pq

from mms.config import NS
from mms.recorder import ProductRecorder, raw_row, recover_spools, spool_to_parquet, subscribe_messages


def test_subscribe_one_channel_per_message():
    msgs = subscribe_messages("BTC-USD", ["level2", "market_trades", "heartbeats"])
    assert [m["channel"] for m in msgs] == ["level2", "market_trades", "heartbeats"]
    assert all(m["type"] == "subscribe" and m["product_ids"] == ["BTC-USD"] for m in msgs)


def test_raw_row_keeps_message_verbatim():
    msg = '{"channel":"l2_data","timestamp":"2026-10-04T00:20:03.360716647Z","sequence_num":7,"events":[]}'
    r = raw_row(123, "c1", msg)
    assert r["raw"] == msg
    assert r["sequence_num"] == 7 and r["channel"] == "l2_data"
    assert r["exch_ts_ns"] % NS == 360716647
    bad = raw_row(1, "c1", "not json")
    assert bad["raw"] == "not json" and bad["channel"] == "unparseable"


def test_spool_roundtrip_and_truncated_line(tmp_path):
    sp_dir = tmp_path / "_spool" / "X-USD"
    sp_dir.mkdir(parents=True)
    sp = sp_dir / "2026-10-04T00_run1.jsonl"
    with open(sp, "w") as f:
        for i in range(5):
            f.write(json.dumps({"recv_ns": i, "conn_id": "c", "msg": json.dumps({"sequence_num": i})}) + "\n")
        f.write('{"recv_ns": 9, "conn_')           # crash mid-write
    out = spool_to_parquet(sp, tmp_path, "X-USD")
    assert out is not None and out.exists() and not sp.exists()
    t = pq.read_table(out).to_pandas()
    assert list(t.sequence_num) == [0, 1, 2, 3, 4]
    assert "product=X-USD" in str(out) and "date=2026-10-04" in str(out)


def test_never_overwrites_existing_raw(tmp_path):
    for _ in range(2):
        sp_dir = tmp_path / "_spool" / "X-USD"
        sp_dir.mkdir(parents=True, exist_ok=True)
        sp = sp_dir / "2026-10-04T00_run1.jsonl"
        sp.write_text(json.dumps({"recv_ns": 1, "conn_id": "c", "msg": "{}"}) + "\n")
        spool_to_parquet(sp, tmp_path, "X-USD")
    assert len(list((tmp_path / "product=X-USD").rglob("*.parquet"))) == 2


def test_hour_rotation_and_recovery(tmp_path, cfg):
    async def go():
        rec = ProductRecorder("X-USD", tmp_path, cfg)
        h0 = 1_780_000_000 // 3600 * 3600 * NS
        rec.write_raw(h0 + 1, "c", "{}")
        rec.write_raw(h0 + 3600 * NS + 1, "c", "{}")       # next hour -> first spool converted
        for t in rec._converters:
            t.join()
        assert len(list((tmp_path / "product=X-USD").rglob("*.parquet"))) == 1
        rec._spool_f.flush()                               # simulate crash: spool left behind
        return rec
    rec = asyncio.run(go())
    rec._spool_f.close()
    rec._spool_f = None
    recovered = recover_spools(tmp_path)
    assert len(recovered) == 1
    assert len(list((tmp_path / "product=X-USD").rglob("*.parquet"))) == 2


class FakeWS:
    def __init__(self, msgs):
        self.msgs = list(msgs)

    async def recv(self):
        if not self.msgs:
            await asyncio.sleep(10)
        return self.msgs.pop(0)


def test_recorder_detects_dropped_message(tmp_path, cfg):
    msgs = [json.dumps({"channel": "heartbeats", "sequence_num": s, "events": []}) for s in (0, 1, 2, 4, 5)]

    async def go():
        rec = ProductRecorder("X-USD", tmp_path, cfg)
        await rec._consume(FakeWS(msgs), "conn-a")
        return rec
    rec = asyncio.run(go())
    rec.close()
    gaps = (tmp_path / "_meta" / "gaps.csv").read_text()
    assert "seq_gap" in gaps and "2->4" in gaps
    assert rec.n_msgs == 4          # the message revealing the gap is still stored raw
