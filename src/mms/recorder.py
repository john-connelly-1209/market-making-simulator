"""Coinbase Advanced Trade websocket recorder.

Design (README 3.2):
- One websocket connection per product. ``sequence_num`` is per connection and
  increments by 1 across all channels (verified live 2026-10-03), so any jump is
  a dropped message.
- Every message is appended, unparsed, to an hourly spool file (JSON lines)
  before anything else happens. At the hour rollover the spool is converted to
  ``data/raw/product=P/date=D/P_DTHH_<run>.parquet`` (zstd) and removed only
  after the Parquet file has been read back and its row count checked.
- On disconnect, stale feed or a sequence gap: log it to
  ``data/raw/_meta/gaps.csv``, reconnect with backoff and resubscribe (which
  delivers a fresh snapshot). Downstream book building re-derives gaps from
  the raw sequence numbers, so the book is reproducible from raw files alone.
- Optional checkpoint connections take an independent level2 snapshot every
  ``checkpoint_interval_s`` for validating book reconstruction. They are
  stored with ``conn_id`` starting with ``ckpt-``.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .config import NS, iso_to_ns

log = logging.getLogger("mms.recorder")

RAW_SCHEMA = pa.schema(
    [
        ("recv_ns", pa.int64()),        # local receive time, UTC ns
        ("conn_id", pa.string()),       # connection identifier
        ("sequence_num", pa.int64()),   # exchange per-connection sequence (-1 if absent)
        ("channel", pa.string()),
        ("exch_ts_ns", pa.int64()),     # message 'timestamp', UTC ns (-1 if absent)
        ("raw", pa.string()),           # the message exactly as received
    ]
)

GAP_FIELDS = ["ts_ns", "product", "conn_id", "kind", "detail"]


def subscribe_messages(product: str, channels: list[str]) -> list[dict[str, Any]]:
    """Subscribe messages for one product. One channel per message (API requirement)."""
    return [{"type": "subscribe", "product_ids": [product], "channel": ch} for ch in channels]


def hour_key(ns: int) -> str:
    """'YYYY-MM-DDTHH' for a UTC ns timestamp."""
    return time.strftime("%Y-%m-%dT%H", time.gmtime(ns // NS))


def raw_row(recv_ns: int, conn_id: str, msg: str) -> dict[str, Any]:
    """Extract the indexing fields from a raw message without altering it."""
    seq, chan, ts = -1, "", -1
    try:
        d = json.loads(msg)
        seq = int(d.get("sequence_num", -1))
        chan = str(d.get("channel", ""))
        if d.get("timestamp"):
            ts = iso_to_ns(d["timestamp"])
    except (ValueError, TypeError):
        chan = "unparseable"
    return {"recv_ns": recv_ns, "conn_id": conn_id, "sequence_num": seq,
            "channel": chan, "exch_ts_ns": ts, "raw": msg}


def spool_to_parquet(spool: Path, raw_root: Path, product: str) -> Path | None:
    """Convert one spool file to an hourly Parquet file; delete the spool only after verification."""
    rows = []
    with open(spool, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                log.warning("truncated spool line in %s (crash mid-write); skipped", spool.name)
                continue
            rows.append(raw_row(rec["recv_ns"], rec["conn_id"], rec["msg"]))
    if not rows:
        spool.unlink()
        return None
    hk = spool.stem.split("_")[0]           # YYYY-MM-DDTHH
    run = spool.stem.split("_", 1)[1]
    date = hk[:10]
    out_dir = raw_root / f"product={product}" / f"date={date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{product}_{hk}_{run}.parquet"
    if out.exists():                        # never overwrite raw data
        out = out_dir / f"{product}_{hk}_{run}_{uuid.uuid4().hex[:6]}.parquet"
    table = pa.Table.from_pylist(rows, schema=RAW_SCHEMA)
    pq.write_table(table, out, compression="zstd")
    if pq.read_metadata(out).num_rows != len(rows):
        raise IOError(f"row count mismatch writing {out}")
    spool.unlink()
    return out


@dataclass
class ProductRecorder:
    """Records one product over a sequence of websocket connections."""

    product: str
    raw_root: Path
    cfg: dict
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
    stop: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.spool_dir = self.raw_root / "_spool" / self.product
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir = self.raw_root / "_meta"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self._spool_f = None
        self._spool_hour: str | None = None
        self._last_fsync = 0.0
        self.n_msgs = 0
        self.n_gaps = 0
        self._converters: list[threading.Thread] = []

    # ---- storage -----------------------------------------------------------------
    def _spool_path(self, hk: str) -> Path:
        return self.spool_dir / f"{hk}_{self.run_id}.jsonl"

    def write_raw(self, recv_ns: int, conn_id: str, msg: str) -> None:
        """Append one raw message to the current hourly spool (first thing done with any message)."""
        hk = hour_key(recv_ns)
        if hk != self._spool_hour:
            self._rotate(hk)
        self._spool_f.write(json.dumps({"recv_ns": recv_ns, "conn_id": conn_id, "msg": msg}) + "\n")
        self.n_msgs += 1
        now = time.monotonic()
        if now - self._last_fsync > self.cfg["recorder"]["flush_interval_s"]:
            self._spool_f.flush()
            os.fsync(self._spool_f.fileno())
            self._last_fsync = now

    def _rotate(self, hk: str) -> None:
        old = None
        if self._spool_f is not None:
            self._spool_f.flush()
            os.fsync(self._spool_f.fileno())
            self._spool_f.close()
            old = self._spool_path(self._spool_hour)
        self._spool_hour = hk
        self._spool_f = open(self._spool_path(hk), "a", encoding="utf-8")
        if old is not None and old.exists():
            # convert off the event loop so the websocket keeps being read
            t = threading.Thread(target=self._convert, args=(old,), daemon=False)
            t.start()
            self._converters.append(t)

    def _convert(self, spool: Path) -> None:
        try:
            out = spool_to_parquet(spool, self.raw_root, self.product)
            log.info("%s: wrote %s", self.product, out)
        except Exception:
            log.exception("%s: spool conversion failed for %s (spool kept)", self.product, spool)

    def close(self) -> None:
        """Flush and convert the open spool."""
        for t in self._converters:
            t.join()
        if self._spool_f is not None:
            self._spool_f.flush()
            os.fsync(self._spool_f.fileno())
            self._spool_f.close()
            self._spool_f = None
            p = self._spool_path(self._spool_hour)
            if p.exists():
                spool_to_parquet(p, self.raw_root, self.product)

    def log_gap(self, conn_id: str, kind: str, detail: str = "") -> None:
        """Append a row to the recorder gap log (append-only)."""
        p = self.meta_dir / "gaps.csv"
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=GAP_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"ts_ns": time.time_ns(), "product": self.product,
                        "conn_id": conn_id, "kind": kind, "detail": detail})
        if kind in ("disconnect", "seq_gap", "stale"):
            self.n_gaps += 1

    # ---- connection loop ---------------------------------------------------------
    async def run(self) -> None:
        """Connect, record, and reconnect until ``stop`` is set."""
        import websockets

        rc = self.cfg["recorder"]
        backoff = rc["reconnect_backoff_s"]
        attempt = 0
        while not self.stop.is_set():
            conn_id = f"{self.product}-{uuid.uuid4().hex[:8]}"
            try:
                async with websockets.connect(rc["url"], max_size=None, ping_interval=20,
                                              open_timeout=15) as ws:
                    for m in subscribe_messages(self.product, rc["channels"]):
                        await ws.send(json.dumps(m))
                    self.log_gap(conn_id, "connect")
                    attempt = 0
                    await self._consume(ws, conn_id)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network errors of all kinds -> reconnect
                self.log_gap(conn_id, "disconnect", repr(e)[:200])
                log.warning("%s: connection %s ended: %r", self.product, conn_id, e)
            if self.stop.is_set():
                break
            delay = backoff[min(attempt, len(backoff) - 1)]
            attempt += 1
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def _consume(self, ws, conn_id: str) -> None:
        stale = self.cfg["recorder"]["stale_timeout_s"]
        last_seq = None
        while not self.stop.is_set():
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=stale)
            except asyncio.TimeoutError:
                self.log_gap(conn_id, "stale", f"no message for {stale}s")
                return
            recv_ns = time.time_ns()
            if isinstance(msg, bytes):
                msg = msg.decode("utf-8", "replace")
            self.write_raw(recv_ns, conn_id, msg)   # raw first
            m = re.search(r'"sequence_num"\s*:\s*(\d+)', msg)
            if m:
                seq = int(m.group(1))
                if last_seq is not None and seq != last_seq + 1:
                    self.log_gap(conn_id, "seq_gap", f"{last_seq}->{seq}")
                    return  # reconnect for a fresh snapshot
                last_seq = seq
            if '"type":"error"' in msg.replace(" ", ""):
                self.log_gap(conn_id, "disconnect", msg[:200])
                return


async def checkpoint_loop(rec: ProductRecorder) -> None:
    """Periodically open a short independent connection and store its level2 snapshot."""
    import websockets

    rc = rec.cfg["recorder"]
    while not rec.stop.is_set():
        try:
            await asyncio.wait_for(rec.stop.wait(), timeout=rc["checkpoint_interval_s"])
            return
        except asyncio.TimeoutError:
            pass
        conn_id = f"ckpt-{rec.product}-{uuid.uuid4().hex[:8]}"
        try:
            async with websockets.connect(rc["url"], max_size=None, open_timeout=15) as ws:
                await ws.send(json.dumps(subscribe_messages(rec.product, ["level2"])[0]))
                t_end = time.monotonic() + rc["checkpoint_listen_s"]
                while time.monotonic() < t_end:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=max(0.1, t_end - time.monotonic()))
                    except asyncio.TimeoutError:
                        break
                    if isinstance(msg, bytes):
                        msg = msg.decode("utf-8", "replace")
                    rec.write_raw(time.time_ns(), conn_id, msg)
                    if '"snapshot"' in msg:
                        break
        except Exception as e:
            log.warning("%s: checkpoint failed: %r", rec.product, e)


def recover_spools(raw_root: Path) -> list[Path]:
    """Convert spool files left behind by a crashed run."""
    out = []
    spool_root = raw_root / "_spool"
    if not spool_root.exists():
        return out
    for pdir in spool_root.iterdir():
        for sp in sorted(pdir.glob("*.jsonl")):
            r = spool_to_parquet(sp, raw_root, pdir.name)
            if r:
                out.append(r)
    return out


async def record(cfg: dict, raw_root: Path, products: list[str], duration_s: float | None = None,
                 checkpoints: bool = True) -> list[ProductRecorder]:
    """Record ``products`` until ``duration_s`` elapses (or forever) or the task is cancelled."""
    recovered = recover_spools(raw_root)
    if recovered:
        log.info("recovered %d spool files from a previous run", len(recovered))
    stop = asyncio.Event()
    recs = [ProductRecorder(p, raw_root, cfg, stop=stop) for p in products]
    tasks = [asyncio.create_task(r.run()) for r in recs]
    if checkpoints:
        tasks += [asyncio.create_task(checkpoint_loop(r)) for r in recs]
    try:
        if duration_s is None:
            await asyncio.gather(*tasks)
        else:
            await asyncio.sleep(duration_s)
    finally:
        stop.set()
        await asyncio.wait(tasks, timeout=10)
        for t in tasks:
            t.cancel()
        for r in recs:
            r.close()
    return recs
