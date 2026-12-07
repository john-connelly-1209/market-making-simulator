# Phase 1: Recorder

Status: **code complete and tested; the 14-day recording has not started yet.**

## Schema notes (verified live against `wss://advanced-trade-ws.coinbase.com`, 2026-10-04 00:20 UTC)

- No authentication was needed for `level2`, `market_trades` and `heartbeats`.
- Subscribe sends one message per channel: `{"type":"subscribe","product_ids":["BTC-USD"],"channel":"level2"}`.
- Every message has `channel`, `timestamp` (RFC3339, ns precision), `sequence_num` and `events`.
- **`sequence_num` is per connection and shared across all subscribed channels.** It starts at 0 and increases
  by exactly 1 per message. Any jump means a dropped message. The recorder logs it and reconnects to get a
  fresh snapshot. The book builder independently ends the segment at the jump.
- Level 2 data arrives on channel **`l2_data`** (not `level2`). The first event is `type: snapshot`, then
  `type: update`. Each update is `{side: "bid"|"offer", event_time, price_level, new_quantity}`, and
  `new_quantity` = "0" removes the level.
- `market_trades` starts with a `snapshot` event of recent trades (re-sent on every reconnect; deduplicated
  by `trade_id`), then `update` events batched over about 250 ms. Each trade has `trade_id, price, size, time, side`.
- `heartbeats` carry `heartbeat_counter` and `current_time`.

## `market_trades.side` convention

First live sample (20 s, BTC-USD): prints at the best bid (84834.63) were labelled `BUY`, and prints at the
best ask (84834.64) were labelled `SELL`. So **`side` appears to be the maker side**, and the aggressor is the
opposite. This must be confirmed on the full sample. `scripts/02_build_books.py` compares every trade with
the BBO just before it and reports the result. Simulation refuses to run until
`products.<P>.side_convention` in `config.yaml` is set to the verified value.

**Smoke recording (10 min, 2026-10-04 00:46–00:56 UTC):** of the prints at the touch, 99.4% (BTC-USD, n=1,634)
and 99.7% (ETH-USD, n=651) follow the maker-side convention. `side_convention: maker` is set in config.yaml,
and `02_build_books.py` re-checks it on the full sample.

## Storage

- Raw: `data/raw/product=P/date=D/P_DTHH_<run>.parquet` (zstd). One row per message, with columns
  `recv_ns, conn_id, sequence_num, channel, exch_ts_ns, raw`. `raw` is the message exactly as received.
- Each message is appended to an hourly JSON-lines spool before anything else happens. At the hour
  rollover the spool is converted to Parquet in a background thread. The spool is deleted only after the
  Parquet row count has been checked. Spools left by a crash are converted on the next start, and existing
  raw files are never overwritten.
- Recorder events (connect, disconnect, stale feed, sequence gap) go to `data/raw/_meta/gaps.csv`
  (append-only). The processed gap table is re-derived from raw sequence numbers by `02_build_books.py`.
- Every 15 minutes a separate short connection takes an independent level 2 snapshot (`conn_id` prefix
  `ckpt-`). Phase 2 checks the reconstructed book against these snapshots to the cent.

## Disk usage estimate

Smoke recording, 10 minutes, zero gaps: BTC-USD 10,759 messages, 2.6 MB of zstd Parquet; ETH-USD 9,150
messages, 1.8 MB. Extrapolated: **about 375 MB/day BTC-USD + 260 MB/day ETH-USD, so about 9 GB for 14 days**
(more on volatile days). The temporary JSON spool for the current hour adds a few hundred MB.
Re-measure after the first full day and update this section.

## Machine setup (required before the 14-day run)

A laptop that sleeps will create gaps. The recorder asks Windows not to sleep while it runs
(`SetThreadExecutionState`), but closing the lid or a forced update/restart will still stop it. Options:

1. A desktop or always-on machine: set power plan "sleep: never", plug in, and disable automatic restarts
   for the recording window.
2. A small cloud VM (any 1 vCPU / 1 GB Linux instance): `pip install -e .`, then run
   `nohup python scripts/01_record.py > logs/rec.out 2>&1 &` under `systemd` or `tmux` with auto-restart.

Command: `python scripts/01_record.py` (Ctrl+C to stop; restarting is safe).
