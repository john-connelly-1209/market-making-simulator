# Phase 2: Book reconstruction

Status: **code complete and tested; waiting on the full recording.**

- `book.py` rebuilds the book from the snapshot plus updates, using integer ticks (exact to the cent). It
  writes per-hour `book_updates`, `bbo` (top 5 levels), `trades` and `book_start` (the full book at each
  hour, so any single day can be loaded on its own). It also writes per-product `segments`, `gaps` and
  `checkpoints`.
- Segments end at a sequence gap, a new connection or a re-snapshot. The gap table is derived from raw
  sequence numbers only. The simulator cancels quotes and stops deciding for the whole gap.
- Tests: the reconstruction matches the generator's final book exactly; independent mid-stream snapshots
  match to the cent; a dropped message is detected (`seq_gap 199->201`); a reconnect starts a new segment
  and a gap; trades are deduplicated across reconnects; a rebuild is byte-identical.

## Live smoke check (10 min, 2026-10-04)

- Independent checkpoint snapshots matched the reconstructed book on all top-10 levels in 4/4 (BTC-USD)
  and 4/5 (ETH-USD) cases, at offsets up to ±470 ms.
- The unmatched ETH checkpoint differed by a single best-bid level (2690.71, size 1.12909). That level is
  present in the stream with the identical size from 215 ms before the snapshot until 11 ms after. The
  snapshot caught an intermediate state inside one batched stream message that no message boundary ever
  exposes. This is not a reconstruction error. Expect a small rate of these on the full sample. Report the
  match rate.
- **Microstructure note for Phase 3:** BTC-USD is one tick wide 97% of the time, but sweeps briefly empty
  several levels. There were 49 episodes in 10 minutes, each 55–263 ms long, with spreads up to 550 ticks,
  covering 2.7% of the time. Fills in those moments make the mid-based split between spread capture and
  adverse selection noisy (the total is unaffected). Consider reporting the decomposition against the
  microprice too, or flagging fills that occur during wide-spread states.
