# Deviations log

Every change to the plan in README.md is recorded here with the date and the reason. Original
text in README Section 2 is never edited after Phase 4 begins.

| Date (UTC) | Area | Deviation | Reason |
|------------|------|-----------|--------|
| 2026-10-03 | Validation (7.3) | The unit test for "profit falls as latency rises" uses a deterministic stale-quote scenario instead of a statistical comparison on synthetic data. The statistical latency sweep runs on recorded data in `scripts/06_validate.py` and is reported there. | On the synthetic market, high latency also causes post-only rejections that keep the bot out of fast markets. That makes the statistical latency ordering a property of the toy market, not a check of the simulator. The deterministic test checks the mechanism directly: a stale quote is live until its replacement arrives. |
| 2026-10-03 | Validation (7.3) | The random-strategy unit test checks that random quotes are adversely selected in every run (negative 10 s markout and negative adverse component across 10 seeds) and never beat the oracle. It does not check "no systematic profit". That check runs on recorded data in `06_validate.py` (sanity section). | Whether random quoting loses depends on the market's spread vs information mix. On the synthetic market, spread capture (about +1.5) exceeds adverse selection (about −1.1) even with only informed flow, and total P&L is dominated by inventory noise (sd about 0.3). So a "total < 0" assertion passed or failed by luck. An earlier version of the test did exactly that. |
| 2026-10-03 | Simulator | Each day is simulated independently, starting flat; open inventory at day end is marked to mid. | Keeps one day of order book data in memory at a time. |
| 2026-10-03 | Fees (6.3) | Fee scenarios other than the simulated one are produced by re-pricing the same fills (`runner.reprice_fees`). | Fills do not depend on fees while the hard stop is off (the default), so this is exact. A unit test checks it against direct simulation. The function refuses to run if the hard stop is enabled. |
