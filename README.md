# Market-Making Simulator: Spread Capture vs Adverse Selection

A research project that builds a market-making bot, runs it against real order book data, and measures where its profit and loss actually come from. The bot posts buy and sell quotes around the market price. It earns the spread when both sides fill, loses money when it trades with better-informed traders (adverse selection), and carries risk while it holds inventory.

The core strategy is the Avellaneda-Stoikov model, compared against simpler baselines and an extension that uses order book signals to avoid being picked off.

This README is both the project overview and the working spec for building it. Read the whole file before writing code, and follow the **Working Rules** section at all times.

---

## 1. Research Question

A market maker's profit can be split into three parts:

1. **Spread capture:** buying slightly below the mid price and selling slightly above it
2. **Adverse selection:** the price tends to move against you right after you trade, because the people trading with you sometimes know something
3. **Inventory risk:** while you hold a position, the price can move against you

> Can a simple market maker on a liquid crypto pair earn more from the spread than it loses to adverse selection and inventory risk, and how much do inventory-aware quoting (Avellaneda-Stoikov) and order book signals improve the result?

The goal is not to build a profitable bot. It is to measure each of these three pieces honestly and understand how quoting decisions change them.

---

## 2. Pre-Registered Hypotheses

These are written **before any results are seen**. They must not be edited after Phase 4 begins. If a hypothesis turns out to be badly specified, record that in `reports/deviations.md` with the date and reason, and keep the original.

| ID | Hypothesis | Pass criterion | Fail criterion |
|----|-----------|----------------|----------------|
| H1 | Naive symmetric quoting at the touch loses money to adverse selection | Average 10-second markout per fill is more negative than the average half-spread captured | Spread capture exceeds the 10-second markout loss |
| H2 | Inventory skew reduces inventory risk | Inventory standard deviation falls at least 50% vs naive quoting, with spread capture per fill falling less than 25% | Inventory std falls less than 50%, or spread capture falls more than 25% |
| H3 | Avellaneda-Stoikov beats the naive baseline out of sample | Higher mean hourly P&L divided by std of hourly P&L, before fees, on test days | Equal or lower |
| H4 | Order book imbalance predicts short-term price moves, and using it reduces adverse selection | Imbalance-aware quoting has a less negative 10-second markout per fill than plain Avellaneda-Stoikov on test days | No improvement |
| H5 | Results are robust to the fill model | The H3 and H4 rankings hold under the conservative fill model (Section 6.2) | Rankings flip or profits vanish under the conservative model |
| H6 | No strategy is profitable at retail exchange fees | Net P&L is negative for all strategies at the retail fee tier | Any strategy is net profitable at retail fees |

H6 is expected to pass. Retail maker fees on most exchanges are far larger than the spread on BTC-USD, so the interesting comparisons are before fees and at institutional fee levels. Explaining *why* is part of the result.

A failed hypothesis is a result, not a bug. Report it plainly.

---

## 3. Data

### 3.1 Primary: Coinbase Advanced Trade WebSocket (recorded live)

- **Endpoint:** `wss://advanced-trade-ws.coinbase.com`
- **Docs:** https://docs.cdp.coinbase.com/coinbase-app/advanced-trade-apis/websocket/websocket-channels
- **Channels:**
  - `level2`: order book snapshot followed by incremental updates
  - `market_trades`: public trades, batched over 250 ms
  - `heartbeats`: keeps the connection alive and helps detect gaps
- **Authentication:** not required for these public market data channels (confirm against the docs before building)
- **Products:** `BTC-USD` (primary, very liquid) and `ETH-USD` (secondary). Optionally one less liquid pair to see how results change with wider spreads.
- **Target sample:** at least **14 full days** of continuous recording. More is better.

**Things to verify in Phase 1, not assume:**
- The exact subscribe message format and message schemas, from the API reference
- How sequence numbers work and how to detect a missed message
- What the `side` field in `market_trades` means: the taker side or the maker side. Exchanges differ on this and getting it backwards silently flips every adverse selection result. Verify empirically by comparing trade prices to the best bid and ask just before each trade.

### 3.2 Recorder requirements

- Runs continuously and writes raw messages to disk before any processing (store raw first, parse later)
- On disconnect: log the gap, reconnect, resubscribe, take a fresh snapshot, and mark the gap in a `gaps` table. Never stitch across a gap as if nothing happened.
- Writes hourly Parquet files (zstd compression), partitioned by product and date
- Logs local receive timestamps alongside exchange timestamps
- **Machine note:** a laptop that sleeps will create gaps. Use a machine that stays on, or a small cloud server, and document the setup.
- Estimate disk usage after the first day and record it in `reports/phase1.md`

### 3.3 Optional data for later robustness checks

- **Tardis.dev** offers free historical crypto order book samples (verify current terms). Useful for testing on another exchange.
- **LOBSTER** offers free sample order book files for a few Nasdaq stocks. Useful for checking whether conclusions carry over to equities.

Do not add either without asking first (Section 8.5).

### 3.4 Known limitations (state these in the final report)

- **The bot is invisible.** In simulation, the bot's quotes do not change what other traders do. In reality, posting quotes changes the book and other participants react.
- **Queue position is estimated, not observed.** Public data does not show where an order would sit in the queue. Section 6.2 handles this with explicit assumptions.
- **Crypto is not rates or equities.** It trades 24/7, liquidity is split across many exchanges, and price discovery often happens on other venues first. That makes adverse selection from cross-exchange moves a real and possibly dominant effect.

---

## 4. Repository Layout

```
market-making-sim/
├── README.md
├── config.yaml                 # all parameters: products, windows, fees, latency, risk limits
├── pyproject.toml
├── data/
│   ├── raw/                    # raw websocket messages, never edited
│   └── processed/              # reconstructed books, trades, gaps
├── src/mms/
│   ├── __init__.py
│   ├── recorder.py             # websocket client, reconnects, raw storage
│   ├── book.py                 # order book reconstruction from snapshot + updates
│   ├── events.py               # merged, time-ordered event stream (book updates + trades)
│   ├── features.py             # mid, microprice, spread, depth, imbalance, volatility
│   ├── fills.py                # fill models (conservative, queue-based)
│   ├── strategies/
│   │   ├── base.py             # strategy interface
│   │   ├── naive.py            # S0: symmetric quotes
│   │   ├── skew.py             # S1: linear inventory skew
│   │   ├── avellaneda.py       # S2: Avellaneda-Stoikov
│   │   └── imbalance.py        # S3: Avellaneda-Stoikov + imbalance signal
│   ├── calibrate.py            # estimate sigma, A, k from past data
│   ├── simulator.py            # event-driven engine with latency
│   ├── accounting.py           # cash, inventory, fees, P&L decomposition
│   ├── metrics.py              # markouts, Sharpe-style ratios, inventory stats
│   └── ledger.py               # trial ledger read/write
├── tests/
├── reports/
│   ├── trials.csv
│   ├── deviations.md
│   └── figures/
└── scripts/
    ├── 01_record.py
    ├── 02_build_books.py
    ├── 03_explore_microstructure.py
    ├── 04_calibrate.py
    ├── 05_simulate.py
    └── 06_validate.py
```

**Stack:** Python 3.11+, `websockets`, pandas, numpy, scipy, statsmodels, pyarrow, matplotlib, pyyaml, pytest. Use `sortedcontainers` or numpy arrays for the book. Profile before optimizing. If the simulator is too slow, use numba on the inner loop before rewriting anything.

---

## 5. Strategies

All prices in the simulation are in the quote currency (USD). Inventory `q` is in units of the base asset (BTC or ETH), capped at `±q_max`.

### 5.1 S0: Naive symmetric

Quote one tick inside or at the best bid and ask (configurable), fixed size, no inventory adjustment. Stop quoting a side when `|q| = q_max`. This is the baseline everything else is compared against.

### 5.2 S1: Linear inventory skew

Shift both quotes against current inventory:

```
bid = mid - half_spread - skew * q
ask = mid + half_spread - skew * q
```

When long, both quotes move down, so buying is less likely and selling is more likely.

### 5.3 S2: Avellaneda-Stoikov

From Avellaneda and Stoikov (2008). The market maker quotes around a **reservation price** that is shifted away from the mid by inventory:

```
reservation price:  r = s - q * gamma * sigma^2 * (T - t)
total spread:       delta = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
bid = r - delta / 2
ask = r + delta / 2
```

- `s`: mid price (also test microprice, Section 5.5)
- `sigma`: volatility of the mid price, estimated from past data only
- `gamma`: risk aversion (a choice, tested over a small grid)
- `k`: how fast fill probability decays with distance from the mid
- `T - t`: time left in the trading session

**Session handling:** crypto has no market close. Use rolling sessions of fixed length (base 1 hour) with `T - t` resetting each session, **and** test the stationary approximation where `T - t` is replaced by a constant horizon. Document which is used for each result.

### 5.4 Calibrating `sigma`, `A` and `k`

- `sigma`: realized volatility of mid-price changes over a trailing window (base 30 minutes), in price units per second
- Fill intensity model: `lambda(delta) = A * exp(-k * delta)`, the rate at which a quote `delta` away from the mid would be hit
- Estimate `A` and `k` from trade data: for a grid of distances `delta`, count how often trades print at least `delta` away from the prevailing mid, then fit the exponential
- Re-estimate on a rolling basis using **past data only**. Record every estimate so it can be plotted over time.

### 5.5 S3: Avellaneda-Stoikov with order book imbalance

- **Imbalance:** `I = (bid_size - ask_size) / (bid_size + ask_size)` at the top `n` levels (base n = 1, also test 5)
- **Microprice:** a size-weighted mid that leans toward the side with less depth
- Phase 3 tests whether imbalance predicts the next mid move over 1, 5 and 10 seconds
- If it does, S3 replaces `s` with the microprice and/or skews quotes in the predicted direction, so the bot is less likely to be on the wrong side of a move

---

## 6. Simulator

### 6.1 Event loop

- One time-ordered stream of book updates and trades
- The strategy sees the market state as of a decision time, then submits quotes
- Quotes become live only after **latency** `L` (base 100 ms; also test 25 ms and 500 ms)
- Quotes are refreshed on a fixed schedule (base every 250 ms) or when the mid moves, whichever comes first

### 6.2 Fill models

Fills are the most important and least certain part of any market-making backtest. Implement two models and report results under both.

**Conservative (trade-through):** a resting bid fills only if a trade prints **strictly below** its price, and an ask only if a trade prints strictly above. This undercounts fills but rarely gives credit for fills that would not have happened.

**Queue-based:** when a quote joins a price level, it sits behind all displayed size at that level. The queue ahead shrinks as trades occur at that price. When displayed size at that level falls without a trade, assume cancellations come proportionally from ahead of and behind the bot. A fill occurs when the queue ahead reaches zero and a trade hits that level.

Both models cap fill size at the bot's quote size and at the trade size.

### 6.3 Fees

Fees are configurable per scenario:

| Scenario | Maker fee | Purpose |
|----------|-----------|---------|
| Zero | 0 | Isolates spread, adverse selection and inventory |
| Institutional | low or rebate (set in config) | Shows what scale buys you |
| Retail | Coinbase's current lowest-volume tier (look up and record the date) | Tests H6 |

### 6.4 Risk limits

- Inventory cap `q_max`
- Optional hard stop: flatten with a taker order if inventory loss exceeds a threshold (charged at taker fee and crossing the spread)
- Stop quoting during recorded data gaps

### 6.5 Accounting and P&L decomposition

Track cash and inventory exactly. Mark to mid at every evaluation point. For every fill, record:

- **Spread capture:** `side * (mid_at_fill - fill_price)`, positive when buying below mid or selling above it
- **Markouts:** `side * (mid_{t+h} - mid_at_fill)` for `h` = 1 s, 5 s, 10 s, 30 s, 60 s. A negative markout means adverse selection.
- **Inventory P&L:** the remaining mark-to-market change on held inventory
- **Fees**

These must add up to total P&L. A test enforces this (Section 8.2).

---

## 7. Validation

### 7.1 Train and test split by day

- Calibrate parameters and choose `gamma`, skew and thresholds on the first set of days, then test on later days the strategy has never seen
- Base split: first 60% of days for training, last 40% for testing. Also run a rolling version (train on days 1 to k, test on day k+1).

### 7.2 No lookahead

- `sigma`, `A`, `k`, imbalance thresholds and any normalization use only data before the decision time
- The strategy can only see the book state as of the decision time, not the post-latency state

### 7.3 Sanity tests

- **Oracle test:** give a strategy the future mid price (for example 10 seconds ahead). It should be wildly profitable. If it is not, the simulator or accounting is broken.
- **Random strategy:** quotes placed at random distances should lose roughly fees plus adverse selection, with no systematic profit.
- **Zero-latency vs high-latency:** profit should fall as latency rises. If it does not, latency is not implemented correctly.

### 7.4 Multiple testing

Every configuration run is logged in `reports/trials.csv`. When reporting the best configuration, state how many were tried. Apply the deflated Sharpe ratio to hourly P&L using the total trial count.

### 7.5 Reporting by condition

Report results separately for high and low volatility hours and for weekdays and weekends. Crypto liquidity changes a lot by time of day and day of week.

---

## 8. Working Rules (for Claude Code)

### 8.1 Raw data is sacred

Never modify files in `data/raw/`. All processing reads raw data and writes to `data/processed/`. Book reconstruction must be reproducible from raw files alone.

### 8.2 Tests come with the code

Every module gets a test file. Required tests include:

- Book reconstruction matches a fresh snapshot to the cent at sampled checkpoints
- Sequence-gap detection triggers on a synthetic dropped message
- Accounting identity: spread capture + markout-based terms + inventory P&L - fees equals total P&L, to within floating-point tolerance
- Cash and inventory are conserved through a hand-built sequence of fills
- Fill models never fill a quote that was not yet live after latency
- Oracle, random and latency tests from Section 7.3
- `market_trades` side convention verified against book state (Section 3.1)

Run `pytest` before reporting any phase as done.

### 8.3 Trial ledger

Every simulation run, including failed and exploratory ones, is appended to `reports/trials.csv` with: timestamp, git commit, config hash, strategy, full parameters, fill model, fee scenario, latency, train or test, total P&L, P&L per fill, hourly ratio, number of fills, and average markouts. Never delete rows.

### 8.4 Do not move the goalposts

- Do not edit Section 2 after Phase 4 starts
- Do not add a new feature, filter or parameter to rescue a failing result without logging it in `reports/deviations.md` and in the trial ledger
- Negative results get reported as negative

### 8.5 Ask before

- Adding a new data source
- Changing the products or sample period
- Changing fill model logic or fee assumptions
- Any change that touches Section 2

### 8.6 Style

- All parameters live in `config.yaml`
- Type hints on public functions. Docstrings state units (USD, base units, seconds, bp)
- Timestamps in UTC nanoseconds internally
- Figures saved to `reports/figures/` with labeled axes and units

---

## 9. Build Phases

Each phase ends with passing tests and a short note in `reports/phaseN.md`.

| Phase | Goal | Deliverables |
|-------|------|-------------|
| **1. Recorder** | Record clean, gap-aware data | `recorder.py`, schema notes, side-convention check, disk usage estimate, 14+ days of data |
| **2. Book reconstruction** | Rebuild the order book exactly | `book.py`, `events.py`, snapshot-match tests, gap table |
| **3. Microstructure exploration** | Understand the market before trading it | Spread and depth distributions, trade size distribution, markout curves for public trades, imbalance predictive power (needed for H4), volatility by hour |
| **4. Simulator and baselines** | Test H1 and H2 | Simulator, both fill models, accounting, S0 and S1 results with full P&L decomposition |
| **5. Avellaneda-Stoikov and imbalance** | Test H3 and H4 | Calibration, S2 and S3, train/test results |
| **6. Validation** | Test H5 and H6, robustness | Fill-model comparison, fee scenarios, latency sensitivity, sanity tests, deflated Sharpe |
| **7. Write-up** | A clear, honest summary | `reports/summary.md` (Section 10) |

Phase 3 matters. If imbalance has no predictive power for the next price move, record that and either drop S3 or redesign it. Log the decision in `reports/deviations.md`.

---

## 10. Final Report Requirements

`reports/summary.md` must include:

1. The research question in one paragraph
2. Each hypothesis from Section 2 with its pass or fail outcome and the number behind it
3. For each strategy: total P&L, P&L per fill, hourly P&L ratio, fill count, inventory std, max inventory
4. The P&L decomposition chart: spread capture vs adverse selection vs inventory vs fees, per strategy
5. Markout curves (1 s to 60 s) per strategy
6. Results under both fill models, all three fee scenarios and all latency settings
7. Number of configurations tested and the deflated Sharpe
8. The limitations from Section 3.4
9. What it would take to run this for real: co-location, cross-exchange data, exchange fee tiers, and risk controls

---

## 11. References

- Avellaneda, M. and Stoikov, S. (2008). *High-Frequency Trading in a Limit Order Book.* Quantitative Finance.
- Guéant, O., Lehalle, C.-A. and Fernandez-Tapia, J. (2013). *Dealing with the Inventory Risk: A Solution to the Market Making Problem.* Mathematics and Financial Economics.
- Glosten, L. and Milgrom, P. (1985). *Bid, Ask and Transaction Prices in a Specialist Market with Heterogeneously Informed Traders.* Journal of Financial Economics.
- Stoikov, S. (2018). *The Micro-Price: A High-Frequency Estimator of Future Prices.* Quantitative Finance.
- Cartea, Á., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading.* Cambridge University Press.
