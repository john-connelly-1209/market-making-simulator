"""Sanity-check strategies (README 7.3). Not research strategies.

- ``OracleStrategy`` deliberately cheats: it reads the mid ``horizon_s`` in the
  future and only quotes the side that profits from the coming move. If it is
  not strongly profitable, the simulator or accounting is broken.
- ``RandomStrategy`` quotes at random distances from the mid and should show no
  systematic profit beyond what spread capture minus adverse selection gives.
"""

from __future__ import annotations

import numpy as np

from ..config import NS
from .base import MarketState, Quotes, Strategy


class OracleStrategy(Strategy):
    name = "SANITY_oracle"

    def __init__(self, bbo_ts: np.ndarray, mids: np.ndarray, horizon_s: float = 10.0) -> None:
        self.ts = bbo_ts
        self.mids = mids
        self.h = int(horizon_s * NS)

    def params(self) -> dict:
        return {"horizon_s": self.h / NS}

    def quote(self, s: MarketState) -> Quotes:
        i = np.searchsorted(self.ts, s.ts_ns + self.h, side="right") - 1
        fut = self.mids[i]
        bid = ask = None
        if fut > s.best_ask:          # price will rise past the ask: buy passively at the bid
            bid = s.best_bid
        elif fut < s.best_bid:        # price will fall: sell passively at the ask
            ask = s.best_ask
        # unwind inventory toward zero when no signal, still passively
        if bid is None and ask is None:
            if s.inventory > 0:
                ask = s.best_ask
            elif s.inventory < 0:
                bid = s.best_bid
        return self.capped(s, bid, ask)


class RandomStrategy(Strategy):
    name = "SANITY_random"

    def __init__(self, max_distance_usd: float, seed: int = 0) -> None:
        self.max_d = max_distance_usd
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def params(self) -> dict:
        return {"max_distance_usd": self.max_d, "seed": self.seed}

    def quote(self, s: MarketState) -> Quotes:
        db, da = self.rng.uniform(0, self.max_d, 2)
        return self.capped(s, s.mid - db, s.mid + da)
