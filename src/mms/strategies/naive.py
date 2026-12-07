"""S0: naive symmetric quoting at (or a tick inside) the touch."""

from __future__ import annotations

from .base import MarketState, Quotes, Strategy


class NaiveStrategy(Strategy):
    """Quote at the best bid/ask, or ``inside_ticks`` inside when the spread allows. No inventory adjustment."""

    name = "S0_naive"

    def __init__(self, inside_ticks: int = 0) -> None:
        self.inside_ticks = inside_ticks

    def params(self) -> dict:
        return {"inside_ticks": self.inside_ticks}

    def quote(self, s: MarketState) -> Quotes:
        n = self.inside_ticks
        spread_ticks = round((s.best_ask - s.best_bid) / s.tick)
        if n > 0 and spread_ticks > 2 * n:
            bid, ask = s.best_bid + n * s.tick, s.best_ask - n * s.tick
        else:
            bid, ask = s.best_bid, s.best_ask
        return self.capped(s, bid, ask)
