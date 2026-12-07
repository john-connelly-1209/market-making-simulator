"""S1: linear inventory skew around the mid."""

from __future__ import annotations

from .base import MarketState, Quotes, Strategy


class SkewStrategy(Strategy):
    """bid = mid - half_spread - skew*q ; ask = mid + half_spread - skew*q.

    half_spread_usd: USD. skew_usd_per_unit: USD per base unit of inventory.
    """

    name = "S1_skew"

    def __init__(self, half_spread_usd: float, skew_usd_per_unit: float) -> None:
        self.half_spread = half_spread_usd
        self.skew = skew_usd_per_unit

    def params(self) -> dict:
        return {"half_spread_usd": self.half_spread, "skew_usd_per_unit": self.skew}

    def quote(self, s: MarketState) -> Quotes:
        shift = self.skew * s.inventory
        return self.capped(s, s.mid - self.half_spread - shift, s.mid + self.half_spread - shift)
