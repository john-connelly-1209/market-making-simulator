"""Strategy interface.

A strategy sees a ``MarketState`` as of the decision time and returns
``Quotes``. Prices are USD (floats); the simulator rounds bids down and asks up
to the tick and enforces post-only (no crossing). ``None`` on a side means no
quote. Sizes are base units.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MarketState:
    ts_ns: int
    best_bid: float          # USD
    best_ask: float          # USD
    bid_size: float          # base units at best bid
    ask_size: float          # base units at best ask
    mid: float               # USD
    microprice: float        # USD
    imbalance: dict          # {n_levels: I in [-1, 1]}
    sigma: float             # USD / sqrt(s), trailing, NaN if not yet available
    A: float                 # fill intensity at the mid, 1/s (NaN if not calibrated)
    k: float                 # intensity decay, 1/USD (NaN if not calibrated)
    inventory: float         # base units
    tick: float              # USD
    order_size: float        # base units
    q_max: float             # base units


@dataclass
class Quotes:
    bid: float | None
    bid_size: float
    ask: float | None
    ask_size: float


class Strategy:
    """Base class. Subclasses implement ``quote``."""

    name = "base"

    def params(self) -> dict:
        """Parameters for the trial ledger."""
        return {}

    def quote(self, s: MarketState) -> Quotes | None:
        raise NotImplementedError

    @staticmethod
    def capped(s: MarketState, bid: float | None, ask: float | None) -> Quotes:
        """Apply the inventory cap: stop quoting the side that would breach ``q_max``."""
        bsz = min(s.order_size, s.q_max - s.inventory)
        asz = min(s.order_size, s.q_max + s.inventory)
        if bsz <= 1e-12:
            bid = None
        if asz <= 1e-12:
            ask = None
        return Quotes(bid, max(bsz, 0.0), ask, max(asz, 0.0))
