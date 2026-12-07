"""S3: Avellaneda-Stoikov with an order book imbalance signal.

The reference price is the microprice (optional), and both quotes are shifted
by ``imbalance_skew_usd * I`` in the direction imbalance predicts (I > 0, more
bid depth, predicts an up-move, so quotes move up and the bot is less likely
to sell just before a rise).
"""

from __future__ import annotations

from .avellaneda import AvellanedaStoikov
from .base import MarketState, Quotes


class ImbalanceAS(AvellanedaStoikov):
    name = "S3_imbalance"

    def __init__(self, gamma: float, imbalance_levels: int = 1, use_microprice: bool = True,
                 imbalance_skew_usd: float = 0.0, **kw) -> None:
        super().__init__(gamma, use_microprice=use_microprice, **kw)
        self.levels = imbalance_levels
        self.imb_skew = imbalance_skew_usd

    def params(self) -> dict:
        return {**super().params(), "imbalance_levels": self.levels, "imbalance_skew_usd": self.imb_skew}

    def quote(self, s: MarketState) -> Quotes | None:
        ref = self.reference_price(s) + self.imb_skew * s.imbalance.get(self.levels, 0.0)
        ba = self.bid_ask(s, ref)
        if ba is None:
            return None
        return self.capped(s, ba[0], ba[1])
