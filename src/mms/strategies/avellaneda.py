"""S2: Avellaneda-Stoikov (2008).

    r     = s - q * gamma * sigma^2 * (T - t)
    delta = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    bid   = r - delta / 2,  ask = r + delta / 2

Units: s USD; q base units; sigma USD/sqrt(s); T - t seconds; gamma 1/(USD*base unit);
k 1/USD. Crypto has no close, so ``mode='rolling'`` uses fixed sessions of
``session_s`` with T - t resetting each session, and ``mode='stationary'`` uses
a constant horizon ``stationary_horizon_s``.
"""

from __future__ import annotations

import math

from ..config import NS
from .base import MarketState, Quotes, Strategy


class AvellanedaStoikov(Strategy):
    name = "S2_avellaneda"

    def __init__(self, gamma: float, session_s: float = 3600, mode: str = "rolling",
                 stationary_horizon_s: float = 300, use_microprice: bool = False) -> None:
        if mode not in ("rolling", "stationary"):
            raise ValueError(mode)
        self.gamma = gamma
        self.session_s = session_s
        self.mode = mode
        self.horizon = stationary_horizon_s
        self.use_microprice = use_microprice

    def params(self) -> dict:
        return {"gamma": self.gamma, "session_s": self.session_s, "mode": self.mode,
                "stationary_horizon_s": self.horizon, "use_microprice": self.use_microprice}

    def time_left(self, ts_ns: int) -> float:
        """T - t in seconds."""
        if self.mode == "stationary":
            return self.horizon
        sess_ns = int(self.session_s * NS)
        return (sess_ns - ts_ns % sess_ns) / NS

    def reference_price(self, s: MarketState) -> float:
        return s.microprice if self.use_microprice else s.mid

    def bid_ask(self, s: MarketState, ref: float) -> tuple[float, float] | None:
        """Raw A-S bid and ask (USD) around reference price ``ref``; None if not calibrated."""
        if not (math.isfinite(s.sigma) and math.isfinite(s.k) and s.k > 0):
            return None
        tl = self.time_left(s.ts_ns)
        g, var = self.gamma, s.sigma * s.sigma
        r = ref - s.inventory * g * var * tl
        delta = g * var * tl + (2.0 / g) * math.log1p(g / s.k)
        return r - delta / 2.0, r + delta / 2.0

    def quote(self, s: MarketState) -> Quotes | None:
        ba = self.bid_ask(s, self.reference_price(s))
        if ba is None:
            return None
        return self.capped(s, ba[0], ba[1])
