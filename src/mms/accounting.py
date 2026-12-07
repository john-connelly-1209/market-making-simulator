"""Cash, inventory, fees and P&L decomposition (README 6.5).

Starting flat (cash 0, inventory 0), with mid m_T at the end of the run and the
decomposition horizon h, every fill i (side +1 buy / -1 sell, size v, price p,
mid at fill m_i, mid h later m_i^h clipped to the end) contributes:

    spread capture      side * v * (m_i - p)
    adverse selection   side * v * (m_i^h - m_i)        (the h-second markout)
    inventory P&L       side * v * (m_T - m_i^h)
    fees                fee_i

and total P&L = cash_T + q_T * m_T = spread + adverse + inventory - fees exactly.
All amounts USD; sizes base units.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Account:
    maker_bp: float
    taker_bp: float
    cash: float = 0.0            # USD
    inventory: float = 0.0       # base units
    fees: float = 0.0            # USD paid (negative = rebate received)
    fills: list = field(default_factory=list)

    def fill(self, ts: int, side: int, price: float, size: float, mid: float, taker: bool = False) -> None:
        """Record a fill. side +1 = bot buys, -1 = bot sells. price/mid USD, size base units."""
        notional = price * size
        fee = notional * (self.taker_bp if taker else self.maker_bp) * 1e-4
        self.cash -= side * notional + fee
        self.inventory += side * size
        self.fees += fee
        self.fills.append((ts, side, price, size, mid, fee, taker, self.inventory))

    def equity(self, mid: float) -> float:
        """Mark-to-mid value, USD."""
        return self.cash + self.inventory * mid

    def fills_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.fills, columns=["ts_ns", "side", "price", "size", "mid", "fee", "taker", "inventory_after"])


def decompose(fills: pd.DataFrame, mid_ts: np.ndarray, mids: np.ndarray, end_ns: int,
              horizon_ns: int) -> tuple[pd.DataFrame, dict]:
    """Attach per-fill decomposition columns and return (fills, totals).

    ``mid_ts``/``mids`` is the mid step series (USD); the end mark is the last mid at or before ``end_ns``.
    """
    f = fills.copy()
    j_end = np.searchsorted(mid_ts, end_ns, side="right") - 1
    m_end = float(mids[j_end])
    if len(f) == 0:
        tot = {"spread": 0.0, "adverse": 0.0, "inventory": 0.0, "fees": 0.0, "total": 0.0, "mid_end": m_end}
        return f, tot
    th = np.minimum(f.ts_ns.to_numpy() + horizon_ns, end_ns)
    mh = mids[np.searchsorted(mid_ts, th, side="right") - 1]
    sv = f.side.to_numpy() * f["size"].to_numpy()
    f["spread_pnl"] = sv * (f.mid.to_numpy() - f.price.to_numpy())
    f["adverse_pnl"] = sv * (mh - f.mid.to_numpy())
    f["inventory_pnl"] = sv * (m_end - mh)
    tot = {
        "spread": float(f.spread_pnl.sum()),
        "adverse": float(f.adverse_pnl.sum()),
        "inventory": float(f.inventory_pnl.sum()),
        "fees": float(f.fee.sum()),
        "mid_end": m_end,
    }
    tot["total"] = tot["spread"] + tot["adverse"] + tot["inventory"] - tot["fees"]
    return f, tot
