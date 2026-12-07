"""Fill models for the simulated bot's resting quotes (README 6.2).

Both models:
- only see orders that are already live (the simulator activates an order at
  decision time + latency, and only live orders are passed in);
- fill only against trades whose aggressor is on the opposite side;
- cap each fill at the order's remaining size and at the trade size.

Conservative (trade-through): a bid fills only on a sell print strictly below
its price; an ask only on a buy print strictly above.

Queue-based: on placement the order sits behind all displayed size at its
level. Trades at the level consume the queue ahead first. A displayed-size
decrease not explained by recent trades at that level is a cancellation and is
taken proportionally from ahead of and behind the order. A print strictly
through the level fills the order outright (it was better priced than what
traded).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import NS


@dataclass
class Order:
    """A resting quote. side +1 bid / -1 ask; price in ticks; size in base units."""

    side: int
    price_tick: int
    size: float
    live_ns: int
    queue_ahead: float = 0.0
    pending_traded: float = 0.0     # traded volume at our level not yet matched to a book decrease
    pending_ns: int = 0


class FillModel:
    """Interface."""

    name = "base"

    def on_place(self, order: Order, level_size: float) -> None:
        """Called when the order goes live. ``level_size`` = displayed size at its price (base units)."""

    def on_trade(self, order: Order, ts: int, price_tick: int, size: float, aggressor: int) -> float:
        """Return quantity filled (base units) by one public trade print."""
        raise NotImplementedError

    def on_level_change(self, order: Order, ts: int, prev: float, new: float) -> None:
        """Displayed size at the order's level changed from ``prev`` to ``new``."""


class ConservativeFill(FillModel):
    """Trade-through model: fills only when a print is strictly through the quote."""

    name = "conservative"

    def on_trade(self, order: Order, ts: int, price_tick: int, size: float, aggressor: int) -> float:
        if ts < order.live_ns or aggressor != -order.side or order.size <= 0:
            return 0.0
        through = price_tick < order.price_tick if order.side > 0 else price_tick > order.price_tick
        return min(order.size, size) if through else 0.0


class QueueFill(FillModel):
    """Queue-position model with proportional cancellations."""

    name = "queue"

    def __init__(self, pending_expiry_ms: float = 1000.0) -> None:
        self.expiry_ns = int(pending_expiry_ms * 1e6)

    def on_place(self, order: Order, level_size: float) -> None:
        order.queue_ahead = max(level_size, 0.0)
        order.pending_traded = 0.0

    def on_trade(self, order: Order, ts: int, price_tick: int, size: float, aggressor: int) -> float:
        if ts < order.live_ns or aggressor != -order.side or order.size <= 0:
            return 0.0
        if order.side > 0:
            through, at = price_tick < order.price_tick, price_tick == order.price_tick
        else:
            through, at = price_tick > order.price_tick, price_tick == order.price_tick
        if through:
            return min(order.size, size)
        if not at:
            return 0.0
        if ts - order.pending_ns > self.expiry_ns:
            order.pending_traded = 0.0
        order.pending_traded += size
        order.pending_ns = ts
        left = size - order.queue_ahead
        order.queue_ahead = max(order.queue_ahead - size, 0.0)
        return min(order.size, left) if left > 0 else 0.0

    def on_level_change(self, order: Order, ts: int, prev: float, new: float) -> None:
        dec = prev - new
        if dec <= 0 or prev <= 0:
            return
        if ts - order.pending_ns > self.expiry_ns:
            order.pending_traded = 0.0
        explained = min(dec, order.pending_traded)
        order.pending_traded -= explained
        cancel = dec - explained
        if cancel > 0:
            # cancellations split pro rata between size ahead of and behind the order
            order.queue_ahead -= cancel * min(order.queue_ahead / prev, 1.0)
            order.queue_ahead = max(order.queue_ahead, 0.0)
        order.queue_ahead = min(order.queue_ahead, max(new, 0.0))


def make_fill_model(name: str, cfg: dict) -> FillModel:
    if name == "conservative":
        return ConservativeFill()
    if name == "queue":
        return QueueFill(cfg["fills"]["pending_trade_expiry_ms"])
    raise ValueError(name)


__all__ = ["Order", "FillModel", "ConservativeFill", "QueueFill", "make_fill_model", "NS"]
