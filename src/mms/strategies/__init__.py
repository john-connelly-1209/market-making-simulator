"""Quoting strategies."""

from __future__ import annotations

from .avellaneda import AvellanedaStoikov
from .base import MarketState, Quotes, Strategy
from .imbalance import ImbalanceAS
from .naive import NaiveStrategy
from .sanity import OracleStrategy, RandomStrategy
from .skew import SkewStrategy

NAMES = ["naive", "skew", "avellaneda", "imbalance", "random", "oracle"]


def make_strategy(name: str, cfg: dict, overrides: dict | None = None, md=None) -> Strategy:
    """Build a strategy from ``cfg['strategies'][name]`` with optional parameter overrides."""
    p = {**cfg["strategies"].get(name, {}), **(overrides or {})}
    if name == "naive":
        return NaiveStrategy(p["inside_ticks"])
    if name == "skew":
        return SkewStrategy(p["half_spread_usd"], p["skew_usd_per_unit"])
    if name in ("avellaneda", "imbalance"):
        a = {**cfg["strategies"]["avellaneda"], **(overrides or {})} if name == "imbalance" else p
        common = dict(session_s=a["session_s"], mode=a["mode"], stationary_horizon_s=a["stationary_horizon_s"])
        if name == "avellaneda":
            return AvellanedaStoikov(a["gamma"], use_microprice=a["use_microprice"], **common)
        return ImbalanceAS(a["gamma"], imbalance_levels=p["imbalance_levels"], use_microprice=p["use_microprice"],
                           imbalance_skew_usd=p["imbalance_skew_usd"], **common)
    if name == "random":
        return RandomStrategy(p["max_distance_usd"], p["seed"])
    if name == "oracle":
        if md is None:
            raise ValueError("oracle needs market data")
        return OracleStrategy(md.bbo.ts_ns.to_numpy(), md.mid(), p["horizon_s"])
    raise ValueError(f"unknown strategy {name!r}")


__all__ = ["Strategy", "MarketState", "Quotes", "NaiveStrategy", "SkewStrategy", "AvellanedaStoikov",
           "ImbalanceAS", "OracleStrategy", "RandomStrategy", "make_strategy", "NAMES"]
