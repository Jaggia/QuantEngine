"""Fitness function for GA optimization (IS-only).

Fitness is based strictly on In-Sample (IS) performance during evolution:
  fitness = is_sharpe * trade_count_penalty

- is_sharpe: trade_sharpe on IS data (floored at 0.0)
- trade_count_penalty: min(1.0, n_is / MIN_IS_TRADES) to require statistical sample size
- IS_sharpe floored at 0 (losing strategies get no IS credit).
"""

from __future__ import annotations

import math

MIN_IS_TRADES = 50


def _safe_float(val, default=0.0) -> float:
    """Convert to float, treating None/NaN/inf as default."""
    if val is None:
        return default
    try:
        f = float(val)
    except (ValueError, TypeError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return f


def compute_fitness(is_metrics: dict, oos_metrics: dict | None = None) -> float:
    """Single-objective IS fitness. Higher = better.

    oos_metrics is ignored if provided (retained for backward compatibility).
    """

    if not is_metrics:
        return -1.0
    is_sharpe = max(0.0, _safe_float(is_metrics.get("trade_sharpe", 0.0)))
    n_is = is_metrics.get("total_trades", 0)

    trade_penalty = min(1.0, n_is / MIN_IS_TRADES) if n_is > 0 else 0.0

    return is_sharpe * trade_penalty


def fitness_breakdown(is_metrics: dict, oos_metrics: dict | None = None) -> dict:
    """Return components for logging/debugging."""
    if not is_metrics:
        res = {
            "is_sharpe": 0.0,
            "trade_penalty": 0.0,
            "fitness": compute_fitness({}),
            "n_is_trades": 0,
            "crashed": True,
        }
        if oos_metrics is not None:
            res["oos_sharpe"] = round(
                _safe_float(oos_metrics.get("trade_sharpe", 0.0)), 3
            )
            res["n_oos_trades"] = oos_metrics.get("total_trades", 0)
        return res

    is_sharpe = max(0.0, _safe_float(is_metrics.get("trade_sharpe", 0.0)))
    n_is = is_metrics.get("total_trades", 0)

    trade_penalty = min(1.0, n_is / MIN_IS_TRADES) if n_is > 0 else 0.0
    fitness = is_sharpe * trade_penalty

    res = {
        "is_sharpe": round(is_sharpe, 3),
        "trade_penalty": round(trade_penalty, 3),
        "fitness": round(fitness, 3),
        "n_is_trades": n_is,
    }
    if oos_metrics is not None:
        res["oos_sharpe"] = round(_safe_float(oos_metrics.get("trade_sharpe", 0.0)), 3)
        res["n_oos_trades"] = oos_metrics.get("total_trades", 0)
    return res
