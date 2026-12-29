"""Local purchased-option diagnostics, with no data loading or trading hooks.

Inputs are per underlying share. Path output is dollars for one 100-share
contract. Greeks must precede each interval and refer to the held contract.
These helpers cannot establish quote synchronization or causal provenance.
"""

from dataclasses import dataclass, fields
import logging
import math
from typing import Iterable

from src.constants import OPTIONS_MULTIPLIER

logger = logging.getLogger(__name__)


def _finite(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")


def gamma_hurdle(
    gamma: float,
    theta_per_day: float,
    elapsed_days: float,
    cost_per_share: float = 0.0,
) -> float | None:
    """Absolute local spot move offsetting theta/cost, ignoring delta and IV.

    Theta is per calendar day, matching compute_greeks. This is a frozen-Greeks
    approximation, not the total breakeven of an unhedged option. Zero gamma
    returns None because the gamma-only move cannot be identified.
    """
    _finite(
        gamma=gamma,
        theta_per_day=theta_per_day,
        elapsed_days=elapsed_days,
        cost_per_share=cost_per_share,
    )
    if gamma < 0 or theta_per_day > 0 or elapsed_days < 0 or cost_per_share < 0:
        raise ValueError("Require gamma/time/cost >= 0 and theta <= 0")
    if gamma == 0:
        return None
    return math.sqrt(2 * (-theta_per_day * elapsed_days + cost_per_share) / gamma)


@dataclass(frozen=True)
class StepInput:
    """Beginning-of-interval Greeks and subsequent changes for one contract.

    vega_per_pct is per one IV percentage point; iv_change is decimal IV.
    mid_change is an observed valuation change, not an executable fill.
    cost_per_share includes separately measured spread and commissions; do not
    supply bid/ask-based price changes and then charge that spread again.
    """

    delta: float
    gamma: float
    theta_per_day: float
    vega_per_pct: float
    spot_change: float
    iv_change: float
    elapsed_days: float
    mid_change: float
    cost_per_share: float = 0.0


@dataclass(frozen=True)
class PathAttribution:
    """Dollar contributions for one standard contract, including approximation error."""

    intervals: int
    delta: float
    gamma: float
    theta: float
    vega: float
    residual: float
    gross: float
    cost: float
    net: float


def attribute_path(steps: Iterable[StepInput]) -> PathAttribution:
    """Sum local Taylor contributions; preserve residuals and reject invalid rows.

    Identity reconciliation is guaranteed by the residual definition. A small
    residual, valid timestamps and executable prices need separate verification.
    This is option attribution, not the P&L of a hypothetical stock hedge.
    """
    contributions = []
    for index, step in enumerate(steps):
        _finite(**{field.name: getattr(step, field.name) for field in fields(step)})
        if (
            min(step.gamma, step.vega_per_pct, step.elapsed_days, step.cost_per_share)
            < 0
        ):
            raise ValueError(f"Interval {index}: gamma/vega/time/cost must be >= 0")
        delta = step.delta * step.spot_change
        gamma = 0.5 * step.gamma * step.spot_change**2
        theta = step.theta_per_day * step.elapsed_days
        vega = step.vega_per_pct * 100 * step.iv_change
        residual = step.mid_change - math.fsum((delta, gamma, theta, vega))
        contributions.append(
            (delta, gamma, theta, vega, residual, step.mid_change, step.cost_per_share)
        )
    if not contributions:
        raise ValueError("Cannot attribute an empty path")
    totals = [OPTIONS_MULTIPLIER * math.fsum(column) for column in zip(*contributions)]
    return PathAttribution(len(contributions), *totals, net=totals[5] - totals[6])


def smile_adjusted_delta(
    delta_bs: float,
    vega_per_pct: float,
    iv_response_per_spot: float,
) -> float:
    """Chain-rule exposure with decimal dIV/dS, not the strike-smile slope.

    A supplied dynamic response is not inferred or validated here. This does not
    certify a minimum-variance hedge and need not stay inside BS delta bounds.
    """
    _finite(
        delta_bs=delta_bs,
        vega_per_pct=vega_per_pct,
        iv_response_per_spot=iv_response_per_spot,
    )
    if vega_per_pct < 0:
        raise ValueError("vega_per_pct must be >= 0 for a purchased vanilla option")
    return delta_bs + 100 * vega_per_pct * iv_response_per_spot
