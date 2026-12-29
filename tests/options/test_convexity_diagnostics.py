import logging
import math

import pytest

from src.options import convexity_diagnostics as diagnostic
from src.options.greeks import compute_greeks

logger = logging.getLogger(__name__)


def step(**changes):
    values = dict(
        delta=0.5,
        gamma=0.2,
        theta_per_day=-0.4,
        vega_per_pct=0.1,
        spot_change=2.0,
        iv_change=0.01,
        elapsed_days=0.25,
        mid_change=1.5,
        cost_per_share=0.05,
    )
    values.update(changes)
    return diagnostic.StepInput(**values)


def test_hurdle_includes_cost_and_calendar_theta():
    assert diagnostic.gamma_hurdle(0.2, -0.4, 0.25, 0.3) == pytest.approx(2.0)


def test_hurdle_zero_gamma_and_zero_horizon():
    assert diagnostic.gamma_hurdle(0, -0.4, 1, 0) is None
    assert diagnostic.gamma_hurdle(0.2, -0.4, 0, 0) == 0


@pytest.mark.parametrize(
    "args",
    [
        (-1, -1, 1, 0),
        (1, 1, 1, 0),
        (1, -1, -1, 0),
        (1, -1, 1, -1),
        (math.nan, -1, 1, 0),
        (1, -1, math.inf, 0),
    ],
)
def test_hurdle_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        diagnostic.gamma_hurdle(*args)


def test_path_attribution_units_residual_and_contract_cost():
    result = diagnostic.attribute_path([step()])
    assert result.delta == pytest.approx(100)
    assert result.gamma == pytest.approx(40)
    assert result.theta == pytest.approx(-10)
    assert result.vega == pytest.approx(10)
    assert result.residual == pytest.approx(10)
    assert result.gross == pytest.approx(150)
    assert result.cost == pytest.approx(5)
    assert result.net == pytest.approx(145)
    assert result.intervals == 1


def test_same_squared_moves_have_different_gamma_weighted_payoffs():

    a = diagnostic.attribute_path([step(gamma=0.4), step(spot_change=-1, gamma=0.1)])
    b = diagnostic.attribute_path([step(gamma=0.1), step(spot_change=-1, gamma=0.4)])
    assert a.gamma == pytest.approx(85)
    assert b.gamma == pytest.approx(40)


def test_negative_delta_and_price_jump_with_no_elapsed_time():
    result = diagnostic.attribute_path(
        [step(delta=-0.5, spot_change=-2, elapsed_days=0, iv_change=-0.01)]
    )
    assert result.delta == pytest.approx(100)
    assert result.vega == pytest.approx(-10)
    assert result.theta == 0


def test_empty_path_is_not_a_zero_pnl_observation():
    with pytest.raises(ValueError, match="empty"):
        diagnostic.attribute_path([])


@pytest.mark.parametrize(
    "change",
    [
        dict(gamma=-0.1),
        dict(elapsed_days=-1),
        dict(cost_per_share=-1),
        dict(mid_change=math.nan),
        dict(iv_change=math.inf),
        dict(vega_per_pct=-0.1),
    ],
)
def test_invalid_interval_is_rejected_instead_of_dropped(change):
    with pytest.raises(ValueError):
        diagnostic.attribute_path([step(), step(**change)])


@pytest.mark.parametrize("right", ["C", "P"])
def test_local_model_repricing_has_small_explicit_residual(right):
    g0 = compute_greeks(100, 100, 30 / 365, 0.2, r=0, option_type=right)
    g1 = compute_greeks(
        100.1, 100, (30 - 1 / 1440) / 365, 0.2001, r=0, option_type=right
    )
    result = diagnostic.attribute_path(
        [
            step(
                delta=g0["delta"],
                gamma=g0["gamma"],
                theta_per_day=g0["theta"],
                vega_per_pct=g0["vega"],
                spot_change=0.1,
                iv_change=0.0001,
                elapsed_days=1 / 1440,
                mid_change=g1["price"] - g0["price"],
                cost_per_share=0,
            )
        ]
    )
    assert abs(result.residual) < 0.02
    assert result.gross == pytest.approx(
        result.delta + result.gamma + result.theta + result.vega + result.residual
    )


def test_smile_response_uses_decimal_iv_and_percent_point_vega():
    assert diagnostic.smile_adjusted_delta(0.5, 0.2, -0.005) == pytest.approx(0.4)
    assert diagnostic.smile_adjusted_delta(-0.5, 0.2, 0) == -0.5


@pytest.mark.parametrize("args", [(0.5, -0.1, 0), (0.5, 0.1, math.nan)])
def test_smile_response_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        diagnostic.smile_adjusted_delta(*args)
