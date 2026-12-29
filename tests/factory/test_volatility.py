from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.factory.conftest import make_bars
from src.factory.volatility import compute_yang_zhang, classify_expanding_tercile


def test_yang_zhang_matches_hand_computed_value():

    rows = [
        ("09:31", 100.0, 102.0, 99.0, 101.0, 100),
        ("09:32", 100.0, 101.0, 98.0, 100.0, 100),
        ("09:33", 100.0, 103.0, 97.0, 102.0, 100),
    ]
    bars = make_bars({"2023-01-03": rows})
    yz = compute_yang_zhang(bars, window=3, min_periods=3, k=0.1)

    assert yz.iloc[:2].isna().all()

    expected_yz2 = 0.1 * 6.535787523554347e-05 + 0.9 * 0.0009075299130701458
    assert np.isclose(yz.iloc[2], np.sqrt(expected_yz2))


@pytest.mark.parametrize("k", [0.0, 0.34, 1.0])
def test_yang_zhang_recovers_the_volatility_of_a_random_walk(k):
    sigma, bars, steps = 0.001, 2000, 400
    rng = np.random.default_rng(7)
    path = np.cumsum(rng.normal(0, sigma / np.sqrt(steps), (bars, steps)), axis=1)
    path = np.hstack([np.zeros((bars, 1)), path])
    frame = pd.DataFrame(
        dict(
            open=100.0,
            high=100 * np.exp(path.max(axis=1)),
            low=100 * np.exp(path.min(axis=1)),
            close=100 * np.exp(path[:, -1]),
            session="2023-01-03",
        )
    )
    yz = compute_yang_zhang(frame, window=bars, min_periods=bars, k=k)
    assert yz.iloc[-1] == pytest.approx(sigma, rel=0.06)


def test_yang_zhang_no_cross_session_carry():
    rows_a = [("09:31", 100.0, 102.0, 99.0, 101.0, 100)] * 3
    rows_b = [("09:31", 50.0, 51.0, 49.5, 50.5, 100)] * 3
    bars = make_bars({"2023-01-03": rows_a, "2023-01-04": rows_b})
    yz = compute_yang_zhang(bars, window=3, min_periods=3, k=0.1)

    assert np.isnan(yz.iloc[3])
    assert np.isnan(yz.iloc[4])

    assert not np.isnan(yz.iloc[5])
    # The second session has the same bars at half the price.
    assert yz.iloc[2] > 0
    assert np.isclose(yz.iloc[5], yz.iloc[2])


def test_tercile_min_prior_and_ties_at_boundary():

    session = pd.Series(["2023-01-03"] * 8)
    values = pd.Series([10.0] * 7 + [10.0])
    regime = classify_expanding_tercile(values, session, min_prior=7)
    assert regime.iloc[:7].isna().all()
    assert regime.iloc[7] == "HIGH"


def test_tercile_current_bar_excluded_from_own_reference_set():

    values = pd.Series([5.606, 9.554, 2.297, 9.538])
    session = pd.Series(["2023-01-03"] * 4)
    regime = classify_expanding_tercile(values, session, min_prior=3)
    assert regime.iloc[3] == "HIGH"
