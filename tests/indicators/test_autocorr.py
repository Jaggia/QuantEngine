import numpy as np
import pandas as pd
import pytest

from src.indicators.regime.autocorr import compute_return_autocorr


@pytest.fixture
def sample_ohlcv():
    np.random.seed(42)
    n = 100
    dates = pd.date_range(
        "2023-01-03 09:30", periods=n, freq="5min", tz="America/New_York"
    )
    close = 400 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame(
        {
            "open": close + np.random.randn(n) * 0.1,
            "high": close + np.abs(np.random.randn(n) * 0.3),
            "low": close - np.abs(np.random.randn(n) * 0.3),
            "close": close,
            "volume": np.random.randint(100000, 2000000, n).astype(float),
        },
        index=dates,
    )


class TestComputeReturnAutocorr:
    def test_output_length_and_name(self, sample_ohlcv):
        ac = compute_return_autocorr(sample_ohlcv, period=12, lag=1)
        assert len(ac) == len(sample_ohlcv)
        assert ac.name == "return_autocorr"
        assert not ac.isna().any()

    def test_strongly_alternating_returns_negative(self):

        prices = [100.0, 102.0] * 20
        df = pd.DataFrame({"close": prices})
        ac = compute_return_autocorr(df, period=10, lag=1)

        assert (ac.iloc[12:] < -0.5).all()

    def test_trending_persistent_returns_positive(self):
        np.random.seed(42)
        r = [0.01]
        for _ in range(80):
            r.append(0.8 * r[-1] + np.random.randn() * 0.002)

        p = [100.0]
        for ret_val in r:
            p.append(p[-1] * (1.0 + ret_val))

        df = pd.DataFrame({"close": p})
        ac = compute_return_autocorr(df, period=20, lag=1)

        assert ac.iloc[25:].mean() > 0.3

    def test_flat_prices_safe_zero(self):
        df = pd.DataFrame({"close": [100.0] * 30})
        ac = compute_return_autocorr(df, period=10, lag=1)
        assert len(ac) == 30
        assert (ac == 0.0).all()
