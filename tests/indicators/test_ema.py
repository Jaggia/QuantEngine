import numpy as np
import pandas as pd
import pytest

from src.indicators import compute_ema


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


class TestComputeEma:
    def test_output_length(self, sample_ohlcv):
        ema = compute_ema(sample_ohlcv, period=10)
        assert len(ema) == len(sample_ohlcv)

    def test_no_nan_after_warmup(self, sample_ohlcv):
        ema = compute_ema(sample_ohlcv, period=10)
        assert ema.isna().sum() == 0

    def test_flat_price_equals_price(self):
        n = 50
        df = pd.DataFrame({"close": [100.0] * n})
        ema = compute_ema(df, period=20)
        np.testing.assert_allclose(ema.values, 100.0)

    def test_different_periods_differ(self, sample_ohlcv):
        ema_10 = compute_ema(sample_ohlcv, period=10)
        ema_50 = compute_ema(sample_ohlcv, period=50)
        assert not np.allclose(ema_10.values, ema_50.values)

    def test_custom_column(self, sample_ohlcv):
        ema = compute_ema(sample_ohlcv, period=10, column="open")
        assert len(ema) == len(sample_ohlcv)

    def test_missing_column_raises(self, sample_ohlcv):
        with pytest.raises(KeyError):
            compute_ema(sample_ohlcv, period=10, column="nonexistent")

    def test_ema_10_length(self, sample_ohlcv):
        ema = compute_ema(sample_ohlcv)
        assert len(ema) == len(sample_ohlcv)
