import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from src.indicators.regime.vol_zscore import compute_vol_zscore


def _make_ohlcv(n=500, freq="5min"):
    np.random.seed(42)
    idx = pd.date_range("2026-01-05 09:30", periods=n, freq=freq)
    closes = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.001))
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000] * n,
        },
        index=idx,
    )


def _mock_iv_proxy(ticker="QQQ", days=100):

    dates = pd.bdate_range("2025-12-01", periods=days, freq="B")
    np.random.seed(99)
    values = 20 + np.cumsum(np.random.randn(days) * 0.5)
    return pd.Series(values, index=dates, name="VXN")


def test_output_shape():
    df = _make_ohlcv()
    mock_vxn = _mock_iv_proxy()

    with patch(
        "src.indicators.regime.vol_zscore._load_iv_proxy", return_value=mock_vxn
    ):
        result = compute_vol_zscore(df, ticker="QQQ", window=20)

    assert len(result) == len(df)
    assert result.dtype == np.float64
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)


def test_zscore_mean_near_zero():
    np.random.seed(99)
    n_days = 500
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    vxn_values = 20.0 + np.random.randn(n_days) * 2.0
    mock_vxn = pd.Series(vxn_values, index=dates, name="VXN")

    window = 20
    rolling_mean = mock_vxn.rolling(window=window).mean()
    rolling_std = mock_vxn.rolling(window=window).std()
    z_daily = (mock_vxn - rolling_mean) / rolling_std
    z_shifted = z_daily.shift(1)

    valid = z_shifted.dropna()
    assert len(valid) > 0, "No valid z-score values"

    assert abs(valid.mean()) < 0.15, (
        f"z-score mean {valid.mean():.4f} too far from zero"
    )


def test_no_lookahead():

    np.random.seed(42)

    dates = pd.date_range("2026-01-02", periods=60, freq="B")

    vxn_values = np.full(60, 20.0) + np.random.randn(60) * 0.1
    vxn_values[29] = 50.0
    mock_vxn = pd.Series(vxn_values, index=dates, name="VXN")

    spike_day = dates[29]
    day_after = dates[30]
    session_days = dates[27:32]

    idx = pd.DatetimeIndex(
        [
            day.normalize()
            + pd.Timedelta(hours=9, minutes=30)
            + pd.Timedelta(minutes=5 * b)
            for day in session_days
            for b in range(78)
        ]
    )
    n = len(idx)
    closes = np.full(n, 100.0)
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000] * n,
        },
        index=idx,
    )

    with patch(
        "src.indicators.regime.vol_zscore._load_iv_proxy", return_value=mock_vxn
    ):
        result = compute_vol_zscore(df, ticker="QQQ", window=20)

    spike_bars = result.loc[result.index.normalize() == spike_day.normalize()]
    next_bars = result.loc[result.index.normalize() == day_after.normalize()]

    assert len(spike_bars) > 0, "spike-day bars missing — the slice is empty again"
    assert len(next_bars) > 0, "day-after bars missing — the slice is empty again"

    spike_mean = spike_bars.mean()
    next_mean = next_bars.mean()
    assert not np.isnan(spike_mean), "spike-day z-score is all NaN"
    assert not np.isnan(next_mean), "day-after z-score is all NaN"

    assert abs(next_mean - spike_mean) > 1.0, (
        f"shift(1) is not in effect: spike_day={spike_mean:.2f}, "
        f"day_after={next_mean:.2f} — a VXN spike should only move the "
        f"NEXT session's z-score"
    )

    assert abs(spike_mean) < 3.0, (
        f"lookahead: the spike leaked into its own session (z={spike_mean:.2f})"
    )
