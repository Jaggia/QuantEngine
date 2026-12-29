import numpy as np
import pandas as pd
from src.indicators.trend.efficiency_ratio import compute_efficiency_ratio


def _make_df(closes):
    n = len(closes)
    idx = pd.date_range("2026-01-01 09:30", periods=n, freq="5min")
    return pd.DataFrame({"close": closes}, index=idx)


def test_monotonic_series_gives_er_one():
    closes = [100.0 + i for i in range(20)]
    df = _make_df(closes)
    er = compute_efficiency_ratio(df, period=10)

    assert er.iloc[-1] == 1.0


def test_alternating_series_gives_er_zero():
    closes = [
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
        100.0,
        101.0,
    ]
    df = _make_df(closes)
    er = compute_efficiency_ratio(df, period=10)

    assert er.iloc[-1] == 0.0


def test_er_always_in_range():
    np.random.seed(42)
    closes = list(np.cumsum(np.random.randn(100)) + 200)
    df = _make_df(closes)
    er = compute_efficiency_ratio(df, period=10)
    valid = er.dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_leading_values_zero():
    closes = [100.0 + i * 0.5 for i in range(15)]
    df = _make_df(closes)
    er = compute_efficiency_ratio(df, period=10)

    assert (er.iloc[:10] == 0).all()
