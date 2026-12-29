import pandas as pd
import numpy as np
from src.indicators.trend.donchian import compute_donchian


def _make_df(highs, lows, closes):
    n = len(highs)
    idx = pd.date_range("2026-01-01 09:30", periods=n, freq="5min")
    return pd.DataFrame({"high": highs, "low": lows, "close": closes}, index=idx)


def test_donchian_basic():
    df = _make_df([10, 20, 15, 25, 30], [5, 8, 12, 10, 15], [8, 18, 14, 22, 28])
    dc = compute_donchian(df, period=3)

    assert dc["donchian_upper"].iloc[2] == 20
    assert dc["donchian_lower"].iloc[2] == 5
    assert dc["donchian_mid"].iloc[2] == 12.5


def test_donchian_pos_range():
    df = _make_df(list(range(10, 30)), list(range(5, 25)), list(range(7, 27)))
    dc = compute_donchian(df, period=5)
    valid = dc["donchian_pos"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_donchian_zero_width_guard():
    df = _make_df([10] * 10, [10] * 10, [10] * 10)
    dc = compute_donchian(df, period=3)
    valid = dc["donchian_pos"].dropna()
    assert (valid == 0.5).all()
