"""Volatility Z-Score indicator.

Computes a rolling z-score on an implied-vol proxy (VXN for QQQ, VIX for SPY).
Measures how many standard deviations today's IV level is from its recent mean.

z_score = (VXN_today - rolling_mean) / rolling_std

A negative z-score means vol is below its recent average (calm regime).
A positive z-score means vol is above its recent average (stressed regime).

Uses yesterday's VXN close for today's signal (no lookahead bias).
"""

from __future__ import annotations

import pandas as pd

from src.indicators.regime.vol_risk_premium import _load_iv_proxy

CATEGORY = "regime"


def compute_vol_zscore(
    df: pd.DataFrame,
    ticker: str = "QQQ",
    window: int = 20,
) -> pd.Series:
    """Compute rolling z-score of VXN daily close.

    Parameters
    ----------
    df : DataFrame with 5-min OHLCV bars (tz-aware or tz-naive DatetimeIndex)
    ticker : equity ticker (determines which vol index to use)
    window : rolling window in trading days for mean/std (default 20)

    Returns
    -------
    pd.Series : z-score aligned to input df index.
        Negative = vol below recent average (calm).
        Positive = vol above recent average (stressed).
    """
    iv_proxy = _load_iv_proxy(ticker)

    rolling_mean = iv_proxy.rolling(window=window).mean()
    rolling_std = iv_proxy.rolling(window=window).std()
    z_daily = (iv_proxy - rolling_mean) / rolling_std

    z_daily_shifted = z_daily.shift(1)

    idx_dates = (
        df.index.tz_convert(None).normalize() if df.index.tz else df.index.normalize()
    )
    z_aligned = z_daily_shifted.reindex(idx_dates, method="ffill")
    z_aligned.index = df.index

    return z_aligned
