"""Volatility Risk Premium (VRP) indicator.

Computes rolling realized volatility from intraday returns and compares
it to an implied-vol proxy (VXN for QQQ, VIX for SPY) to derive the
vol risk premium — the fundamental driver of options-selling profitability.

VRP = IV_proxy - RV

When VRP > 0: options are "expensive" relative to realized vol.
When VRP < 0: options are "cheap" relative to realized vol.
"""

from __future__ import annotations

import os
import pandas as pd
import numpy as np

CATEGORY = "regime"


_BARS_PER_DAY_5MIN = 78
_TRADING_DAYS = 252
_ANN_5MIN = np.sqrt(_BARS_PER_DAY_5MIN * _TRADING_DAYS)

_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "data", "external"
)


_IV_PROXY = {
    "QQQ": "VXN",
    "SPY": "VIX",
    "IWM": "VIX",
    "NVDA": "VXN",
    "TSLA": "VIX",
}


def _load_iv_proxy(ticker: str) -> pd.Series:
    """Load cached daily IV-proxy close for the given equity ticker.

    Returns a Series indexed by date (Timestamp at midnight, tz-naive).
    """
    vol_name = _IV_PROXY.get(ticker, "VIX")
    path = os.path.join(_DATA_DIR, f"{vol_name}_daily.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"IV proxy data not found: {path}. Supply cached bars for {vol_name}."
        )
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.iloc[:, 0]


def compute_rv(
    df: pd.DataFrame,
    window_bars: int = 390,
    bars_per_day: int = 78,
    trading_days: int = 252,
) -> pd.Series:
    """Compute rolling annualized realized volatility from close-to-close returns.

    Parameters
    ----------
    df : DataFrame with 'close' column (5-min OHLCV bars)
    window_bars : lookback window in bars (default 390 = 5 trading days)
    bars_per_day : bars per trading day (78 for 5-min RTH)
    trading_days : trading days per year (252)

    Returns
    -------
    pd.Series : annualized RV in percent (comparable to VIX/VXN scale)
    """
    ann = np.sqrt(bars_per_day * trading_days)
    log_returns = np.log(df["close"] / df["close"].shift(1))
    rv = log_returns.rolling(window=window_bars).std() * ann * 100.0
    return rv


def compute_vrp(
    df: pd.DataFrame,
    ticker: str = "QQQ",
    rv_window_bars: int = 390,
    bars_per_day: int = 78,
) -> pd.Series:
    """Compute the Volatility Risk Premium (IV proxy − RV).

    Uses the previous trading day's IV-proxy close to avoid lookahead bias
    (intraday signals use yesterday's known vol-regime classification).

    Parameters
    ----------
    df : DataFrame with 'close' column (5-min OHLCV bars, tz-aware index)
    ticker : equity ticker (determines which vol index to use as IV proxy)
    rv_window_bars : RV lookback window (default 390 = 5 trading days)
    bars_per_day : bars per trading day (78 for 5-min RTH)

    Returns
    -------
    pd.Series : VRP in percentage points (IV - RV).
        Positive = options expensive, negative = options cheap.
    """
    rv = compute_rv(df, window_bars=rv_window_bars, bars_per_day=bars_per_day)

    iv_proxy = _load_iv_proxy(ticker)

    iv_prev = iv_proxy.shift(1)

    idx_dates = (
        df.index.tz_convert(None).normalize() if df.index.tz else df.index.normalize()
    )
    iv_aligned = iv_prev.reindex(idx_dates, method="ffill")
    iv_aligned.index = df.index

    vrp = iv_aligned - rv
    return vrp
