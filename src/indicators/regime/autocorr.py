"""Return Autocorrelation (rho_1) Indicator.

Measures serial correlation of returns over a rolling window.
rho_1 > 0 indicates momentum persistence / trending drift.
rho_1 < 0 indicates mean-reverting / choppy / alternating drift.
"""

import numpy as np
import pandas as pd

CATEGORY = "regime"


def compute_return_autocorr(
    df: pd.DataFrame,
    period: int = 12,
    lag: int = 1,
    column: str = "close",
) -> pd.Series:
    """Compute rolling lag-N return autocorrelation.

    Parameters
    ----------
    df : DataFrame with price column (default 'close').
    period : rolling window length in bars (default 12).
    lag : return lag to correlate against (default 1).
    column : price column name.

    Returns
    -------
    pd.Series of rolling autocorrelation values in [-1, 1], named 'return_autocorr'.
    NaN values (initial window or zero-variance slices) are filled with 0.0 for safety.
    """
    close = df[column]
    ret = close.pct_change()

    lagged_ret = ret.shift(lag)
    autocorr = ret.rolling(window=period, min_periods=period).corr(lagged_ret)

    return autocorr.fillna(0.0).rename("return_autocorr")
