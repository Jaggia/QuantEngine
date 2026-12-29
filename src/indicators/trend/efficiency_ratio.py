"""Kaufman Efficiency Ratio (ER).

Measures the directional efficiency of price movement over a lookback window.
ER = |net displacement| / total path length

- 1.0 = perfectly directional (every bar moves the same direction)
- 0.0 = perfectly choppy (price returns to start with maximum path length)

Higher ER = trending regime, lower ER = ranging/choppy regime.
"""

import numpy as np
import pandas as pd


CATEGORY = "trend"


def compute_efficiency_ratio(df: pd.DataFrame, period: int = 10) -> pd.Series:
    """Compute Kaufman Efficiency Ratio.

    Parameters
    ----------
    df : DataFrame with a ``close`` column.
    period : lookback window in bars (default 10).

    Returns
    -------
    pd.Series of ER values in [0, 1], named ``efficiency_ratio``.
    Leading ``period`` values are NaN → filled with 0 for signal safety.
    """
    close = df["close"]
    direction = (close - close.shift(period)).abs()
    volatility = close.diff().abs().rolling(period).sum()
    er = direction / volatility.replace(0, np.nan)
    return er.fillna(0).rename("efficiency_ratio")
