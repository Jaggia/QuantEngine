"""Bollinger %B — price position within Bollinger Bands.

%B measures where price sits relative to the Bollinger Bands:
  - 0.0  → price exactly at lower band
  - 0.5  → price at the SMA (middle band)
  - 1.0  → price exactly at upper band
  - <0   → below lower band (stretched, oversold)
  - >1   → above upper band (stretched, overbought)

Mean-reversion signal: when %B snaps back above 0.2 from below, the
price is reverting from an oversold stretch. When it drops below 0.8
from above, reverting from overbought.
"""

import pandas as pd

CATEGORY = "mean_reversion"


def compute_bollinger_pctb(
    df: pd.DataFrame, period: int = 20, num_std: float = 2.0
) -> pd.Series:
    """Compute Bollinger %B.

    Parameters
    ----------
    df       : DataFrame with a 'close' column
    period   : lookback for SMA and rolling std (default 20)
    num_std  : number of standard deviations for bands (default 2.0)

    Returns
    -------
    pd.Series : %B values (typically 0–1, can go negative or above 1)
    """
    close = df["close"]
    sma = close.rolling(window=period).mean()
    std = close.rolling(window=period).std(ddof=0)

    upper = sma + num_std * std
    lower = sma - num_std * std

    band_width = upper - lower
    pctb = (close - lower) / band_width.replace(0, float("nan"))
    return pctb
