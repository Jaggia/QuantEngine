"""Rate of Change (ROC) indicator.

Computes the percentage change between the current close and the close N bars ago.
Unbounded, un-smoothed pure momentum signal — positive = price rising, negative = falling.
"""

import pandas as pd

CATEGORY = "momentum"


def compute_roc(df: pd.DataFrame, period: int = 10) -> pd.Series:
    """Compute the Rate of Change.

    Parameters
    ----------
    df     : DataFrame with a 'close' column
    period : lookback period in bars (default 10)

    Returns
    -------
    pd.Series : ROC values as percentage; first ``period`` bars are NaN during warm-up
    """
    roc = df["close"].pct_change(periods=period) * 100.0
    return roc
