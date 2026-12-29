import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CATEGORY = "mean_reversion"


def compute_cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute the Commodity Channel Index (CCI).

    Measures deviation from statistical mean.

    Parameters
    ----------
    df     : DataFrame with 'high', 'low', 'close' columns
    period : lookback period (default 20)

    Returns
    -------
    pd.Series : CCI values; first ``period`` bars are NaN during warm-up
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    sma = tp.rolling(window=period).mean()

    mean_dev = tp.rolling(window=period).apply(
        lambda x: np.abs(x - np.mean(x)).mean(), raw=True
    )

    cci = (tp - sma) / (0.015 * mean_dev)
    return cci
