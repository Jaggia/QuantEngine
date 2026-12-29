import logging

import pandas as pd

logger = logging.getLogger(__name__)


CATEGORY = "mean_reversion"

from src.indicators.base import rolling_high_low


def compute_williams_r(df: pd.DataFrame, period: int) -> pd.Series:
    """Compute Williams %R.

    Williams %R measures the level of the close relative to the highest high
    over a lookback period. Values range from -100 to 0.

    Parameters
    ----------
    df : DataFrame with 'high', 'low', 'close' columns
    period : lookback window

    Returns
    -------
    pd.Series : Williams %R values (-100 to 0)
    """
    high_roll, low_roll = rolling_high_low(df, period)

    range_ = high_roll - low_roll

    wr = -100.0 * (high_roll - df["close"]) / range_.replace(0, float("nan"))
    return wr
