import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


CATEGORY = "mean_reversion"

from src.indicators.base import double_ema_smooth, rolling_high_low


def compute_smi(df: pd.DataFrame, period: int, smooth1: int, smooth2: int) -> pd.Series:
    """Compute the Stochastic Momentum Index (SMI).

    SMI measures where the close is relative to the midpoint of the
    high-low range, double-smoothed with EMAs.

    Parameters
    ----------
    df : DataFrame with 'high', 'low', 'close' columns
    period : lookback for highest-high / lowest-low
    smooth1 : first EMA smoothing period
    smooth2 : second EMA smoothing period

    Returns
    -------
    pd.Series : SMI values (typically oscillates -100 to +100)
    """
    high_roll, low_roll = rolling_high_low(df, period)

    midpoint = (high_roll + low_roll) / 2.0
    diff = df["close"] - midpoint
    range_ = high_roll - low_roll

    diff_smooth = double_ema_smooth(diff, smooth1, smooth2)
    range_smooth = double_ema_smooth(range_, smooth1, smooth2)

    smi = 100.0 * (diff_smooth / (range_smooth / 2.0))
    smi = smi.replace([np.inf, -np.inf], np.nan)
    return smi
