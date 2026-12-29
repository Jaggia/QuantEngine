import logging

import pandas as pd

logger = logging.getLogger(__name__)

CATEGORY = "volume"


def compute_vwap(df: pd.DataFrame) -> pd.Series:
    """Compute VWAP with daily reset.

    Requires 'high', 'low', 'close', 'volume' columns and a DatetimeIndex.

    Parameters
    ----------
    df : DataFrame with OHLCV data and DatetimeIndex

    Returns
    -------
    pd.Series : VWAP values, resetting at the start of each trading day
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_volume = typical_price * df["volume"]

    dates = df.index.date
    cum_tp_vol = tp_volume.groupby(dates).cumsum()
    cum_vol = df["volume"].groupby(dates).cumsum()

    zero_vol_count = (df["volume"] == 0).sum()
    if zero_vol_count > 0:
        logger.warning(
            "compute_vwap: %d zero-volume bar(s) detected — will be forward-filled",
            zero_vol_count,
        )

    vwap = cum_tp_vol / cum_vol
    vwap = vwap.replace([float("inf"), float("-inf")], float("nan"))

    vwap = vwap.groupby(dates).transform(lambda s: s.ffill())
    return vwap
