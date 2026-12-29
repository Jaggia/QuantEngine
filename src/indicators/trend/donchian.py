"""Donchian Channel indicator.

Computes rolling upper/lower bands from highest-high and lowest-low.
Used as a regime filter: price position within the channel classifies
whether the market is trending (near band edges) or range-bound (near mid).
"""

import pandas as pd

CATEGORY = "trend"


def compute_donchian(
    df: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """Compute Donchian channel upper, lower, and mid bands.

    Parameters
    ----------
    df : DataFrame with 'high', 'low', 'close' columns
    period : lookback window for highest-high / lowest-low

    Returns
    -------
    DataFrame with columns: donchian_upper, donchian_lower, donchian_mid, donchian_pos
        - donchian_pos: position ratio (close - lower) / (upper - lower), 0.0 to 1.0
          Guarded against division by zero (returns 0.5 when upper == lower).
    """
    upper = df["high"].rolling(window=period).max()
    lower = df["low"].rolling(window=period).min()
    mid = (upper + lower) / 2.0

    width = upper - lower
    pos = (df["close"] - lower) / width.replace(0, float("nan"))
    pos = pos.fillna(0.5)

    return pd.DataFrame(
        {
            "donchian_upper": upper,
            "donchian_lower": lower,
            "donchian_mid": mid,
            "donchian_pos": pos,
        }
    )
