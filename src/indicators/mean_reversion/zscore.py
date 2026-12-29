import pandas as pd

CATEGORY = "mean_reversion"


def compute_zscore(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute rolling Z-score of close price.

    Parameters
    ----------
    df     : DataFrame with a 'close' column
    period : lookback window for mean and std (default 20)

    Returns
    -------
    pd.Series : z-score values (typically -3 to +3; first ``period`` bars NaN)
    """
    close = df["close"]
    mean = close.rolling(window=period).mean()
    std = close.rolling(window=period).std(ddof=0)

    z = (close - mean) / std.replace(0, float("nan"))
    return z
