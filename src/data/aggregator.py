import logging

import pandas as pd

from src.constants import DEFAULT_EOD_CUTOFF
from src.utils.market_calendar import filter_to_sessions

logger = logging.getLogger(__name__)

# Marks a 5-minute bar whose first minute is missing: its "open" is a later
# price, which the backtester must not fill an entry at.
OPEN_IS_LATE = "open_is_late"


def aggregate_to_Nmin(
    df: pd.DataFrame, n: int, drop_incomplete: bool = False
) -> pd.DataFrame:
    agg_map = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    cols = [c for c in df.columns if c in agg_map]
    resampled = (
        df[cols]
        .resample(f"{n}min", label="left", closed="left")
        .agg({c: agg_map[c] for c in cols})
    )

    complete = resampled.dropna(subset=["open", "high", "low", "close"])

    if not drop_incomplete:
        return complete

    expected = df[cols].resample(f"{n}min", label="left", closed="left").size()
    per_bucket = None
    src_freq = pd.infer_freq(df.index)
    if src_freq is not None:
        try:
            src_delta = pd.Timedelta(pd.tseries.frequencies.to_offset(src_freq))
            if src_delta > pd.Timedelta(0):
                per_bucket = int(pd.Timedelta(f"{n}min") / src_delta)
        except (ValueError, TypeError):
            per_bucket = None
    if not per_bucket or per_bucket <= 0:
        per_bucket = int(expected.max()) if len(expected) else 0
    if per_bucket <= 0:
        return complete

    full = expected[expected >= per_bucket].index
    dropped = len(complete) - len(complete.index.intersection(full))
    if dropped:
        logger.info("Dropped %d incomplete %d-min bucket(s)", dropped, n)
    return complete.loc[complete.index.intersection(full)]


def aggregate_1m_to_5m(
    df_1m: pd.DataFrame, eod_cutoff_time: str = DEFAULT_EOD_CUTOFF
) -> pd.DataFrame:
    """Resample 1-minute OHLCV bars to 5-minute bars.

    Parameters
    ----------
    df_1m : pd.DataFrame
        DataFrame with a DatetimeIndex and at minimum
        open, high, low, close, volume columns.  May also contain
        symbol, trade_count, vwap — symbol and trade_count are carried
        forward; vwap is dropped (can't be naively aggregated).
        A timezone-aware index is converted to New York; a naive one is
        taken as New York time.
    eod_cutoff_time : str
        The final bar time to include (HH:MM).

    Returns
    -------
    pd.DataFrame
        5-minute bars in the same format, filtered to 09:30–cutoff.
        A bucket with at least one minute bar is kept; empty ones are dropped.
        When any bar lacks its first minute, a boolean ``open_is_late`` column
        marks it.
    """
    agg_map = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }

    if "symbol" in df_1m.columns:
        agg_map["symbol"] = "first"
    if "trade_count" in df_1m.columns:
        agg_map["trade_count"] = "sum"

    cols_to_use = [c for c in df_1m.columns if c in agg_map]
    df_work = df_1m[cols_to_use]
    if df_work.index.tz is None:
        # Clock changes happen overnight, so an unmatched minute is outside the session.
        df_work = df_work.tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="NaT"
        )
        df_work = df_work[df_work.index.notna()]
    else:
        df_work = df_work.tz_convert("America/New_York")

    df_5m = df_work.resample("5min", label="left", closed="left").agg(
        {c: agg_map[c] for c in cols_to_use}
    )

    minutes = df_work.index[df_work["open"].notna()]
    first_minute = pd.Series(minutes, index=minutes).resample("5min").first()

    df_5m = df_5m.dropna(subset=["open", "high", "low", "close"])

    df_5m = df_5m.between_time("09:30", eod_cutoff_time)

    df_5m = df_5m[df_5m.index.dayofweek < 5]

    df_5m = filter_to_sessions(df_5m)

    late = first_minute.reindex(df_5m.index).dt.floor("min") != df_5m.index
    if late.any():
        logger.warning(
            "%d of %d 5-min bars lack their first minute", late.sum(), len(late)
        )
        df_5m[OPEN_IS_LATE] = late.to_numpy()

    return df_5m
