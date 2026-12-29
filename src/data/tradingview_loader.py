"""Load TradingView CSV exports as New York time bars."""

import glob as globmod
import os
import pandas as pd

from src.utils.market_calendar import filter_to_sessions


def _parse_tv_csv(file_path: str) -> pd.DataFrame:
    """Read one TradingView CSV and return OHLCV bars indexed by New York time.

    TradingView names the column ``time`` and writes either UNIX seconds or ISO
    times with an offset. A time without an offset is an error: nothing in the
    file says which timezone it is in.
    """
    df = pd.read_csv(file_path)
    column = "time" if "time" in df.columns else "datetime"
    if column not in df.columns:
        raise ValueError(f"{file_path} has no 'time' or 'datetime' column")
    stamps = df[column]
    if pd.api.types.is_numeric_dtype(stamps):
        times = pd.to_datetime(stamps, unit="s", utc=True)
    elif stamps.astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
        times = pd.to_datetime(stamps, utc=True, format="mixed")
    else:
        raise ValueError(f"{file_path}: each time needs a UTC offset")
    df.index = pd.DatetimeIndex(times).tz_convert("America/New_York")
    df.index.name = "timestamp"
    cols = ["open", "high", "low", "close", "volume"]
    return df[[c for c in cols if c in df.columns]]


def load_tradingview_csv(
    path: str = "data/TV/equities/QQQ/5min",
    start: str = None,
    end: str = None,
) -> pd.DataFrame:
    """Load TradingView CSVs from a directory (or single file) and return OHLCV in New York time.

    Accepts either a directory (globs all *.csv files and concatenates) or a
    direct path to a single CSV file. Timestamps are converted to New York
    time. Duplicates are dropped and the result is sorted by time.

    Parameters
    ----------
    path : str
        Directory containing TradingView CSV exports, or path to a single CSV.
    start, end : str, optional
        YYYY-MM-DD date filters (inclusive on both ends).
    """
    if os.path.isdir(path):
        files = sorted(globmod.glob(os.path.join(path, "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {path}")
        frames = [_parse_tv_csv(f) for f in files]
        df = pd.concat(frames).sort_index()
        df = df[~df.index.duplicated(keep="last")]
    elif os.path.isfile(path):
        df = _parse_tv_csv(path)
    else:
        raise FileNotFoundError(f"TradingView data not found at {path}")

    df = filter_to_sessions(df)

    if start:
        df = df[df.index >= pd.Timestamp(start, tz="America/New_York")]
    if end:
        df = df[
            df.index < pd.Timestamp(end, tz="America/New_York") + pd.Timedelta(days=1)
        ]

    return df
