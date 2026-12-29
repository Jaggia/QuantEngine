from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.utils.market_calendar import filter_to_sessions

logger = logging.getLogger(__name__)

NY = "America/New_York"


def _to_new_york(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
    return parsed.dt.tz_convert(NY)


def _month_starts(end_day: pd.Timestamp, count: int = 4) -> list[pd.Timestamp]:
    current = end_day.to_period("M").to_timestamp()
    return [current - pd.DateOffset(months=offset) for offset in range(count)]


def parse_range(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Extract (start_day, end_day) from a legacy QQQ range filename if present."""
    match = re.search(r"(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})", path.name)
    if not match:
        return None
    return pd.Timestamp(match.group(1)), pd.Timestamp(match.group(2))


_parse_range = parse_range


def resolve_equity_files(
    symbol: str,
    data_path: Path,
    end_day: pd.Timestamp,
    lookback_months: int = 4,
) -> list[Path]:
    starts = _month_starts(end_day, count=lookback_months)
    files: list[Path] = []
    for month in starts:
        nested = data_path / str(month.year) / f"{symbol}_1min_{month:%Y%m}.csv"
        flat_month = data_path / f"{symbol}_1min_{month:%Y%m}.csv"
        if nested.exists():
            files.append(nested)
        elif flat_month.exists():
            files.append(flat_month)
    if symbol == "QQQ":
        window_start = end_day - pd.Timedelta(days=100)
        for path in data_path.glob("QQQ_1min_*.csv"):
            date_range = _parse_range(path)
            if (
                date_range
                and date_range[1] >= window_start
                and date_range[0] <= end_day
            ):
                files.append(path)
    return sorted(set(files), key=lambda p: (p.stat().st_size, str(p)))


def load_equity_bars(
    paths: Sequence[Path],
    start_day: pd.Timestamp,
    end_day: pd.Timestamp,
) -> pd.DataFrame:
    """Read and merge 1-minute equity CSVs into a single RTH DataFrame.

    Bars at or after an early close, and on non-trading days, are dropped.
    """
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        timestamp_column = "ts_event" if "ts_event" in frame else "timestamp"
        required = {timestamp_column, "open", "high", "low", "close", "volume"}
        if not required.issubset(frame.columns):
            logger.warning("Skipping malformed equity file %s", path)
            continue
        frame["timestamp"] = (
            _to_new_york(frame[timestamp_column])
            .astype("datetime64[ns, America/New_York]")
            .array
        )
        mask = (
            (frame["timestamp"].dt.date >= start_day.date())
            & (frame["timestamp"].dt.date <= end_day.date())
            & (frame["timestamp"].dt.time >= pd.Timestamp("09:30").time())
            & (frame["timestamp"].dt.time < pd.Timestamp("16:00").time())
        )
        frames.append(
            frame.loc[mask, ["timestamp", "open", "high", "low", "close", "volume"]]
        )
    if not frames:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
    bars = (
        pd.concat(frames, ignore_index=True)
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="first")
    )
    bars.index = pd.DatetimeIndex(bars["timestamp"]).rename(None)
    return filter_to_sessions(bars).reset_index(drop=True)


def load_equity_history(
    symbol: str,
    session_date: str,
    data_path: Path,
    lookback_days: int = 100,
) -> pd.DataFrame:
    """Load local RTH bars through the session, preferring specific files."""
    end_day = pd.Timestamp(session_date)
    start_day = end_day - pd.Timedelta(days=lookback_days)
    paths = resolve_equity_files(symbol, data_path, end_day)
    result = load_equity_bars(paths, start_day, end_day)
    if result.empty or end_day.date() not in set(result["timestamp"].dt.date):
        raise FileNotFoundError(
            f"{symbol} 1-minute data unavailable for {session_date}"
        )
    return result
