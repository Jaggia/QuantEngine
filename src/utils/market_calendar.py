from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right
from datetime import date
from functools import lru_cache

import pandas as pd

logger = logging.getLogger(__name__)

MARKET_TZ = "America/New_York"
DEFAULT_OPEN = "09:30"
DEFAULT_CLOSE = "16:00"

@lru_cache(maxsize=1)
def _calendar():
    """The NASDAQ calendar. A missing or broken install raises, because guessing
    16:00 closes would silently mis-handle every early-close day."""
    try:
        import pandas_market_calendars as mcal
    except ImportError as exc:
        raise ImportError(
            "pandas-market-calendars could not be imported; it supplies session and "
            f"early-close times. Reinstall it with a supported version ({exc})"
        ) from exc
    return mcal.get_calendar("NASDAQ")


@lru_cache(maxsize=8)
def _schedule(start: str, end: str) -> pd.DataFrame:
    """Trading sessions in [start, end]; empty when the range holds none."""
    return _calendar().schedule(
        start_date=pd.Timestamp(start), end_date=pd.Timestamp(end)
    )


def _session_frame(dates: pd.DatetimeIndex) -> pd.DataFrame | None:
    """market_open/market_close in market tz, indexed by date."""
    if len(dates) == 0:
        return None
    sched = _schedule(str(dates.min().date()), str(dates.max().date()))
    if sched.empty:
        return pd.DataFrame(columns=["open", "close"])
    out = pd.DataFrame(
        {
            "open": sched["market_open"].dt.tz_convert(MARKET_TZ),
            "close": sched["market_close"].dt.tz_convert(MARKET_TZ),
        }
    )
    out.index = pd.to_datetime(sched.index).date
    return out


def get_session_close(date, default: str = DEFAULT_CLOSE) -> pd.Timestamp:
    """Session close for `date`, or `default` when it is not a trading day.

    Returns a tz-aware timestamp in market time. A non-trading date falls back
    to the default rather than raising, so callers can stay simple.
    """
    ts = pd.Timestamp(date)
    day = ts.date()
    sched = _schedule(str(day), str(day))
    if not sched.empty:
        return sched["market_close"].iloc[0].tz_convert(MARKET_TZ)
    h, m = map(int, default.split(":"))
    return pd.Timestamp(day, tz=MARKET_TZ) + pd.Timedelta(hours=h, minutes=m)


def is_early_close(date, regular_close: str = DEFAULT_CLOSE) -> bool:
    """True when `date` closes before the regular session close."""
    close = get_session_close(date, default=regular_close)
    h, m = map(int, regular_close.split(":"))
    return (close.hour, close.minute) < (h, m)


def filter_to_sessions(
    df: pd.DataFrame,
    default_open: str = DEFAULT_OPEN,
    default_close: str = DEFAULT_CLOSE,
    drop_non_trading_days: bool = True,
) -> pd.DataFrame:
    """Trim bars to each date's real session, dropping the phantom tail.

    Bars are kept on [open, close). Dates the calendar does not list as
    trading days are dropped when `drop_non_trading_days` is set — they hold
    no tradeable session, so any bars there are artefacts.
    """
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df

    sessions = _session_frame(df.index)
    if sessions is None:
        return df

    dates = pd.Series(df.index.date, index=df.index)
    opens = pd.to_datetime(dates.map(sessions.get("open")), errors="coerce", utc=True)
    closes = pd.to_datetime(dates.map(sessions.get("close")), errors="coerce", utc=True)

    known = closes.notna()
    if not known.any():
        logger.warning(
            "Dropped all %d bar(s): no trading session on %s",
            len(df),
            ", ".join(sorted({str(d) for d in df.index.date})[:5]),
        )
        return df.iloc[0:0] if drop_non_trading_days else df

    idx_utc = pd.Series(df.index.tz_convert("UTC"), index=df.index)
    in_session = known & (idx_utc >= opens) & (idx_utc < closes)

    n_after = int((known & (idx_utc >= closes)).sum())
    if n_after:
        affected = sorted({str(d) for d in df.index[known & (df.index >= closes)].date})
        logger.warning(
            "Dropped %d bar(s) after the real session close on %d date(s): %s%s",
            n_after,
            len(affected),
            ", ".join(affected[:5]),
            " ..." if len(affected) > 5 else "",
        )

    if drop_non_trading_days:
        n_unknown = int((~known).sum())
        if n_unknown:
            logger.warning(
                "Dropped %d bar(s) on %d non-trading date(s)",
                n_unknown,
                len({str(d) for d in df.index[~known].date}),
            )
        return df[in_session]

    return df[in_session | ~known]


NYSE_CAL_START = date(2015, 1, 1)
NYSE_CAL_END = date(2030, 12, 31)

_NYSE_EXTRA_CLOSURES = (date(2018, 12, 5), date(2025, 1, 9))

_NYSE_SATURDAY_NEW_YEAR_FRIDAYS = (
    date(2010, 12, 31),
    date(2021, 12, 31),
    date(2027, 12, 31),
)


def _as_date(d) -> date:
    if isinstance(d, str):
        return date.fromisoformat(d[:10])
    if isinstance(d, pd.Timestamp):
        return d.date()
    if isinstance(d, date):
        return d if type(d) is date else date(d.year, d.month, d.day)
    return pd.Timestamp(d).date()


@lru_cache(maxsize=1)
def _nyse_session_list() -> tuple[tuple[date, ...], dict]:
    from pandas.tseries.holiday import (
        AbstractHolidayCalendar,
        GoodFriday,
        Holiday,
        USLaborDay,
        USMartinLutherKingJr,
        USMemorialDay,
        USPresidentsDay,
        USThanksgivingDay,
        nearest_workday,
    )

    class _NYSE(AbstractHolidayCalendar):
        rules = [
            Holiday("NewYear", month=1, day=1, observance=nearest_workday),
            USMartinLutherKingJr,
            USPresidentsDay,
            GoodFriday,
            USMemorialDay,
            Holiday(
                "Juneteenth",
                month=6,
                day=19,
                start_date="2022-01-01",
                observance=nearest_workday,
            ),
            Holiday("July4", month=7, day=4, observance=nearest_workday),
            USLaborDay,
            USThanksgivingDay,
            Holiday("Christmas", month=12, day=25, observance=nearest_workday),
        ]

    hol = {d.date() for d in _NYSE().holidays(NYSE_CAL_START, NYSE_CAL_END)}
    hol -= set(_NYSE_SATURDAY_NEW_YEAR_FRIDAYS)
    hol |= set(_NYSE_EXTRA_CLOSURES)
    days = tuple(
        d.date()
        for d in pd.bdate_range(NYSE_CAL_START, NYSE_CAL_END)
        if d.date() not in hol
    )
    return days, {d: i for i, d in enumerate(days)}


def nyse_sessions(start, end) -> list[date]:
    """NYSE sessions in the inclusive span [start, end] (dates or ISO strings).

    Raises ValueError outside the rule-checked coverage window (2015–2030).
    """
    s, e = _as_date(start), _as_date(end)
    if s < NYSE_CAL_START or e > NYSE_CAL_END:
        raise ValueError(
            f"NYSE calendar covers {NYSE_CAL_START}..{NYSE_CAL_END}; asked for {s}..{e}"
        )
    days, _ = _nyse_session_list()
    return list(days[bisect_left(days, s) : bisect_right(days, e)])


def nyse_dte(expiry, session) -> int | None:
    """Trading sessions from ``session`` to ``expiry`` (0 = same day).

    None when either date is not an NYSE session.
    """
    _, idx = _nyse_session_list()
    e, s = idx.get(_as_date(expiry)), idx.get(_as_date(session))
    if e is None or s is None:
        return None
    return e - s
