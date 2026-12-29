import pandas as pd


def parse_hhmm(s: str) -> tuple[int, int]:
    parts = s.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Cannot parse HH:MM from {s!r}")
    return int(parts[0]), int(parts[1])


def get_market_hours_window(
    bar_time: pd.Timestamp | str,
    open_time: str = "09:30",
    close_time: str = "16:00",
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Get the standard market hours window for a given date.

    Parameters
    ----------
    bar_time : pd.Timestamp or str
        The reference time to derive the market date from.
    open_time : str
        The market open time (HH:MM format, default 09:30).
    close_time : str
        The market close time (HH:MM format, default 16:00).

    Returns
    -------
    (day_start, day_end) : tuple of pd.Timestamp
        Localised timestamps for the market open and close on that date.
    """
    ts = pd.Timestamp(bar_time)
    tz = ts.tz

    open_h, open_m = map(int, open_time.split(":"))
    close_h, close_m = map(int, close_time.split(":"))

    naive_day = (ts.tz_localize(None) if tz is not None else ts).normalize()
    day_start = naive_day + pd.Timedelta(hours=open_h, minutes=open_m)
    day_end = naive_day + pd.Timedelta(hours=close_h, minutes=close_m)

    if tz is not None:
        day_start = day_start.tz_localize(
            tz, nonexistent="shift_forward", ambiguous=True
        )
        day_end = day_end.tz_localize(tz, nonexistent="shift_forward", ambiguous=True)

    return day_start, day_end
