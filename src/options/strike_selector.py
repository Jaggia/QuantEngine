from datetime import datetime, timedelta

from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    nearest_workday,
    sunday_to_monday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
)
from pandas.tseries.offsets import DateOffset

from src.constants import (
    CALENDAR_DAYS_PER_YEAR,
    DEFAULT_SIGMA,
    MINUTES_PER_DAY,
    OCC_STRIKE_MULTIPLIER,
)
from src.options.greeks import compute_greeks
from src.options.utils import dte_years as _dte_years
from src.utils.market_calendar import get_session_close


class _NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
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
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_NYSE_CAL = _NYSEHolidayCalendar()


def _is_nyse_holiday(dt: datetime) -> bool:
    import pandas as pd

    date = pd.Timestamp(dt.date())
    year = str(date.year)
    holidays = _NYSE_CAL.holidays(f"{year}-01-01", f"{year}-12-31")
    return date in holidays


_SPECIAL_CLOSURES = frozenset(
    {
        "2001-09-11",
        "2001-09-12",
        "2001-09-13",
        "2001-09-14",
        "2004-06-11",
        "2007-01-02",
        "2012-10-29",
        "2012-10-30",
        "2018-12-05",
        "2025-01-09",
    }
)

EXPIRY_RULES = ("calendar_days", "trading_sessions")


def is_trading_session(dt: datetime) -> bool:
    """True if ``dt``'s date is a full or half NYSE session."""
    if dt.weekday() >= 5 or _is_nyse_holiday(dt):
        return False
    return dt.strftime("%Y-%m-%d") not in _SPECIAL_CLOSURES


def get_session_expiry(current_date: datetime, n_sessions: int) -> datetime:
    """Expiry exactly ``n_sessions`` NYSE trading sessions after ``current_date``.

    ``n_sessions=0`` is today's close. Unlike ``get_target_expiry`` (N calendar
    days, rolled forward), a Friday with ``n_sessions=2`` gives Tuesday, not
    Monday. ``current_date`` must itself be a session -- signals only fire on
    sessions, so anything else is a caller bug and raises.
    """
    if n_sessions < 0:
        raise ValueError(f"n_sessions must be >= 0, got {n_sessions}")
    day = current_date.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    if not is_trading_session(day):
        raise ValueError(f"{day.date()} is not a trading session")
    remaining = n_sessions
    while remaining > 0:
        day += timedelta(days=1)
        if is_trading_session(day):
            remaining -= 1

    return get_session_close(day).to_pydatetime()


def build_occ_symbol(
    underlying: str, expiry: datetime, option_type: str, strike: float
) -> str:
    root = underlying.ljust(6)
    exp = expiry.strftime("%y%m%d")
    strike_int = int(round(strike * OCC_STRIKE_MULTIPLIER))
    return f"{root}{exp}{option_type}{strike_int:08d}"


def get_target_expiry(current_date: datetime, target_dte: int) -> datetime:
    """Find the expiry date for an option given DTE.

    Always returns a tz-aware datetime in America/New_York.

    QQQ and other major underlyings have daily expirations, so target_dte=N
    returns the expiry that is N calendar days from current_date, skipping
    weekends, NYSE holidays and one-off closures to the next trading day.

    - target_dte=0: today (or next trading day if holiday/weekend)
    - target_dte=1: tomorrow (or next trading day)
    - target_dte=7: 7 calendar days from now (or next trading day)
    """
    target = current_date.replace(tzinfo=None) + timedelta(days=target_dte)

    while not is_trading_session(target):
        target += timedelta(days=1)

    return get_session_close(target).to_pydatetime()


def round_to_strike(price: float, tick: float = 1.0) -> float:
    """Round price to the nearest valid strike increment."""
    return round(price / tick) * tick


def select_strike(
    underlying_price: float,
    current_time: datetime,
    option_type: str,
    config: dict,
    underlying: str = "QQQ",
) -> dict:
    """Select an option contract based on config parameters.

    Parameters
    ----------
    underlying_price : current price of the underlying
    current_time : current bar timestamp
    option_type : "C" for call, "P" for put
    config : parsed YAML config dict

    Returns
    -------
    dict with keys: strike, expiry, raw_symbol
    """
    opts = config["options"]
    target_dte = opts.get("target_dte", 7)
    if target_dte < 0:
        raise ValueError(
            f"target_dte must be >= 0, got {target_dte}. "
            "Use 0 for same-day expiry, or a positive integer for future expiry."
        )
    selection = opts.get("strike_selection", "ATM")

    expiry_rule = opts.get("expiry_rule") or "calendar_days"
    if expiry_rule == "calendar_days":
        expiry = get_target_expiry(current_time, target_dte)
    elif expiry_rule == "trading_sessions":
        expiry = get_session_expiry(current_time, target_dte)
    else:
        raise ValueError(
            f"options.expiry_rule must be one of {EXPIRY_RULES}, got {expiry_rule!r}"
        )

    tick = opts.get("strike_interval", 1.0)
    atm_strike = round_to_strike(underlying_price, tick)

    if selection == "target_delta":
        target = opts.get("target_delta", 0.5)
        dte_years = max(
            _dte_years(expiry, current_time),
            1 / (CALENDAR_DAYS_PER_YEAR * MINUTES_PER_DAY),
        )
        sigma = opts.get("sigma", DEFAULT_SIGMA)
        r = opts.get("risk_free_rate", 0.05)
        q = opts.get("dividend_yield", 0.0)

        search_count = opts.get("strike_search_count", 50)

        best_strike, best_diff = atm_strike, float("inf")
        for off in range(-search_count, search_count + 1):
            candidate = atm_strike + off * tick
            if candidate <= 0:
                continue
            g = compute_greeks(
                S=underlying_price,
                K=candidate,
                T=dte_years,
                sigma=sigma,
                r=r,
                q=q,
                option_type=option_type,
            )
            diff = abs(abs(g["delta"]) - target)
            if diff < best_diff:
                best_diff = diff
                best_strike = candidate
        strike = best_strike
    else:
        offset = 0
        if selection == "1_ITM":
            offset = tick if option_type == "C" else -tick
        elif selection == "1_OTM":
            offset = -tick if option_type == "C" else tick
        elif selection == "2_ITM":
            offset = 2 * tick if option_type == "C" else -2 * tick
        elif selection == "2_OTM":
            offset = -2 * tick if option_type == "C" else 2 * tick

        strike = atm_strike - offset

    raw_symbol = build_occ_symbol(underlying, expiry, option_type, strike)

    return {
        "strike": strike,
        "expiry": expiry,
        "raw_symbol": raw_symbol,
    }
