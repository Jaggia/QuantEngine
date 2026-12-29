import pandas as pd
import pytest

from src.utils.market_calendar import (
    filter_to_sessions,
    get_session_close,
    is_early_close,
)


ET = "America/New_York"


HALF_DAYS = ["2025-11-28", "2024-11-29", "2024-07-03", "2023-11-24"]
FULL_DAYS = ["2025-11-26", "2026-06-15", "2024-03-14"]


class TestSessionClose:
    @pytest.mark.parametrize("date", HALF_DAYS)
    def test_half_days_close_at_1300(self, date):
        close = get_session_close(date)
        assert close.strftime("%H:%M") == "13:00", (
            f"{date} reported a {close.strftime('%H:%M')} close"
        )
        assert is_early_close(date) is True

    @pytest.mark.parametrize("date", FULL_DAYS)
    def test_full_days_close_at_1600(self, date):
        close = get_session_close(date)
        assert close.strftime("%H:%M") == "16:00"
        assert is_early_close(date) is False

    def test_close_is_market_tz_aware(self):
        assert str(get_session_close("2025-11-28").tz) == ET

    def test_holiday_falls_back_to_the_default(self):
        close = get_session_close("2025-12-25")
        assert close.strftime("%H:%M") == "16:00"


class TestFilterToSessions:
    @staticmethod
    def _session(date, start="09:30", end="15:55", freq="5min"):
        idx = pd.date_range(f"{date} {start}", f"{date} {end}", freq=freq, tz=ET)
        return pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 100},
            index=idx,
        )

    def test_half_day_tail_is_dropped(self):
        df = self._session("2025-11-28")
        assert len(df) == 78

        out = filter_to_sessions(df)

        assert len(out) == 42
        assert out.index[-1].strftime("%H:%M") == "12:55"
        assert out.index[0].strftime("%H:%M") == "09:30"

    def test_full_day_is_untouched(self):
        df = self._session("2025-11-26")
        assert len(filter_to_sessions(df)) == len(df)

    def test_no_bar_survives_at_or_after_the_close(self):
        for date in HALF_DAYS:
            out = filter_to_sessions(self._session(date))
            close = get_session_close(date)
            assert (out.index < close).all(), f"{date} kept a bar at/after close"

    def test_holiday_bars_are_dropped(self):
        df = self._session("2025-12-25")
        assert filter_to_sessions(df).empty

    def test_multi_day_frame_trims_only_the_half_day(self):
        full = self._session("2025-11-26")
        half = self._session("2025-11-28")
        combined = pd.concat([full, half]).sort_index()

        out = filter_to_sessions(combined)

        kept_full = out[out.index.date == pd.Timestamp("2025-11-26").date()]
        kept_half = out[out.index.date == pd.Timestamp("2025-11-28").date()]
        assert len(kept_full) == len(full)
        assert len(kept_half) == 42

    def test_empty_frame_is_a_noop(self):
        assert filter_to_sessions(pd.DataFrame()).empty

    def test_non_datetime_index_is_a_noop(self):
        df = pd.DataFrame({"a": [1, 2]}, index=[0, 1])
        assert len(filter_to_sessions(df)) == 2


from datetime import date as _date

from src.utils.market_calendar import nyse_dte, nyse_sessions


class TestNyseSessions:
    @pytest.mark.parametrize(
        "day",
        [
            "2026-03-31",
            "2026-04-30",
            "2024-12-31",
            "2025-12-31",
            "2026-06-30",
            "2026-07-31",
            "2020-11-30",
            "2024-10-31",
        ],
    )
    def test_month_end_sessions_are_sessions(self, day):
        d = _date.fromisoformat(day)
        assert nyse_sessions(d, d) == [d]

    @pytest.mark.parametrize(
        "day", ["2026-04-03", "2025-01-09", "2021-12-24", "2026-03-28"]
    )
    def test_closures_and_weekends_are_not_sessions(self, day):
        d = _date.fromisoformat(day)
        assert nyse_sessions(d, d) == []

    def test_accepts_iso_strings_and_is_inclusive(self):
        assert nyse_sessions("2026-03-30", "2026-04-02") == [
            _date(2026, 3, 30),
            _date(2026, 3, 31),
            _date(2026, 4, 1),
            _date(2026, 4, 2),
        ]

    def test_dte_across_a_month_end_counts_the_month_end_session(self):

        assert nyse_dte(_date(2026, 4, 2), _date(2026, 3, 30)) == 3

        assert nyse_dte(_date(2026, 4, 6), _date(2026, 4, 2)) == 1

    def test_dte_is_none_off_calendar(self):
        assert nyse_dte(_date(2026, 4, 3), _date(2026, 3, 30)) is None

    def test_known_sessions(self):
        assert nyse_sessions("2024-07-03", "2024-07-05") == [
            _date(2024, 7, 3),
            _date(2024, 7, 5),
        ]

    def test_matches_pandas_market_calendars_xnys(self):
        mcal = pytest.importorskip("pandas_market_calendars")
        sched = mcal.get_calendar("XNYS").schedule("2015-01-01", "2030-12-31")
        assert nyse_sessions("2015-01-01", "2030-12-31") == [
            d.date() for d in sched.index
        ]

    def test_out_of_coverage_raises(self):
        with pytest.raises(ValueError):
            nyse_sessions("2010-01-01", "2010-12-31")


def test_an_unusable_calendar_package_is_an_error(monkeypatch):
    import sys

    from src.utils import market_calendar

    monkeypatch.setitem(sys.modules, "pandas_market_calendars", None)
    market_calendar._calendar.cache_clear()
    market_calendar._schedule.cache_clear()
    try:
        with pytest.raises(ImportError, match="pandas-market-calendars"):
            get_session_close("2025-11-28")
    finally:
        market_calendar._calendar.cache_clear()
