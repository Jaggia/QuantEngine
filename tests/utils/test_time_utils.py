import pandas as pd
import pytest

from src.utils.time_utils import get_market_hours_window, parse_hhmm


ET = "America/New_York"


class TestParseHhmm:
    @pytest.mark.parametrize(
        "s,expected",
        [
            ("09:30", (9, 30)),
            ("15:55", (15, 55)),
            ("00:00", (0, 0)),
            ("23:59", (23, 59)),
        ],
    )
    def test_parses_hour_minute(self, s, expected):
        assert parse_hhmm(s) == expected

    def test_tolerates_trailing_seconds(self):
        assert parse_hhmm("15:45:00") == (15, 45)

    def test_raises_on_malformed_input(self):
        with pytest.raises(ValueError):
            parse_hhmm("not-a-time")

    def test_raises_on_too_few_parts(self):
        with pytest.raises(ValueError):
            parse_hhmm("15")


class TestMarketHoursWindow:
    @pytest.mark.parametrize(
        "date,expected_tz",
        [
            ("2026-01-15", "EST"),
            ("2026-06-15", "EDT"),
            ("2026-03-08", "EDT"),
            ("2026-11-01", "EST"),
        ],
    )
    def test_window_is_0930_to_1600_wall_clock(self, date, expected_tz):
        ts = pd.Timestamp(f"{date} 12:00", tz=ET)

        start, end = get_market_hours_window(ts)

        assert (start.hour, start.minute) == (9, 30), (
            f"{date}: session opened at {start.strftime('%H:%M %Z')}"
        )
        assert (end.hour, end.minute) == (16, 0), (
            f"{date}: session closed at {end.strftime('%H:%M %Z')}"
        )
        assert start.strftime("%Z") == expected_tz
        assert start.date() == pd.Timestamp(date).date()

    def test_dst_dates_are_not_shifted_by_an_hour(self):
        start, end = get_market_hours_window(pd.Timestamp("2026-03-08 12:00", tz=ET))
        assert start.strftime("%H:%M") == "09:30"
        assert end.strftime("%H:%M") == "16:00"

        start, end = get_market_hours_window(pd.Timestamp("2026-11-01 12:00", tz=ET))
        assert start.strftime("%H:%M") == "09:30"
        assert end.strftime("%H:%M") == "16:00"

    def test_naive_input_stays_naive(self):
        start, end = get_market_hours_window(pd.Timestamp("2026-03-08 12:00"))
        assert start.tz is None and end.tz is None
        assert start.strftime("%H:%M") == "09:30"
        assert end.strftime("%H:%M") == "16:00"

    def test_custom_open_and_close_times(self):
        start, end = get_market_hours_window(
            pd.Timestamp("2026-03-08 12:00", tz=ET),
            open_time="09:00",
            close_time="13:00",
        )
        assert start.strftime("%H:%M") == "09:00"
        assert end.strftime("%H:%M") == "13:00"

    def test_accepts_a_string(self):
        start, end = get_market_hours_window("2026-06-15 12:00")
        assert start.strftime("%H:%M") == "09:30"
        assert end.strftime("%H:%M") == "16:00"

    def test_window_is_ordered_and_same_day(self):
        for date in ("2026-03-08", "2026-11-01", "2026-07-04"):
            start, end = get_market_hours_window(pd.Timestamp(f"{date} 12:00", tz=ET))
            assert start < end
            assert start.date() == end.date() == pd.Timestamp(date).date()
