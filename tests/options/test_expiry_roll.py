from datetime import datetime

import pytest

from src.options.strike_selector import get_target_expiry, is_trading_session


def test_good_friday_expiry_skip_forward():

    monday = datetime(2025, 4, 14)
    expiry = get_target_expiry(monday, 4)

    assert expiry.year == 2025
    assert expiry.month == 4
    assert expiry.day == 21
    assert expiry.weekday() == 0
    assert expiry.hour == 16


def test_independence_day_skip_forward():

    monday = datetime(2025, 6, 30)

    expiry = get_target_expiry(monday, 4)

    assert expiry.year == 2025
    assert expiry.month == 7
    assert expiry.day == 7
    assert expiry.weekday() == 0


def test_0dte_holiday_skip():

    good_friday = datetime(2025, 4, 18)
    expiry = get_target_expiry(good_friday, 0)

    assert expiry.year == 2025
    assert expiry.month == 4
    assert expiry.day == 21
    assert expiry.weekday() == 0


@pytest.mark.parametrize("dte", [0, 1])
def test_one_off_closure_is_skipped(dte):
    """The exchange closed on 2025-01-09 for a day of mourning."""
    expiry = get_target_expiry(datetime(2025, 1, 9 - dte), dte)
    assert expiry.strftime("%Y-%m-%d %H:%M") == "2025-01-10 16:00"


def test_0dte_weekend_skip():
    saturday = datetime(2025, 4, 19)
    expiry = get_target_expiry(saturday, 0)

    assert expiry.year == 2025
    assert expiry.month == 4
    assert expiry.day == 21
    assert expiry.weekday() == 0


def test_nonzero_dte_lands_on_daily_expiry():

    monday = datetime(2026, 3, 16)
    expiry = get_target_expiry(monday, 1)
    assert expiry.weekday() == 1
    assert expiry.day == 17


class TestNewYearsObservance:
    @pytest.mark.parametrize("year", [2010, 2021, 2027])
    def test_dec_31_before_a_saturday_new_years_is_a_trading_day(self, year):
        assert datetime(year + 1, 1, 1).weekday() == 5
        assert is_trading_session(datetime(year, 12, 31))

    @pytest.mark.parametrize("year", [2010, 2021, 2027])
    def test_target_expiry_can_land_on_dec_31_before_a_saturday_new_years(self, year):

        expiry = get_target_expiry(datetime(year, 12, 31), 0)
        assert (expiry.year, expiry.month, expiry.day) == (year, 12, 31)

    def test_half_day_expiry_closes_at_1300_not_1600(self):
        expiry = get_target_expiry(datetime(2025, 11, 28), 0)
        assert (expiry.year, expiry.month, expiry.day) == (2025, 11, 28)
        assert expiry.hour == 13

    def test_normal_day_expiry_still_closes_at_1600(self):
        expiry = get_target_expiry(datetime(2025, 11, 26), 0)
        assert expiry.hour == 16

    def test_sunday_new_years_still_observed_on_monday(self):

        assert datetime(2023, 1, 1).weekday() == 6
        assert not is_trading_session(datetime(2023, 1, 1))
        assert not is_trading_session(datetime(2023, 1, 2))
        assert is_trading_session(datetime(2023, 1, 3))
