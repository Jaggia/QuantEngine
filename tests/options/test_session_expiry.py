from datetime import datetime

import pytest

from src.options.strike_selector import (
    get_session_expiry,
    get_target_expiry,
    is_trading_session,
    select_strike,
)


def _d(y, m, d, hh=10, mm=0):
    return datetime(y, m, d, hh, mm)


class TestIsTradingSession:
    def test_weekday_is_session(self):
        assert is_trading_session(_d(2024, 3, 12))

    def test_weekend_and_holiday_are_not(self):
        assert not is_trading_session(_d(2024, 3, 9))
        assert not is_trading_session(_d(2024, 11, 28))

    def test_special_closure_carter_mourning_day(self):

        assert not is_trading_session(_d(2025, 1, 9))


class TestGetSessionExpiry:
    def test_friday_plus_two_sessions_is_tuesday(self):
        exp = get_session_expiry(_d(2024, 3, 8), 2)
        assert (exp.year, exp.month, exp.day, exp.hour) == (2024, 3, 12, 16)
        assert str(exp.tzinfo) == "America/New_York"

    def test_calendar_rule_on_friday_gives_monday_characterization(self):

        exp = get_target_expiry(_d(2024, 3, 8), 2)
        assert (exp.month, exp.day) == (3, 11)

    def test_skips_thanksgiving(self):
        exp = get_session_expiry(_d(2024, 11, 27), 2)
        assert (exp.month, exp.day) == (12, 2)

    def test_skips_special_closure(self):
        exp = get_session_expiry(_d(2025, 1, 7), 2)
        assert (exp.month, exp.day) == (1, 10)

    def test_zero_sessions_is_today(self):
        exp = get_session_expiry(_d(2024, 3, 12), 0)
        assert (exp.month, exp.day, exp.hour) == (3, 12, 16)
        assert exp == get_target_expiry(_d(2024, 3, 12), 0)

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            get_session_expiry(_d(2024, 3, 12), -1)

    def test_non_session_start_raises(self):
        with pytest.raises(ValueError, match="not a trading session"):
            get_session_expiry(_d(2024, 3, 9), 2)

    def test_session_landing_on_half_day_closes_at_1300(self):
        exp = get_session_expiry(_d(2025, 11, 26), 1)
        assert (exp.month, exp.day, exp.hour) == (11, 28, 13)


class TestSelectStrikeExpiryRule:
    def _cfg(self, rule=None, dte=2):
        opts = {"target_dte": dte, "strike_selection": "1_OTM"}
        if rule is not None:
            opts["expiry_rule"] = rule
        return {"options": opts}

    def test_trading_sessions_rule_builds_two_session_symbol(self):
        c = select_strike(440.2, _d(2024, 3, 8), "C", self._cfg("trading_sessions"))
        assert c["raw_symbol"] == "QQQ   240312C00441000"

    def test_absent_rule_is_legacy_calendar(self):
        c = select_strike(440.2, _d(2024, 3, 8), "C", self._cfg(None))
        assert c["raw_symbol"] == "QQQ   240311C00441000"

    def test_explicit_calendar_days_equals_absent(self):
        a = select_strike(440.2, _d(2024, 3, 8), "P", self._cfg("calendar_days"))
        b = select_strike(440.2, _d(2024, 3, 8), "P", self._cfg(None))
        assert a == b

    def test_unknown_rule_raises(self):
        with pytest.raises(ValueError, match="expiry_rule"):
            select_strike(440.2, _d(2024, 3, 8), "C", self._cfg("sessions-ish"))
