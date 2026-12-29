import math
import os
from zoneinfo import ZoneInfo

_NY = ZoneInfo("America/New_York")
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tests.conftest import MockStrategy
from src.options.strike_selector import (
    _is_nyse_holiday,
    build_occ_symbol,
    get_target_expiry,
    round_to_strike,
    select_strike,
)
from src.backtest.engine import BacktestEngine
from src.constants import DEFAULT_RISK_FREE_RATE
from src.options.option_pricer import black_scholes_price, implied_vol


# Strike 400 discounted over T=0.1 at the default rate.
PV_400 = 400.0 * math.exp(-DEFAULT_RISK_FREE_RATE * 0.1)


class TestBlackScholesSigmaGuard:
    def test_sigma_zero_call_itm(self):
        price = black_scholes_price(S=410.0, K=400.0, T=0.1, sigma=0.0, option_type="C")
        assert price == pytest.approx(410.0 - PV_400)

    def test_sigma_zero_call_otm(self):
        price = black_scholes_price(S=390.0, K=400.0, T=0.1, sigma=0.0, option_type="C")
        assert price == pytest.approx(0.0)

    def test_sigma_zero_put_itm(self):
        price = black_scholes_price(S=390.0, K=400.0, T=0.1, sigma=0.0, option_type="P")
        assert price == pytest.approx(PV_400 - 390.0)

    def test_sigma_zero_put_otm(self):
        price = black_scholes_price(S=410.0, K=400.0, T=0.1, sigma=0.0, option_type="P")
        assert price == pytest.approx(0.0)

    def test_sigma_negative_call(self):
        price = black_scholes_price(
            S=410.0, K=400.0, T=0.1, sigma=-0.1, option_type="C"
        )
        assert price == pytest.approx(410.0 - PV_400)

    def test_sigma_negative_put(self):
        price = black_scholes_price(
            S=390.0, K=400.0, T=0.1, sigma=-0.1, option_type="P"
        )
        assert price == pytest.approx(PV_400 - 390.0)


class TestImpliedVolBisectionFailure:
    def test_raises_when_market_price_above_bs_range(self):
        with pytest.raises(ValueError, match="implied_vol: market price"):
            implied_vol(
                market_price=500.0,
                S=410.0,
                K=400.0,
                T=0.1,
                option_type="C",
            )

    def test_raises_when_market_price_below_bs_range_but_above_intrinsic(self):
        with pytest.raises(ValueError, match="implied_vol: market price"):
            implied_vol(
                market_price=500.0,
                S=410.0,
                K=400.0,
                T=0.1,
                option_type="C",
                lo=0.01,
                hi=5.0,
            )


class TestImpliedVolDiscountedBounds:
    """The lower bound is the zero-vol European price, not undiscounted intrinsic."""

    def test_deep_itm_put_below_intrinsic(self):
        price = black_scholes_price(80, 100, 1.0, 0.20, r=0.05, option_type="P")
        assert price == pytest.approx(16.982362, abs=1e-6)
        iv = implied_vol(price, 80, 100, 1.0, r=0.05, option_type="P")
        assert iv == pytest.approx(0.20, abs=1e-3)

    @pytest.mark.parametrize(
        "S,K,T,sigma,r,q,right",
        [
            (80, 100, 1.0, 0.35, 0.05, 0.0, "P"),
            (300, 400, 0.5, 0.40, 0.05, 0.01, "P"),
            (120, 100, 1.0, 0.15, 0.01, 0.08, "C"),
            (120, 100, 2.0, 0.25, 0.03, 0.06, "C"),
            (100, 100, 0.25, 0.20, 0.05, 0.02, "C"),
        ],
    )
    def test_round_trip(self, S, K, T, sigma, r, q, right):
        price = black_scholes_price(S, K, T, sigma, r, right, q)
        iv = implied_vol(price, S, K, T, r, right, q)
        assert iv == pytest.approx(sigma, abs=1e-3)

    @pytest.mark.parametrize(
        "S,K,r,q,right",
        [
            (80, 100, 0.05, 0.0, "P"),
            (120, 100, 0.01, 0.08, "C"),
            (120, 100, 0.05, 0.0, "C"),
            (100, 80, 0.05, 0.0, "P"),
        ],
    )
    def test_at_or_below_lower_bound_is_none(self, S, K, r, q, right):
        forward = S * math.exp(-q) - K * math.exp(-r)
        bound = max(forward if right == "C" else -forward, 0.0)
        assert implied_vol(bound, S, K, 1.0, r, right, q) is None
        assert implied_vol(bound - 0.01, S, K, 1.0, r, right, q) is None


class TestImpliedVolAtExpiry:
    def test_returns_none_when_t_is_zero(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="src.options.option_pricer"):
            result = implied_vol(
                market_price=5.0, S=410.0, K=400.0, T=0.0, option_type="C"
            )
        assert result is None

    def test_warning_logged_when_t_is_zero(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="src.options.option_pricer"):
            implied_vol(market_price=5.0, S=410.0, K=400.0, T=0.0, option_type="C")
        assert any("T<=0" in record.message for record in caplog.records)

    def test_returns_none_when_t_is_negative(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="src.options.option_pricer"):
            result = implied_vol(
                market_price=5.0, S=410.0, K=400.0, T=-0.01, option_type="C"
            )
        assert result is None


def _make_bars(n=5, base_price=400.0):
    idx = pd.date_range(
        "2025-01-02 09:30", periods=n, freq="5min", tz="America/New_York"
    )
    return pd.DataFrame(
        {
            "open": base_price,
            "high": base_price * 1.001,
            "low": base_price * 0.999,
            "close": base_price,
            "volume": 1_000_000,
        },
        index=idx,
    )


def _minimal_config():
    return {
        "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
        "exits": {
            "profit_target_pct": 17.0,
            "stop_loss_pct": 12.0,
            "eod_close": False,
            "opposite_signal": False,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
    }


def _make_engine() -> BacktestEngine:
    df = _make_bars()
    signals = pd.Series(0, index=df.index)
    return BacktestEngine(
        config=_minimal_config(), equity_data=df, strategy=MockStrategy(df, signals)
    )


def _make_options_engine(config_overrides: dict | None = None) -> BacktestEngine:
    df = _make_bars()
    signals = pd.Series(0, index=df.index)
    config = {
        "strategy": {"trade_mode": "options", "initial_capital": 100_000},
        "exits": {
            "profit_target_pct": 17.0,
            "stop_loss_pct": 12.0,
            "eod_close": False,
            "opposite_signal": False,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
        "options": {"target_dte": 7, "strike_selection": "ATM", "sigma": 0.18},
        "data": {"options_dir": "data/DataBento/options/QQQ/1min"},
    }
    if config_overrides:
        for key, value in config_overrides.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key] = {**config[key], **value}
            else:
                config[key] = value
    return BacktestEngine(
        config=config, equity_data=df, strategy=MockStrategy(df, signals)
    )


def _options_config(selection: str, target_dte: int = 7) -> dict:
    return {
        "options": {
            "strike_selection": selection,
            "target_dte": target_dte,
            "sigma": 0.18,
        }
    }


class TestBuildOccSymbol:
    def test_call_format(self):
        sym = build_occ_symbol("QQQ", datetime(2026, 2, 21), "C", 451.0)
        assert sym == "QQQ   260221C00451000"

    def test_put_format(self):
        sym = build_occ_symbol("QQQ", datetime(2026, 2, 21), "P", 450.0)
        assert sym == "QQQ   260221P00450000"

    def test_fractional_strike_encoded(self):
        sym = build_occ_symbol("QQQ", datetime(2026, 2, 21), "C", 450.5)
        assert "00450500" in sym

    def test_root_padded_to_six_chars(self):
        sym = build_occ_symbol("QQQ", datetime(2026, 2, 21), "C", 400.0)
        assert sym[:6] == "QQQ   "


class TestRoundToStrike:
    def test_rounds_up(self):
        assert round_to_strike(400.6) == 401.0

    def test_rounds_down(self):
        assert round_to_strike(400.4) == 400.0

    def test_already_on_tick(self):
        assert round_to_strike(400.0) == 400.0

    def test_half_rounds_to_nearest_even(self):
        result = round_to_strike(400.5)
        assert result % 1.0 == 0.0


class TestGetTargetExpiry:
    def test_target_already_friday_stays(self):

        result = get_target_expiry(datetime(2025, 1, 3), 7)
        assert result.weekday() == 4
        assert result == datetime(2025, 1, 10, 16, 0, tzinfo=_NY)

    def test_target_on_wednesday_stays_wednesday(self):

        result = get_target_expiry(datetime(2025, 1, 1), 7)
        assert result.weekday() == 2
        assert result == datetime(2025, 1, 8, 16, 0, tzinfo=_NY)

    def test_good_friday_skips_forward(self):

        result = get_target_expiry(datetime(2025, 4, 11), 7)
        assert result == datetime(2025, 4, 21, 16, 0, tzinfo=_NY)
        assert result.weekday() == 0

    def test_result_is_tz_aware_datetime(self):
        result = get_target_expiry(datetime(2025, 1, 3), 7)
        assert isinstance(result, datetime)
        assert result.tzinfo is not None

    def test_zero_dte_on_wednesday_returns_wednesday(self):

        result = get_target_expiry(datetime(2025, 1, 8), 0)
        assert result == datetime(2025, 1, 8, 16, 0, tzinfo=_NY)
        assert result.weekday() == 2

    def test_zero_dte_on_saturday_advances_to_monday(self):

        result = get_target_expiry(datetime(2025, 1, 4), 0)

        assert result.weekday() not in (5, 6)
        assert result > datetime(2025, 1, 4, 16, 0, tzinfo=_NY)

    def test_zero_dte_on_friday_stays_friday(self):

        result = get_target_expiry(datetime(2025, 1, 3), 0)
        assert result == datetime(2025, 1, 3, 16, 0, tzinfo=_NY)
        assert result.weekday() == 4


class TestSelectStrike:
    def _select(
        self, underlying: float, selection: str, option_type: str = "C"
    ) -> dict:
        config = _options_config(selection)
        return select_strike(
            underlying, datetime(2025, 1, 2, 10, 0), option_type, config
        )

    def test_atm_equals_rounded_price(self):
        result = self._select(400.3, "ATM")
        assert result["strike"] == 400.0

    def test_1_itm_call_one_below_atm(self):
        result = self._select(400.0, "1_ITM", "C")
        assert result["strike"] == 399.0

    def test_1_otm_call_one_above_atm(self):
        result = self._select(400.0, "1_OTM", "C")
        assert result["strike"] == 401.0

    def test_2_itm_call_two_below_atm(self):
        result = self._select(400.0, "2_ITM", "C")
        assert result["strike"] == 398.0

    def test_2_otm_call_two_above_atm(self):
        result = self._select(400.0, "2_OTM", "C")
        assert result["strike"] == 402.0

    def test_result_has_required_keys(self):
        result = self._select(400.0, "ATM")
        assert "strike" in result
        assert "expiry" in result
        assert "raw_symbol" in result

    def test_raw_symbol_is_occ_formatted(self):
        result = self._select(400.0, "ATM", "C")
        assert result["raw_symbol"].startswith("QQQ")
        assert "C" in result["raw_symbol"]

    def test_target_delta_selects_near_atm(self):
        config = {
            "options": {
                "strike_selection": "target_delta",
                "target_dte": 30,
                "target_delta": 0.50,
                "sigma": 0.18,
            }
        }
        result = select_strike(400.0, datetime(2025, 1, 2, 10, 0), "C", config)
        assert abs(result["strike"] - 400.0) <= 3.0

    def test_expiry_is_a_friday_or_thursday(self):
        result = self._select(400.0, "ATM")
        assert result["expiry"].weekday() in (3, 4)

    def test_1_itm_put_one_above_atm(self):
        result = self._select(400.0, "1_ITM", "P")
        assert result["strike"] == 401.0

    def test_1_otm_put_one_below_atm(self):
        result = self._select(400.0, "1_OTM", "P")
        assert result["strike"] == 399.0

    def test_2_itm_put_two_above_atm(self):
        result = self._select(400.0, "2_ITM", "P")
        assert result["strike"] == 402.0

    def test_2_otm_put_two_below_atm(self):
        result = self._select(400.0, "2_OTM", "P")
        assert result["strike"] == 398.0


class TestGetOptionPrice:
    def test_no_raw_symbol_raises(self):
        engine = _make_engine()
        with pytest.raises(RuntimeError, match="no raw_symbol"):
            engine._get_option_price(
                400.0, 400.0, 7 / 365, "C", None, datetime(2025, 1, 2, 10, 0)
            )

    def test_no_options_loader_raises(self):
        engine = _make_engine()
        with pytest.raises(RuntimeError, match="no options loader"):
            engine._get_option_price(
                400.0,
                400.0,
                7 / 365,
                "C",
                "QQQ   250110C00400000",
                datetime(2025, 1, 2, 10, 0),
            )

    def test_empty_market_data_returns_none(self):
        engine = _make_engine()
        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = pd.DataFrame()
        engine._options_loader = mock_loader

        result = engine._get_option_price(
            400.0,
            400.0,
            7 / 365,
            "C",
            "QQQ   250110C00400000",
            datetime(2025, 1, 2, 10, 0),
        )
        assert result is None

    def test_market_data_returns_latest_bar_at_or_before_timestamp(self):
        engine = _make_engine()

        market_df = pd.DataFrame(
            {"close": [7.25, 8.50, 9.50, 10.50]},
            index=pd.to_datetime(
                [
                    "2025-01-02 10:00:00",
                    "2025-01-02 10:02:00",
                    "2025-01-02 10:04:00",
                    "2025-01-02 10:05:00",
                ]
            ).tz_localize("America/New_York"),
        )

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = market_df
        engine._options_loader = mock_loader

        price = engine._get_option_price(
            400.0,
            400.0,
            7 / 365,
            "C",
            "QQQ   250110C00400000",
            pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York"),
        )

        assert price == pytest.approx(9.50)

    def test_cache_only_mode_uses_cached_option_bars_without_api_key(
        self, tmp_path, monkeypatch
    ):
        raw_symbol = "QQQ   250110C00400000"

        cached = pd.DataFrame(
            {"open": [6.75], "high": [6.75], "low": [6.75], "close": [6.75]},
            index=pd.to_datetime(["2025-01-02 10:00:00"]).tz_localize(
                "America/New_York"
            ),
        )

        monkeypatch.setenv("DATABENTO_API_KEY", "dummy-key-for-cache")

        engine = _make_options_engine({"data": {"options_dir": str(tmp_path)}})

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = cached
        engine._options_loader = mock_loader

        price = engine._get_option_price(
            400.0,
            400.0,
            7 / 365,
            "C",
            raw_symbol,
            pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York"),
        )

        assert price == pytest.approx(6.75)

    def test_returns_none_when_no_prior_option_bar_exists(self):
        engine = _make_engine()
        future_only = pd.DataFrame(
            {"open": [9.50], "high": [9.50], "low": [9.50], "close": [9.50]},
            index=pd.to_datetime(["2025-01-02 10:05:00"]).tz_localize(
                "America/New_York"
            ),
        )

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = future_only
        engine._options_loader = mock_loader

        result = engine._get_option_price(
            400.0,
            400.0,
            7 / 365,
            "C",
            "QQQ   250110C00400000",
            pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York"),
        )
        assert result is None

    def test_returns_none_and_warns_when_option_bar_is_stale(self, caplog):
        import logging

        engine = _make_engine()
        stale_df = pd.DataFrame(
            {"close": [7.25]},
            index=pd.to_datetime(["2025-01-02 09:00:00"]).tz_localize(
                "America/New_York"
            ),
        )

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = stale_df
        engine._options_loader = mock_loader

        with caplog.at_level(logging.WARNING, logger="src.backtest.engine"):
            result = engine._get_option_price(
                400.0,
                400.0,
                7 / 365,
                "C",
                "QQQ   250110C00400000",
                pd.Timestamp("2025-01-02 10:02:00", tz="America/New_York"),
            )

        assert result is None, f"Expected None for stale price, got {result}"
        assert any("stale" in r.message.lower() for r in caplog.records), (
            "Expected a WARNING mentioning 'stale' in log records"
        )


class TestNYSEHolidayObservance:
    def test_new_years_saturday_not_observed_friday(self):
        assert _is_nyse_holiday(datetime(2021, 12, 31)) is False

    def test_new_years_sunday_still_observed_monday(self):
        assert _is_nyse_holiday(datetime(2023, 1, 2)) is True

    def test_christmas_observed_friday(self):
        assert _is_nyse_holiday(datetime(2021, 12, 24)) is True

    def test_independence_day_observed_monday(self):
        assert _is_nyse_holiday(datetime(2021, 7, 5)) is True


class TestZeroDteExpiry:
    def test_zero_dte_returns_same_day_on_weekday(self):

        result = get_target_expiry(datetime(2026, 1, 5), 0)
        assert result == datetime(2026, 1, 5, 16, 0, tzinfo=_NY)

    def test_zero_dte_advances_past_weekend(self):

        result = get_target_expiry(datetime(2026, 1, 3), 0)
        assert result == datetime(2026, 1, 5, 16, 0, tzinfo=_NY)

    def test_nonzero_dte_returns_daily_expiry(self):

        result = get_target_expiry(datetime(2026, 1, 5), 7)
        assert result.weekday() == 0
        assert result.day == 12
