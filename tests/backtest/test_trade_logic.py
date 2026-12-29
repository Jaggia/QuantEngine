from datetime import datetime
from unittest.mock import ANY, patch, MagicMock

import pandas as pd
import pytest

from src.options.position import Position
from src.backtest.trade_logic import (
    BarContext,
    ExitConfig,
    ExitResult,
    check_exit,
    build_entry,
    build_tranche_entries,
    ScaleOutConfig,
    _parse_cutoff_time,
)


def _bar(open=400.0, close=400.0, high=401.0, low=399.0, signal=0, hour=10, minute=0):
    ts = pd.Timestamp(f"2025-01-02 {hour:02d}:{minute:02d}:00", tz="America/New_York")
    return BarContext(
        timestamp=ts,
        open=open,
        close=close,
        high=high,
        low=low,
        signal=signal,
        hour=hour,
        minute=minute,
    )


def _exit_config(tp=17.0, sl=12.0, eod=False, opp=True, overshoot=0.0):
    return ExitConfig(
        profit_target_pct=tp,
        stop_loss_pct=sl,
        eod_close=eod,
        opposite_signal=opp,
        sl_overshoot_pct=overshoot,
    )


def _equity_pos(direction=1, entry=400.0, stop=320.0, limit=480.0):
    return Position(
        direction=direction,
        entry_price=entry,
        entry_time=datetime(2025, 1, 2, 9, 35),
        contracts=10,
        trade_mode="equities",
        stop_price=stop,
        limit_price=limit,
    )


def _option_pos(direction=1, entry=5.0, current=5.0, option_type=None):
    ot = option_type if option_type is not None else ("C" if direction == 1 else "P")
    symbol = f"QQQ250116{ot}00400000"
    return Position(
        direction=direction,
        entry_price=entry,
        entry_time=datetime(2025, 1, 2, 9, 35),
        contracts=1,
        trade_mode="options",
        option_type=ot,
        strike=400.0,
        expiry=pd.Timestamp("2025-01-16", tz="America/New_York").to_pydatetime(),
        raw_symbol=symbol,
        current_price=current,
    )


class TestCheckExitGapAware:
    def test_long_stop_loss_gaps_down_at_open(self):
        pos = _equity_pos(direction=1, stop=320.0)

        bar = _bar(open=310.0, close=315.0, low=305.0, high=325.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("stop_loss", 310.0)

    def test_short_stop_loss_gaps_up_at_open(self):
        pos = _equity_pos(direction=-1, stop=480.0)

        bar = _bar(open=490.0, close=485.0, low=470.0, high=500.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("stop_loss", 490.0)

    def test_long_profit_target_gaps_up_at_open(self):
        pos = _equity_pos(direction=1, limit=480.0)

        bar = _bar(open=490.0, close=485.0, low=470.0, high=500.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("profit_target", 490.0)

    def test_short_profit_target_gaps_down_at_open(self):

        pos = _equity_pos(direction=-1, entry=400.0, limit=320.0, stop=480.0)

        bar = _bar(open=310.0, close=315.0, low=305.0, high=325.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("profit_target", 310.0)


class TestCheckExitEquityStopLoss:
    def test_long_stop_fires_when_low_breaches(self):
        pos = _equity_pos(direction=1, stop=320.0)
        bar = _bar(close=330.0, low=319.0, high=340.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("stop_loss", 320.0)

    def test_short_stop_fires_when_high_breaches(self):
        pos = _equity_pos(direction=-1, entry=400.0, stop=480.0, limit=320.0)
        bar = _bar(close=470.0, high=481.0, low=460.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("stop_loss", 480.0)

    def test_long_stop_does_not_fire_above_stop(self):
        pos = _equity_pos(direction=1, stop=320.0)
        bar = _bar(close=400.0, low=321.0, high=410.0)
        result = check_exit(pos, bar, _exit_config(opp=False))
        assert result is None

    def test_short_stop_does_not_fire_below_stop(self):
        pos = _equity_pos(direction=-1, entry=400.0, stop=480.0, limit=320.0)
        bar = _bar(close=400.0, high=479.0, low=390.0)
        result = check_exit(pos, bar, _exit_config(opp=False))
        assert result is None


class TestCheckExitEquityProfitTarget:
    def test_long_tp_fires_when_high_reaches_limit(self):
        pos = _equity_pos(direction=1, limit=480.0)
        bar = _bar(close=470.0, high=481.0, low=460.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("profit_target", 480.0)

    def test_short_tp_fires_when_low_reaches_limit(self):
        pos = _equity_pos(direction=-1, entry=400.0, stop=480.0, limit=320.0)
        bar = _bar(close=330.0, low=319.0, high=340.0)
        result = check_exit(pos, bar, _exit_config())
        assert result == ExitResult("profit_target", 320.0)


class TestCheckExitEquityPriority:
    def test_stop_beats_limit_on_wide_bar_long(self):
        pos = _equity_pos(direction=1, stop=320.0, limit=480.0)
        bar = _bar(close=400.0, low=319.0, high=481.0)
        result = check_exit(pos, bar, _exit_config())
        assert result.reason == "stop_loss"
        assert result.fill_price == 320.0

    def test_stop_beats_limit_on_wide_bar_short(self):
        pos = _equity_pos(direction=-1, entry=400.0, stop=480.0, limit=320.0)
        bar = _bar(close=400.0, high=481.0, low=319.0)
        result = check_exit(pos, bar, _exit_config())
        assert result.reason == "stop_loss"
        assert result.fill_price == 480.0


class TestCheckExitEquityOppositeSignal:
    def test_opposite_signal_fires(self):
        pos = _equity_pos(direction=1)
        bar = _bar(signal=-1)
        result = check_exit(pos, bar, _exit_config(opp=True))
        assert result.reason == "opposite_signal"
        assert result.fill_price == 400.0

    def test_opposite_signal_disabled(self):
        pos = _equity_pos(direction=1)
        bar = _bar(signal=-1)
        result = check_exit(pos, bar, _exit_config(opp=False))
        assert result is None

    def test_same_direction_signal_no_exit(self):
        pos = _equity_pos(direction=1)
        bar = _bar(signal=1)
        result = check_exit(pos, bar, _exit_config(opp=True))
        assert result is None

    def test_zero_signal_no_exit(self):
        pos = _equity_pos(direction=1)
        bar = _bar(signal=0)
        result = check_exit(pos, bar, _exit_config(opp=True))
        assert result is None


class TestCheckExitEquityEodClose:
    def test_eod_fires_at_1555(self):
        pos = _equity_pos(direction=1)
        bar = _bar(hour=15, minute=55)
        result = check_exit(pos, bar, _exit_config(eod=True, opp=False))
        assert result.reason == "eod_close"
        assert result.fill_price == 400.0

    def test_eod_does_not_fire_before_1555(self):
        pos = _equity_pos(direction=1)
        bar = _bar(hour=15, minute=50)
        result = check_exit(pos, bar, _exit_config(eod=True, opp=False))
        assert result is None

    def test_eod_disabled(self):
        pos = _equity_pos(direction=1)
        bar = _bar(hour=15, minute=55)
        result = check_exit(pos, bar, _exit_config(eod=False, opp=False))
        assert result is None


class TestCheckExitEquityPriceUpdate:
    def test_current_price_updated_to_bar_close(self):
        pos = _equity_pos(direction=1)
        bar = _bar(close=405.0)
        check_exit(pos, bar, _exit_config(opp=False))
        assert pos.current_price == 405.0


class TestCheckExitOptions:
    def test_delegates_to_check_option_exit(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0)
        bar = _bar(close=400.0, signal=0)
        price_fn = MagicMock(return_value=7.5)

        with patch(
            "src.backtest.trade_logic.check_option_exit", return_value="profit_target"
        ):
            result = check_exit(
                pos, bar, _exit_config(tp=200.0, sl=200.0), get_option_price=price_fn
            )

        assert result.reason == "profit_target"
        assert result.fill_price == 7.5

        assert price_fn.call_count == 3

    def test_returns_none_when_no_exit(self):
        pos = _option_pos()
        bar = _bar(close=400.0)
        price_fn = MagicMock(return_value=5.0)

        with patch("src.backtest.trade_logic.check_option_exit", return_value=None):
            result = check_exit(pos, bar, _exit_config(), get_option_price=price_fn)

        assert result is None

    def test_call_intrabar_stop_loss_fires_at_trigger_price(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "low":
                return 2.0
            if kwargs.get("field") == "open":
                return 4.0
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=200.0, sl=50.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "stop_loss"

        assert result.fill_price == pytest.approx(2.5)

    def test_call_intrabar_profit_target_fires_at_option_high(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "high":
                return 8.0
            if kwargs.get("field") == "open":
                return 5.0
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=50.0, sl=200.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "profit_target"

        assert result.fill_price == pytest.approx(7.5)

    def test_put_intrabar_stop_loss_fires_at_trigger_price(self):

        pos = _option_pos(direction=-1, entry=5.0, current=5.0, option_type="P")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "low":
                return 2.0
            if kwargs.get("field") == "open":
                return 4.0
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=200.0, sl=50.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "stop_loss"

        assert result.fill_price == pytest.approx(2.5)

    def test_option_intrabar_stop_does_not_fire_when_low_above_threshold(self):

        pos = _option_pos(direction=-1, entry=5.0, current=5.0, option_type="P")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "low":
                return 4.0
            if kwargs.get("field") == "high":
                return 6.0
            return 5.0

        with patch("src.backtest.trade_logic.check_option_exit", return_value=None):
            result = check_exit(
                pos, bar, _exit_config(tp=200.0, sl=50.0), get_option_price=price_fn
            )

        assert result is None

    def test_put_intrabar_profit_target_fires_at_option_high(self):

        pos = _option_pos(direction=-1, entry=5.0, current=5.0, option_type="P")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "high":
                return 8.0
            if kwargs.get("field") == "open":
                return 5.0
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=50.0, sl=200.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "profit_target"

        assert result.fill_price == pytest.approx(7.5)

    def test_call_pt_gap_through_fills_at_open_price(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "high":
                return 9.0
            if kwargs.get("field") == "open":
                return 8.0
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=50.0, sl=200.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "profit_target"

        assert result.fill_price == pytest.approx(8.0)

    def test_call_pt_normal_fills_at_exact_limit_price(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "high":
                return 8.0
            if kwargs.get("field") == "open":
                return 6.0
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=50.0, sl=200.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "profit_target"
        assert result.fill_price == pytest.approx(7.5)

    def test_call_sl_gap_through_fills_at_open_price(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "low":
                return 1.0
            if kwargs.get("field") == "open":
                return 1.5
            return 5.0

        result = check_exit(
            pos, bar, _exit_config(tp=200.0, sl=50.0), get_option_price=price_fn
        )

        assert result is not None
        assert result.reason == "stop_loss"

        assert result.fill_price == pytest.approx(1.5)

    def test_call_sl_with_overshoot_applied_on_trigger(self):

        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "low":
                return 1.0
            if kwargs.get("field") == "open":
                return 4.0
            return 5.0

        result = check_exit(
            pos,
            bar,
            _exit_config(tp=200.0, sl=50.0, overshoot=10.0),
            get_option_price=price_fn,
        )

        assert result is not None
        assert result.reason == "stop_loss"

        assert result.fill_price == pytest.approx(2.25)

    def test_call_sl_overshoot_floored_at_one_cent(self):

        pos = _option_pos(direction=1, entry=0.10, current=0.10, option_type="C")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "low":
                return 0.001
            if kwargs.get("field") == "open":
                return 0.05
            return 0.10

        result = check_exit(
            pos,
            bar,
            _exit_config(tp=200.0, sl=90.0, overshoot=99.0),
            get_option_price=price_fn,
        )

        assert result is not None
        assert result.reason == "stop_loss"

        assert result.fill_price == pytest.approx(0.01)

    def test_option_intrabar_target_does_not_fire_when_high_below_threshold(self):

        pos = _option_pos(direction=-1, entry=5.0, current=5.0, option_type="P")
        bar = _bar(close=400.0, high=401.0, low=399.0)

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            if kwargs.get("field") == "high":
                return 6.0
            if kwargs.get("field") == "low":
                return 4.0
            return 5.0

        with patch("src.backtest.trade_logic.check_option_exit", return_value=None):
            result = check_exit(
                pos, bar, _exit_config(tp=50.0, sl=200.0), get_option_price=price_fn
            )

        assert result is None


class TestCheckExitOptionsPriceUpdate:
    def test_current_price_set_by_get_option_price(self):
        pos = _option_pos(current=5.0)
        bar = _bar(close=400.0)
        price_fn = MagicMock(return_value=8.0)

        with patch("src.backtest.trade_logic.check_option_exit", return_value=None):
            check_exit(pos, bar, _exit_config(), get_option_price=price_fn)

        assert pos.current_price == 8.0


class TestCheckExitReturnsNone:
    def test_no_conditions_met(self):
        pos = _equity_pos(direction=1, stop=320.0, limit=480.0)
        bar = _bar(close=400.0, high=410.0, low=390.0, signal=0)
        result = check_exit(pos, bar, _exit_config(opp=False, eod=False))
        assert result is None


class TestBuildEntryEquities:
    def test_long_entry_stop_limit_math(self):
        bar = _bar(close=400.0)
        ec = _exit_config(tp=17.0, sl=12.0)
        pos = build_entry(1, bar, 10, "equities", {}, ec)

        assert pos is not None
        assert pos.direction == 1
        assert pos.entry_price == 400.0
        assert pos.stop_price == pytest.approx(352.0)
        assert pos.limit_price == pytest.approx(468.0)
        assert pos.contracts == 10
        assert pos.trade_mode == "equities"

    def test_short_entry_stop_limit_math(self):
        bar = _bar(close=400.0)
        ec = _exit_config(tp=17.0, sl=12.0)
        pos = build_entry(-1, bar, 10, "equities", {}, ec)

        assert pos.direction == -1
        assert pos.stop_price == pytest.approx(448.0)
        assert pos.limit_price == pytest.approx(332.0)

    def test_signal_zero_returns_none(self):
        bar = _bar(close=400.0)
        pos = build_entry(0, bar, 10, "equities", {}, _exit_config())
        assert pos is None


class TestBuildEntryOptions:
    def test_delegates_to_build_option_position(self):
        bar = _bar(close=400.0)
        ec = _exit_config()
        price_fn = MagicMock(return_value=5.0)
        config = {
            "options": {"sigma": 0.25, "target_dte": 14, "strike_selection": "ATM"}
        }

        with patch("src.backtest.trade_logic.build_option_position") as mock_bop:
            mock_bop.return_value = _option_pos()
            pos = build_entry(
                1, bar, 1, "options", config, ec, get_option_price=price_fn
            )

        assert pos is not None
        mock_bop.assert_called_once_with(
            1,
            400.0,
            pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York"),
            1,
            config,
            get_price_fn=ANY,
        )
        assert pos.direction == 1
        assert pos.entry_price == 5.0


class TestBuildEntryUnknownMode:
    def test_unknown_mode_returns_none(self):
        bar = _bar(close=400.0)
        pos = build_entry(1, bar, 10, "unknown", {}, _exit_config())
        assert pos is None


class TestConfigurableEodCutoff:
    def test_eod_fires_at_cutoff_time(self):
        pos = _equity_pos(direction=1)
        bar = _bar(hour=15, minute=56)
        cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=True,
            opposite_signal=False,
            eod_cutoff_time="15:56",
        )
        result = check_exit(pos, bar, cfg)
        assert result is not None
        assert result.reason == "eod_close"

    def test_eod_does_not_fire_before_cutoff_time(self):
        pos = _equity_pos(direction=1)
        bar = _bar(hour=15, minute=54)
        cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=True,
            opposite_signal=False,
            eod_cutoff_time="15:55",
        )
        result = check_exit(pos, bar, cfg)
        assert result is None

    def test_eod_fires_at_exactly_cutoff(self):
        pos = _equity_pos(direction=1)
        bar = _bar(hour=15, minute=55)
        cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=True,
            opposite_signal=False,
            eod_cutoff_time="15:55",
        )
        result = check_exit(pos, bar, cfg)
        assert result is not None
        assert result.reason == "eod_close"

    def test_eod_cutoff_default_is_1555(self):
        cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=True,
            opposite_signal=False,
        )
        assert cfg.eod_cutoff_time == "15:55"

    def test_custom_cutoff_earlier_than_default(self):
        pos_fires = _equity_pos(direction=1)
        bar_fires = _bar(hour=15, minute=45)
        cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=True,
            opposite_signal=False,
            eod_cutoff_time="15:45",
        )
        assert check_exit(pos_fires, bar_fires, cfg).reason == "eod_close"

        pos_no_fire = _equity_pos(direction=1)
        bar_no_fire = _bar(hour=15, minute=44)
        result = check_exit(pos_no_fire, bar_no_fire, cfg)
        assert result is None


class TestBarContextExitConfig:
    def test_bar_context_frozen(self):
        bar = _bar()
        with pytest.raises(AttributeError):
            bar.close = 999.0

    def test_exit_config_frozen(self):
        ec = _exit_config()
        with pytest.raises(AttributeError):
            ec.profit_target_pct = 999.0

    def test_exit_result_frozen(self):
        er = ExitResult("stop_loss", 320.0)
        with pytest.raises(AttributeError):
            er.reason = "other"

    def test_exit_result_equality(self):
        a = ExitResult("stop_loss", 320.0)
        b = ExitResult("stop_loss", 320.0)
        assert a == b

    def test_bar_context_fields(self):
        bar = _bar()
        assert bar.open == 400.0
        assert bar.signal == 0

    def test_stock_atr_trailing_uses_bar_atr(self):
        pos = _option_pos(direction=1, entry=5.0)
        pos.stock_high_water = 405.0

        bar = BarContext(
            timestamp=pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York"),
            open=400.0,
            close=400.0,
            high=405.0,
            low=400.0,
            signal=0,
            hour=10,
            minute=0,
            atr=2.0,
        )

        cfg = ExitConfig(
            profit_target_pct=999.0,
            stop_loss_pct=999.0,
            eod_close=False,
            opposite_signal=False,
            use_stock_atr_trailing=True,
            atr_multiplier=3.0,
        )

        get_opt_price = lambda *args, **kwargs: 5.0
        result = check_exit(pos, bar, cfg, get_option_price=get_opt_price)
        assert result is None


class TestParseCutoffTime:
    @pytest.mark.parametrize(
        "valid,expected_h,expected_m",
        [
            ("15:55", 15, 55),
            ("09:30", 9, 30),
            ("00:00", 0, 0),
            ("23:59", 23, 59),
        ],
    )
    def test_valid_cutoff_strings(self, valid, expected_h, expected_m):
        h, m = _parse_cutoff_time(valid)
        assert h == expected_h
        assert m == expected_m

    @pytest.mark.parametrize(
        "bad",
        [
            "25:00",
            "12:60",
            "abc",
            "15",
            "",
            "15:55:00",
        ],
    )
    def test_invalid_cutoff_raises_value_error(self, bad):
        with pytest.raises(ValueError, match="Invalid cutoff_time"):
            _parse_cutoff_time(bad)


class TestPriceStaleRecovery:
    def test_stale_price_resets_on_valid_data(self):
        pos = _option_pos(entry=5.0)
        bar = _bar()
        config = _exit_config()

        check_exit(pos, bar, config, get_option_price=lambda *a, **k: None)
        assert pos.price_is_stale is True

        check_exit(pos, bar, config, get_option_price=lambda *a, **k: 6.0)
        assert pos.price_is_stale is False
        assert pos.current_price == 6.0


class TestProfitTargetRequiresBid:
    @staticmethod
    def _cfg(half_spread_pct, tp=50.0):
        return ExitConfig(
            profit_target_pct=tp,
            stop_loss_pct=200.0,
            eod_close=False,
            opposite_signal=False,
            half_spread_pct=half_spread_pct,
        )

    @staticmethod
    def _price_fn(high, open_=5.0, close=5.0):
        def fn(sym, und, strike, ot, dte, ts, **kwargs):
            field = kwargs.get("field")
            if field == "high":
                return high
            if field == "open":
                return open_
            if field == "low":
                return 4.9
            return close

        return fn

    def test_ask_side_touch_of_the_limit_no_longer_fills(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos, _bar(), self._cfg(0.87), get_option_price=self._price_fn(high=7.5)
        )

        assert result is None, (
            f"booked a {result.reason} fill on an ask-side touch" if result else ""
        )

    def test_the_same_touch_fills_when_no_spread_is_configured(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos, _bar(), self._cfg(0.0), get_option_price=self._price_fn(high=7.5)
        )

        assert result is not None
        assert result.reason == "profit_target"
        assert result.fill_price == pytest.approx(7.5)

    def test_a_high_far_enough_through_still_fills_at_the_limit(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos, _bar(), self._cfg(0.87), get_option_price=self._price_fn(high=8.0)
        )

        assert result is not None
        assert result.reason == "profit_target"

        assert result.fill_price == pytest.approx(7.5)

    def test_gap_through_fills_at_the_open_bid_not_the_open_print(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos,
            _bar(),
            self._cfg(0.87),
            get_option_price=self._price_fn(high=9.0, open_=8.0),
        )

        assert result is not None
        assert result.reason == "profit_target"
        assert result.fill_price == pytest.approx(8.0 * (1 - 0.0087))
        assert result.fill_price < 8.0

    def test_close_based_target_fills_at_implied_bid_not_raw_mark(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos,
            _bar(),
            self._cfg(0.87),
            get_option_price=self._price_fn(high=None, close=7.6),
        )

        assert result is not None
        assert result.reason == "profit_target"
        assert result.fill_price == pytest.approx(7.6 * (1 - 0.0087))
        assert 7.5 < result.fill_price < 7.6

    def test_close_whose_bid_misses_the_target_does_not_exit(self):
        """The mark is at the 50% target, the price a seller gets is not."""
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos,
            _bar(),
            self._cfg(0.87),
            get_option_price=self._price_fn(high=7.55, close=7.5),
        )

        assert result is None

    def test_close_based_target_unadjusted_when_no_spread_configured(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")

        result = check_exit(
            pos,
            _bar(),
            self._cfg(0.0),
            get_option_price=self._price_fn(high=7.55, close=7.5),
        )

        assert result is not None
        assert result.reason == "profit_target"
        assert result.fill_price == pytest.approx(7.5)

    def test_stop_loss_side_is_unchanged(self):
        pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
        cfg = ExitConfig(
            profit_target_pct=200.0,
            stop_loss_pct=50.0,
            eod_close=False,
            opposite_signal=False,
            half_spread_pct=0.87,
        )

        def price_fn(sym, und, strike, ot, dte, ts, **kwargs):
            field = kwargs.get("field")
            if field == "low":
                return 2.0
            if field == "open":
                return 4.0
            return 5.0

        result = check_exit(pos, _bar(), cfg, get_option_price=price_fn)

        assert result.reason == "stop_loss"
        assert result.fill_price == pytest.approx(2.5)

    def test_half_spread_defaults_to_zero(self):
        cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
        )
        assert cfg.half_spread_pct == 0.0


class TestProfitTargetSpreadNotDoubleCharged:
    @staticmethod
    def _portfolio():
        from src.backtest.portfolio import Portfolio

        return Portfolio(
            initial_cash=1_000_000,
            config={
                "costs": {
                    "commission_per_contract": 0.0,
                    "commission_min_per_order": 0.0,
                    "slippage_per_contract": 0.0,
                    "slippage_pct_of_premium": 0.87,
                }
            },
        )

    def test_profit_target_exit_does_not_pay_the_premium_spread(self):
        p = self._portfolio()
        assert p._transaction_cost(
            1.20, 1, "options", charge_premium_spread=False
        ) == pytest.approx(0.0)

    def test_every_other_exit_does_pay_it(self):
        p = self._portfolio()
        cost = p._transaction_cost(1.20, 1, "options")
        assert cost == pytest.approx(1.20 * 100 * 0.0087)

    def test_close_position_exempts_a_profit_target_exit(self):
        from src.backtest.portfolio import Portfolio

        def _run(reason):
            pf = Portfolio(
                initial_cash=1_000_000,
                config={
                    "costs": {
                        "commission_per_contract": 0.0,
                        "commission_min_per_order": 0.0,
                        "slippage_per_contract": 0.0,
                        "slippage_pct_of_premium": 0.87,
                    }
                },
            )
            pos = _option_pos(direction=1, entry=5.0, current=5.0, option_type="C")
            pf.open_position(pos)
            pf.close_position(
                pos,
                exit_price=7.5,
                exit_time=datetime(2025, 1, 2, 12, 0),
                reason=reason,
            )
            return pf.closed_trades[0]["pnl"]

        tp_pnl = _run("profit_target")
        sl_pnl = _run("stop_loss")

        assert tp_pnl > sl_pnl

        assert tp_pnl - sl_pnl == pytest.approx(7.5 * 100 * 0.0087, abs=0.01)

    def test_flat_per_contract_is_still_charged_on_a_profit_target(self):
        from src.backtest.portfolio import Portfolio

        p = Portfolio(
            initial_cash=1_000_000,
            config={
                "costs": {
                    "commission_per_contract": 0.0,
                    "commission_min_per_order": 0.0,
                    "slippage_per_contract": 0.10,
                    "slippage_pct_of_premium": 0.87,
                }
            },
        )
        assert p._transaction_cost(
            1.20, 2, "options", charge_premium_spread=False
        ) == pytest.approx(0.20)


class TestBuildTrancheEntries:
    CFG = {"options": {"strike_selection": "1_OTM", "target_dte": 0, "sigma": 0.25}}

    def test_disabled_scale_out_returns_one_standard_position(self):
        exit_cfg = _exit_config()
        tranches = build_tranche_entries(
            -1,
            _bar(close=400.0),
            total_contracts=2,
            trade_mode="options",
            config=self.CFG,
            exit_config=exit_cfg,
            get_option_price=lambda *a, **k: 5.0,
        )
        assert len(tranches) == 1
        assert tranches[0].contracts == 2
        assert tranches[0].leg_id is None

    def test_single_contract_is_never_split(self):
        exit_cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=ScaleOutConfig(enabled=True, tp_step_pct=4.0),
        )
        tranches = build_tranche_entries(
            1,
            _bar(close=400.0),
            total_contracts=1,
            trade_mode="equities",
            config=self.CFG,
            exit_config=exit_cfg,
        )
        assert len(tranches) == 1
        assert tranches[0].leg_id is None

    def test_ladder_steps_the_profit_target(self):
        exit_cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=ScaleOutConfig(enabled=True, tp_step_pct=4.0, trail_to_be=True),
        )
        tranches = build_tranche_entries(
            1,
            _bar(close=400.0),
            total_contracts=3,
            trade_mode="equities",
            config=self.CFG,
            exit_config=exit_cfg,
        )

        assert [t.leg_id for t in tranches] == ["leg_0", "leg_1", "leg_2"]
        assert all(t.contracts == 1 for t in tranches)

        assert tranches[0].limit_price == pytest.approx(468.0)
        assert tranches[1].limit_price == pytest.approx(484.0)
        assert tranches[2].limit_price == pytest.approx(500.0)

    def test_only_leg_zero_carries_the_ratchet_flag(self):
        exit_cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=ScaleOutConfig(enabled=True, tp_step_pct=4.0, trail_to_be=True),
        )
        tranches = build_tranche_entries(
            1,
            _bar(close=400.0),
            total_contracts=3,
            trade_mode="equities",
            config=self.CFG,
            exit_config=exit_cfg,
        )
        assert [t.trail_to_be for t in tranches] == [True, False, False]

    def test_trail_to_be_false_disables_the_flag_entirely(self):
        exit_cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=ScaleOutConfig(enabled=True, tp_step_pct=4.0, trail_to_be=False),
        )
        tranches = build_tranche_entries(
            1,
            _bar(close=400.0),
            total_contracts=2,
            trade_mode="equities",
            config=self.CFG,
            exit_config=exit_cfg,
        )
        assert [t.trail_to_be for t in tranches] == [False, False]

    def test_tranche_configs_preserve_unrelated_exit_fields(self):
        exit_cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=33.0,
            eod_close=False,
            opposite_signal=False,
            half_spread_pct=0.87,
            zero_dte_cutoff_time="15:12",
            sl_overshoot_pct=4.0,
            scale_out=ScaleOutConfig(enabled=True, tp_step_pct=4.0),
        )
        tranches = build_tranche_entries(
            1,
            _bar(close=400.0),
            total_contracts=2,
            trade_mode="equities",
            config=self.CFG,
            exit_config=exit_cfg,
        )

        assert all(t.stop_price == pytest.approx(268.0) for t in tranches)

    def test_a_tranche_is_never_itself_split(self):
        exit_cfg = ExitConfig(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=ScaleOutConfig(enabled=True, tp_step_pct=4.0),
        )
        tranches = build_tranche_entries(
            1,
            _bar(close=400.0),
            total_contracts=2,
            trade_mode="equities",
            config=self.CFG,
            exit_config=exit_cfg,
        )
        assert len(tranches) == 2


from src.options.exit_rules import check_option_exit
from src.backtest.trade_logic import option_stop_level


class TestOptionStopLevel:
    def test_falls_back_to_percentage_when_unset(self):
        pos = _option_pos(entry=5.0)
        assert pos.stop_price is None
        assert option_stop_level(pos, 50.0) == pytest.approx(2.5)

    def test_honors_ratcheted_stop_price(self):
        pos = _option_pos(entry=5.0)
        pos.stop_price = 5.0
        assert option_stop_level(pos, 50.0) == pytest.approx(5.0)


class TestCheckExitOptionRatchet:
    @staticmethod
    def _price_fn(low, high=5.0, open_=5.05, close=4.9):
        def fn(sym, und, strike, ot, dte, ts, **kwargs):
            return {"low": low, "high": high, "open": open_}.get(
                kwargs.get("field"), close
            )

        return fn

    def test_breakeven_stop_fires_at_breakeven(self):
        pos = _option_pos(entry=5.0)
        pos.stop_price = 5.0
        cfg = ExitConfig(
            profit_target_pct=200.0,
            stop_loss_pct=50.0,
            eod_close=False,
            opposite_signal=False,
        )

        result = check_exit(pos, _bar(), cfg, get_option_price=self._price_fn(low=4.8))
        assert result is not None and result.reason == "stop_loss"
        assert result.fill_price == pytest.approx(5.0)

    def test_without_ratchet_the_same_low_holds(self):
        pos = _option_pos(entry=5.0)
        cfg = ExitConfig(
            profit_target_pct=200.0,
            stop_loss_pct=50.0,
            eod_close=False,
            opposite_signal=False,
        )
        result = check_exit(pos, _bar(), cfg, get_option_price=self._price_fn(low=4.8))
        assert result is None


class TestCheckOptionExitRatchet:
    def _call(self, pos):
        return check_option_exit(
            pos,
            signal=0,
            ts=pd.Timestamp("2025-01-02 10:00", tz="America/New_York"),
            profit_target_pct=200.0,
            stop_loss_pct=50.0,
            eod_close=False,
            opposite_signal_enabled=False,
        )

    def test_breakeven_stop_fires_on_mark_below_entry(self):
        pos = _option_pos(entry=5.0, current=4.9)
        pos.stop_price = 5.0
        assert self._call(pos) == "stop_loss"

    def test_without_ratchet_shallow_drawdown_holds(self):
        pos = _option_pos(entry=5.0, current=4.9)
        assert self._call(pos) is None

    def test_without_ratchet_percentage_stop_still_fires(self):
        pos = _option_pos(entry=5.0, current=2.0)
        assert self._call(pos) == "stop_loss"


def test_five_minute_gap_stop_marks_fill_as_spread_adjusted():
    pos = _option_pos(entry=5.0, current=5.0)
    cfg = ExitConfig(
        profit_target_pct=200.0,
        stop_loss_pct=20.0,
        eod_close=False,
        opposite_signal=False,
        half_spread_pct=1.0,
    )

    def price_fn(_sym, _und, _strike, _ot, _dte, _ts, **kwargs):
        return {
            "close": 5.0,
            "low": 3.5,
            "open": 3.0,
            "high": 5.0,
        }[kwargs.get("field", "close")]

    result = check_exit(pos, _bar(), cfg, get_option_price=price_fn)

    assert result is not None
    assert result.reason == "stop_loss"
    assert result.fill_price == pytest.approx(2.97)
    assert result.already_spread_adjusted is True
