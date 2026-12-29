import pandas as pd
import pytest

from src.options.position import Position
from src.backtest.trade_logic import (
    BarContext,
    ExitConfig,
    check_exit,
    build_exit_config,
)


def _bar(ts_str: str, open=400.0, close=400.0, high=401.0, low=399.0, signal=0):
    ts = pd.Timestamp(ts_str, tz="America/New_York")
    return BarContext(
        timestamp=ts,
        open=open,
        close=close,
        high=high,
        low=low,
        signal=signal,
        hour=ts.hour,
        minute=ts.minute,
    )


def test_exit_config_min_hold_minutes_default_and_parsing():

    cfg = ExitConfig(
        profit_target_pct=17.0, stop_loss_pct=12.0, eod_close=True, opposite_signal=True
    )
    assert getattr(cfg, "min_hold_minutes", 0.0) == 0.0

    config_dict = {
        "exits": {
            "profit_target_pct": 16.0,
            "stop_loss_pct": 16.0,
            "min_hold_minutes": 5.0,
        }
    }
    built = build_exit_config(config_dict)
    assert built.min_hold_minutes == 5.0


def test_check_exit_suppresses_stops_and_targets_during_min_hold():

    entry_time = pd.Timestamp("2025-01-02 09:45:00", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=400.0,
        entry_time=entry_time,
        contracts=10,
        trade_mode="equities",
        stop_price=395.0,
        limit_price=410.0,
        entry_bar_index=1,
    )
    cfg = ExitConfig(
        profit_target_pct=2.5,
        stop_loss_pct=1.25,
        eod_close=True,
        opposite_signal=True,
        min_hold_minutes=5.0,
    )

    bar_early = _bar("2025-01-02 09:48:00", open=394.0, low=390.0, close=392.0)
    result = check_exit(pos, bar_early, cfg, bar_index=2)

    assert result is None

    bar_target = _bar("2025-01-02 09:48:30", open=409.0, high=415.0, close=414.0)
    result_target = check_exit(pos, bar_target, cfg, bar_index=2)
    assert result_target is None

    bar_mature = _bar("2025-01-02 09:50:00", open=394.0, low=390.0, close=392.0)
    result_mature = check_exit(pos, bar_mature, cfg, bar_index=3)
    assert result_mature is not None
    assert result_mature.reason == "stop_loss"


def test_check_exit_allows_eod_close_even_during_min_hold():

    entry_time = pd.Timestamp("2025-01-02 15:52:00", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=400.0,
        entry_time=entry_time,
        contracts=10,
        trade_mode="equities",
        stop_price=395.0,
        limit_price=410.0,
        entry_bar_index=100,
    )
    cfg = ExitConfig(
        profit_target_pct=2.5,
        stop_loss_pct=1.25,
        eod_close=True,
        opposite_signal=True,
        eod_cutoff_time="15:55",
        min_hold_minutes=5.0,
    )

    bar_eod = _bar("2025-01-02 15:55:00", open=400.0, low=394.0, close=400.0)
    result = check_exit(pos, bar_eod, cfg, bar_index=101)
    assert result is not None
    assert result.reason == "eod_close"


def test_intrabar_1min_option_respects_min_hold():
    from src.backtest.engine import BacktestEngine

    entry_time = pd.Timestamp("2025-01-02 09:45:00", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=2.00,
        entry_time=entry_time,
        contracts=1,
        trade_mode="options",
        option_type="C",
        strike=400.0,
        expiry=pd.Timestamp("2025-01-02", tz="America/New_York"),
        raw_symbol="QQQ250102C00400000",
        current_price=2.00,
        high_water=2.00,
    )

    cfg = ExitConfig(
        profit_target_pct=17.0,
        stop_loss_pct=25.0,
        eod_close=True,
        opposite_signal=True,
        min_hold_minutes=5.0,
    )

    times = [
        pd.Timestamp("2025-01-02 09:46:00", tz="America/New_York"),
        pd.Timestamp("2025-01-02 09:48:00", tz="America/New_York"),
        pd.Timestamp("2025-01-02 09:50:00", tz="America/New_York"),
    ]
    window = pd.DataFrame(
        {
            "open": [1.90, 1.80, 1.40],
            "high": [2.00, 1.90, 1.50],
            "low": [1.20, 1.10, 1.30],
            "close": [1.80, 1.40, 1.40],
        },
        index=times,
    )

    engine = object.__new__(BacktestEngine)
    res = engine._evaluate_option_exit_intrabar(pos, window, cfg)
    assert res is not None
    result, fill_price, trigger_ts = res

    assert trigger_ts == pd.Timestamp("2025-01-02 09:50:00", tz="America/New_York")
    assert result.reason == "stop_loss"


def test_intrabar_1min_held_bar_accumulates_high_water():
    from src.backtest.engine import BacktestEngine

    entry_time = pd.Timestamp("2025-01-02 09:45:00", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=2.00,
        entry_time=entry_time,
        contracts=1,
        trade_mode="options",
        option_type="C",
        strike=400.0,
        expiry=pd.Timestamp("2025-01-09", tz="America/New_York"),
        raw_symbol="QQQ250109C00400000",
        current_price=2.00,
        high_water=2.00,
    )
    cfg = ExitConfig(
        profit_target_pct=200.0,
        stop_loss_pct=90.0,
        eod_close=True,
        opposite_signal=True,
        min_hold_minutes=5.0,
    )

    times = [
        pd.Timestamp("2025-01-02 09:46:00", tz="America/New_York"),
        pd.Timestamp("2025-01-02 09:48:00", tz="America/New_York"),
    ]
    window = pd.DataFrame(
        {
            "open": [2.00, 2.90],
            "high": [3.00, 2.95],
            "low": [1.95, 2.85],
            "close": [2.90, 2.90],
        },
        index=times,
    )

    engine = object.__new__(BacktestEngine)
    res = engine._evaluate_option_exit_intrabar(pos, window, cfg)
    assert res == (None, None, None)
    assert pos.high_water == 3.00, (
        "held-bar bookkeeping must still raise high_water to the hold-period peak"
    )
    assert pos.current_price == 2.90


def test_intrabar_1min_hold_peak_arms_trailing_exit_after_expiry():
    from src.backtest.engine import BacktestEngine

    entry_time = pd.Timestamp("2025-01-02 09:45:00", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=2.00,
        entry_time=entry_time,
        contracts=1,
        trade_mode="options",
        option_type="C",
        strike=400.0,
        expiry=pd.Timestamp("2025-01-09", tz="America/New_York"),
        raw_symbol="QQQ250109C00400000",
        current_price=2.00,
        high_water=2.00,
    )
    cfg = ExitConfig(
        profit_target_pct=200.0,
        stop_loss_pct=50.0,
        eod_close=True,
        opposite_signal=True,
        min_hold_minutes=5.0,
        trailing_stop=True,
        trailing_activate_pct=20.0,
        trailing_gap_pct=10.0,
    )

    times = [
        pd.Timestamp("2025-01-02 09:46:00", tz="America/New_York"),
        pd.Timestamp("2025-01-02 09:48:00", tz="America/New_York"),
        pd.Timestamp("2025-01-02 09:50:00", tz="America/New_York"),
    ]
    window = pd.DataFrame(
        {
            "open": [2.00, 2.90, 2.75],
            "high": [3.00, 2.95, 2.80],
            "low": [1.95, 2.85, 2.50],
            "close": [2.90, 2.90, 2.55],
        },
        index=times,
    )

    engine = object.__new__(BacktestEngine)
    res = engine._evaluate_option_exit_intrabar(pos, window, cfg)
    assert res is not None
    result, fill_price, trigger_ts = res
    assert trigger_ts == pd.Timestamp("2025-01-02 09:50:00", tz="America/New_York")
    assert result.reason == "trailing_stop"

    assert fill_price == pytest.approx(2.70)


def test_ratcheted_stop_price_breach_during_hold_no_exit():
    entry_time = pd.Timestamp("2025-01-02 09:45:00", tz="America/New_York")

    pos = Position(
        direction=1,
        entry_price=2.00,
        entry_time=entry_time,
        contracts=1,
        trade_mode="options",
        option_type="C",
        strike=400.0,
        expiry=pd.Timestamp("2025-01-09", tz="America/New_York"),
        raw_symbol="QQQ250109C00400000",
        current_price=1.80,
        high_water=2.80,
        stop_price=2.00,
    )
    cfg = ExitConfig(
        profit_target_pct=50.0,
        stop_loss_pct=20.0,
        eod_close=True,
        opposite_signal=False,
        min_hold_minutes=5.0,
    )

    bar_in_hold = BarContext(
        timestamp=pd.Timestamp("2025-01-02 09:47:00", tz="America/New_York"),
        open=1.80,
        close=1.80,
        high=1.85,
        low=1.75,
        signal=0,
        hour=9,
        minute=47,
    )

    pos.current_price = 1.80
    _noop_price = lambda *a, **kw: pos.current_price
    result = check_exit(
        pos, bar_in_hold, cfg, bar_index=2, get_option_price=_noop_price
    )
    assert result is None, (
        f"Expected no exit during hold with ratcheted stop breach, got {result}"
    )

    bar_mature = BarContext(
        timestamp=pd.Timestamp("2025-01-02 09:50:00", tz="America/New_York"),
        open=1.80,
        close=1.80,
        high=1.85,
        low=1.75,
        signal=0,
        hour=9,
        minute=50,
    )
    result_mature = check_exit(
        pos, bar_mature, cfg, bar_index=3, get_option_price=_noop_price
    )
    assert result_mature is not None
    assert result_mature.reason == "stop_loss"


def test_eod_fires_during_hold_with_breached_ratcheted_stop():
    entry_time = pd.Timestamp("2025-01-02 15:52:00", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=2.00,
        entry_time=entry_time,
        contracts=1,
        trade_mode="options",
        option_type="C",
        strike=400.0,
        expiry=pd.Timestamp("2025-01-09", tz="America/New_York"),
        raw_symbol="QQQ250109C00400000",
        current_price=1.80,
        high_water=2.80,
        stop_price=2.00,
    )
    cfg = ExitConfig(
        profit_target_pct=50.0,
        stop_loss_pct=20.0,
        eod_close=True,
        opposite_signal=False,
        eod_cutoff_time="15:55",
        min_hold_minutes=5.0,
    )

    bar_eod = BarContext(
        timestamp=pd.Timestamp("2025-01-02 15:55:00", tz="America/New_York"),
        open=1.80,
        close=1.80,
        high=1.85,
        low=1.75,
        signal=0,
        hour=15,
        minute=55,
    )
    pos.current_price = 1.80
    _noop_price = lambda *a, **kw: pos.current_price
    result = check_exit(pos, bar_eod, cfg, bar_index=101, get_option_price=_noop_price)
    assert result is not None
    assert result.reason == "eod_close"


def test_in_min_hold_helper_true_and_false():
    from src.backtest.trade_logic import in_min_hold

    entry = pd.Timestamp("2025-01-02 09:45:00", tz="America/New_York")

    assert (
        in_min_hold(
            entry, pd.Timestamp("2025-01-02 09:48:00", tz="America/New_York"), 5.0
        )
        is True
    )

    assert (
        in_min_hold(
            entry, pd.Timestamp("2025-01-02 09:50:00", tz="America/New_York"), 5.0
        )
        is False
    )

    assert (
        in_min_hold(
            entry, pd.Timestamp("2025-01-02 09:46:00", tz="America/New_York"), 0.0
        )
        is False
    )

    assert (
        in_min_hold(
            None, pd.Timestamp("2025-01-02 09:46:00", tz="America/New_York"), 5.0
        )
        is False
    )


def test_in_min_hold_tz_tolerance():
    from src.backtest.trade_logic import in_min_hold

    entry_naive = pd.Timestamp("2025-01-02 09:45:00")
    now_aware = pd.Timestamp("2025-01-02 09:47:00", tz="America/New_York")

    result = in_min_hold(entry_naive, now_aware, 5.0)
    assert isinstance(result, bool)


def test_in_min_hold_malformed_entry_time_logs_warning_returns_false(caplog):
    import logging
    from src.backtest.trade_logic import in_min_hold

    with caplog.at_level(logging.WARNING, logger="src.backtest.trade_logic"):
        result = in_min_hold(
            "not-a-timestamp-{{}}",
            pd.Timestamp("2025-01-02 09:47:00", tz="America/New_York"),
            5.0,
        )

    assert result is False
    assert any("in_min_hold" in r.message for r in caplog.records)


def test_check_exit_entry_time_is_approximate_never_in_hold():

    entry_time = pd.Timestamp("2025-01-02 09:48:30", tz="America/New_York")
    pos = Position(
        direction=1,
        entry_price=2.00,
        entry_time=entry_time,
        entry_time_is_approximate=True,
        contracts=1,
        trade_mode="options",
        option_type="C",
        strike=400.0,
        expiry=pd.Timestamp("2025-01-09", tz="America/New_York"),
        raw_symbol="QQQ250109C00400000",
        current_price=1.40,
        high_water=2.00,
    )
    cfg = ExitConfig(
        profit_target_pct=50.0,
        stop_loss_pct=25.0,
        eod_close=False,
        opposite_signal=False,
        min_hold_minutes=5.0,
    )

    bar = BarContext(
        timestamp=pd.Timestamp("2025-01-02 09:49:00", tz="America/New_York"),
        open=1.40,
        close=1.40,
        high=1.45,
        low=1.35,
        signal=0,
        hour=9,
        minute=49,
    )
    pos.current_price = 1.40
    _noop_price = lambda *a, **kw: pos.current_price
    result = check_exit(pos, bar, cfg, bar_index=2, get_option_price=_noop_price)

    assert result is not None
    assert result.reason == "stop_loss"
