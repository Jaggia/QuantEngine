"""Regression tests for NBO no-lookback guard, overshoot/floor, min_hold_minutes,
and boot-time ConfigSchema validation.
"""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from pydantic import ValidationError

from src.backtest.engine import BacktestEngine
from src.options.position import Position
from src.utils.config_utils import validate_config
from tests.conftest import MockStrategy


def _make_bars(
    n: int = 8, base_price: float = 400.0, start: str = "2025-01-02 09:30"
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="5min", tz="America/New_York")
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


def _opts_config(
    *,
    tp: float = 17.0,
    sl: float = 12.0,
    eod_close: bool = False,
    opp_signal: bool = False,
    intrabar_1min: bool = True,
    fill_model: str = "instant",
    sl_overshoot_pct: float = 0.0,
    trailing_stop: bool = False,
    min_hold_minutes: float = 0.0,
    max_option_staleness_minutes: int = 5,
) -> dict:
    return {
        "strategy": {
            "trade_mode": "options",
            "initial_capital": 100_000,
            "underlying": "SYNTH",
        },
        "exits": {
            "profit_target_pct": tp,
            "stop_loss_pct": sl,
            "eod_close": eod_close,
            "opposite_signal": opp_signal,
            "trailing_stop": trailing_stop,
            "min_hold_minutes": min_hold_minutes,
        },
        "position": {
            "sizing_mode": "fixed",
            "contracts_per_trade": 1,
            "max_concurrent_positions": 1,
        },
        "costs": {
            "commission_per_contract": 0.0,
            "commission_min_per_order": 0.0,
            "slippage_per_contract": 0.0,
            "slippage_sl_overshoot_pct": sl_overshoot_pct,
        },
        "backtest": {
            "intrabar_1min": intrabar_1min,
            "fill_model": fill_model,
        },
        "options": {"target_dte": 14, "strike_selection": "ATM", "sigma": 0.25},
        "data": {"max_option_staleness_minutes": max_option_staleness_minutes},
    }


def _make_option_pos(entry_price: float = 5.0, direction: int = 1) -> Position:
    entry_ts = pd.Timestamp("2025-01-02 09:40:00", tz="America/New_York")
    expiry = pd.Timestamp("2025-01-16 16:00:00", tz="America/New_York").to_pydatetime()
    return Position(
        direction=direction,
        entry_price=entry_price,
        entry_time=entry_ts.to_pydatetime(),
        contracts=1,
        trade_mode="options",
        option_type="C" if direction == 1 else "P",
        strike=400.0,
        expiry=expiry,
        raw_symbol="SYNTH 250116C00400000",
        current_price=entry_price,
        high_water=entry_price,
    )


def _make_option_df(
    rows: list[tuple[str, float, float, float, float]],
) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(ts, tz="America/New_York") for ts, *_ in rows])
    return pd.DataFrame(
        [{"open": o, "high": h, "low": l, "close": c} for _, o, h, l, c in rows],
        index=idx,
    )


def _run_options_engine(
    df: pd.DataFrame,
    config: dict,
    signals: pd.Series,
    option_df: pd.DataFrame,
    entry_price: float = 5.0,
):
    mock_loader = MagicMock()
    mock_loader.load_option_bars.return_value = option_df

    def _build_pos(sig, *a, **kw):
        return _make_option_pos(entry_price=entry_price, direction=sig)

    strategy = MockStrategy(df, signals)
    with patch(
        "src.backtest.trade_logic.build_option_position", side_effect=_build_pos
    ):
        engine = BacktestEngine(
            config=config, equity_data=df, strategy=strategy, options_loader=mock_loader
        )
        portfolio = engine.run()
    return engine, portfolio


class TestNboLookbackAndOvershoot:
    def test_nbo_missing_next_bar_does_not_look_behind_trigger(self):
        df = _make_bars(5)  # 09:30, 09:35, 09:40, 09:45, 09:50
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1  # fills at 09:40

        # Entry at 5.00, 12% SL -> trigger level 4.40.
        # Bar 09:46 triggers SL at 4.40; NO 09:47 bar exists.
        # With allow_lookback=False, NBO must fall back to the trigger fill (4.40),
        # never looking backward to the latest preceding close (4.30 / 4.95).
        option_df = _make_option_df(
            [
                ("2025-01-02 09:40", 5.00, 5.05, 4.95, 5.00),
                ("2025-01-02 09:45", 4.95, 5.00, 4.90, 4.95),
                ("2025-01-02 09:46", 4.80, 4.80, 4.20, 4.30),
            ]
        )

        _, portfolio = _run_options_engine(
            df,
            _opts_config(
                tp=200.0,
                sl=12.0,
                intrabar_1min=True,
                fill_model="next_1min_open",
            ),
            signals,
            option_df,
            entry_price=5.00,
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"
        assert trade["exit_price"] == pytest.approx(4.40)

    def test_nbo_applies_sl_overshoot_and_penny_floor(self):
        df = _make_bars(5)
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1  # fills at 09:40

        # Entry at 5.00, SL at 4.40. 09:46 breaches SL; 09:47 opens at 0.01 ->
        # overshoot must still respect the $0.01 floor.
        option_df = _make_option_df(
            [
                ("2025-01-02 09:40", 5.00, 5.05, 4.95, 5.00),
                ("2025-01-02 09:45", 4.95, 5.00, 4.90, 4.95),
                ("2025-01-02 09:46", 4.80, 4.80, 4.20, 4.30),
                ("2025-01-02 09:47", 0.01, 0.02, 0.01, 0.01),
            ]
        )

        _, portfolio = _run_options_engine(
            df,
            _opts_config(
                tp=200.0,
                sl=12.0,
                intrabar_1min=True,
                fill_model="next_1min_open",
                sl_overshoot_pct=50.0,
            ),
            signals,
            option_df,
            entry_price=5.00,
        )

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_price"] == pytest.approx(0.01)
        assert portfolio.closed_trades[0]["exit_time"] == df.index[3] + pd.Timedelta(minutes=2)

    @pytest.mark.parametrize("quote_after_horizon", [1.5, 9.0])
    @pytest.mark.parametrize("missing", [(), (2,), (0, 2)])
    def test_nbo_fill_never_reads_past_the_last_bar(self, quote_after_horizon, missing):
        # Last bar 09:45 covers through 09:49, also when earlier bars are missing.
        df = _make_bars(4)
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1  # fills at 09:40
        if missing:
            df = df.drop(df.index[list(missing)])
            signals = signals.reindex(df.index)

        # The stop triggers in the final covered minute; 09:50 is outside the data.
        option_df = _make_option_df(
            [
                ("2025-01-02 09:40", 5.00, 5.05, 4.95, 5.00),
                ("2025-01-02 09:45", 4.95, 5.00, 4.90, 4.95),
                ("2025-01-02 09:49", 4.80, 4.80, 4.20, 4.30),
                ("2025-01-02 09:50", *[quote_after_horizon] * 4),
            ]
        )
        _, portfolio = _run_options_engine(
            df,
            _opts_config(tp=200.0, sl=12.0, intrabar_1min=True, fill_model="next_1min_open"),
            signals, option_df, entry_price=5.00,
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"
        assert trade["exit_time"] == pd.Timestamp("2025-01-02 09:49", tz="America/New_York")
        assert trade["exit_price"] == pytest.approx(4.40)

    def test_nbo_missing_next_minute_does_not_leak_later_quote(self):
        df = _make_bars(5)  # 09:30, 09:35, 09:40, 09:45, 09:50
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1  # fills at 09:40

        # 09:48 breaches 12% SL (4.40). The exact next-minute bar (09:49) is
        # missing, while 09:51 exists at a much different open (3.10).
        # With exact_timestamp=True, NBO must NOT pull the 09:51 quote.
        option_df = _make_option_df(
            [
                ("2025-01-02 09:40", 5.00, 5.05, 4.95, 5.00),
                ("2025-01-02 09:48", 4.80, 4.80, 4.20, 4.30),
                ("2025-01-02 09:51", 3.10, 3.20, 3.00, 3.15),
            ]
        )

        _, portfolio = _run_options_engine(
            df,
            _opts_config(
                tp=200.0,
                sl=12.0,
                intrabar_1min=True,
                fill_model="next_1min_open",
            ),
            signals,
            option_df,
            entry_price=5.00,
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"
        assert trade["exit_price"] == pytest.approx(4.40)

    def test_omitted_intrabar_1min_defaults_to_true_matching_schema(self):
        df = _make_bars(5)  # 09:30, 09:35, 09:40, 09:45, 09:50
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1  # fills at 09:40

        # Peak at 6.00 (+20% activates trailing stop), then drops to 5.60
        # breaching 5% trailing gap (5.70) inside the 09:45 bar.
        option_df = _make_option_df(
            [
                ("2025-01-02 09:40", 5.00, 5.05, 4.95, 5.00),
                ("2025-01-02 09:45", 5.50, 6.00, 5.50, 5.95),
                ("2025-01-02 09:46", 5.95, 5.95, 5.60, 5.65),
                ("2025-01-02 09:50", 5.40, 5.45, 5.35, 5.40),
            ]
        )

        cfg = _opts_config(tp=200.0, sl=50.0, trailing_stop=True)
        cfg["exits"]["trailing_activate_pct"] = 10.0
        cfg["exits"]["trailing_gap_pct"] = 5.0
        del cfg["backtest"]["intrabar_1min"]  # omit to test runtime/schema default parity

        _, portfolio = _run_options_engine(
            df, cfg, signals, option_df, entry_price=5.00
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "trailing_stop"
        assert trade["exit_price"] == pytest.approx(5.70)

    def test_min_hold_minutes_defers_stop_loss_until_elapsed(self):
        df = _make_bars(6)  # 09:30..09:55
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1  # fills at 09:40

        option_df = _make_option_df(
            [
                ("2025-01-02 09:40", 5.00, 5.00, 3.00, 4.80),  # t=0m: blocked by min_hold
                ("2025-01-02 09:45", 4.80, 4.85, 4.75, 4.80),  # t=5m: no breach
                ("2025-01-02 09:50", 4.70, 4.70, 4.00, 4.20),  # t=10m: allowed
            ]
        )

        _, portfolio = _run_options_engine(
            df,
            _opts_config(
                tp=200.0,
                sl=12.0,
                intrabar_1min=True,
                min_hold_minutes=5.0,
            ),
            signals,
            option_df,
            entry_price=5.00,
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"
        assert pd.Timestamp(trade["exit_time"]) >= pd.Timestamp(
            "2025-01-02 09:50:00", tz="America/New_York"
        )


class TestBootTimeSchemaValidation:
    def test_misspelled_key_rejected_at_boot(self):
        cfg = _opts_config()
        cfg["exits"]["profit_trget_pct"] = 15.0
        with pytest.raises(ValidationError):
            validate_config(cfg)

    def test_negative_profit_target_rejected(self):
        cfg = _opts_config(tp=-5.0)
        with pytest.raises(ValidationError):
            validate_config(cfg)

    def test_negative_commission_rejected(self):
        cfg = _opts_config()
        cfg["costs"]["commission_per_contract"] = -0.10
        with pytest.raises(ValidationError):
            validate_config(cfg)

    def test_excessive_staleness_rejected(self):
        cfg = _opts_config(max_option_staleness_minutes=90)
        with pytest.raises(ValidationError):
            validate_config(cfg)

    def test_invalid_fill_model_rejected(self):
        cfg = _opts_config(fill_model="typo_model")
        with pytest.raises(ValidationError):
            validate_config(cfg)

    def test_nbo_requires_intrabar_1min(self):
        cfg = _opts_config(fill_model="next_1min_open", intrabar_1min=False)
        with pytest.raises(ValidationError):
            validate_config(cfg)

    def test_options_trailing_stop_requires_intrabar_1min(self):
        cfg = _opts_config(trailing_stop=True, intrabar_1min=False)
        with pytest.raises(ValidationError):
            validate_config(cfg)
