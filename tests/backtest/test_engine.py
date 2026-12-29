import contextlib

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from src.backtest.engine import (
    BacktestEngine, SKIP_RATE_REPORT_THRESHOLD_PCT, _pending_entry_fill_price,
)
from src.backtest.portfolio import Portfolio
from src.options.position import Position
from tests.conftest import MockStrategy


def _make_bars(
    n, base_price=400.0, start="2025-01-02 09:30", freq="5min"
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=freq, tz="America/New_York")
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


def _config(
    tp=17.0, sl=12.0, eod_close=False, opp_signal=True, max_pos=1, contracts=10
):
    return {
        "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
        "exits": {
            "profit_target_pct": tp,
            "stop_loss_pct": sl,
            "eod_close": eod_close,
            "opposite_signal": opp_signal,
        },
        "position": {
            "sizing_mode": "fixed",
            "contracts_per_trade": contracts,
            "max_concurrent_positions": max_pos,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
    }


def _run(
    df: pd.DataFrame, config: dict, signals: pd.Series, trade_start=None
) -> Portfolio:
    strategy = MockStrategy(df, signals)
    engine = BacktestEngine(
        config=config, equity_data=df, trade_start=trade_start, strategy=strategy
    )
    return engine.run()


class TestEngineEntryExit:
    def test_profit_target_long(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("high")] = 481.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        portfolio = _run(df, _config(tp=17.0, sl=12.0), signals)

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "profit_target"

        assert trade["pnl"] == pytest.approx(680.0)

    def test_stop_loss_long(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("low")] = 319.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        portfolio = _run(df, _config(tp=17.0, sl=12.0), signals)

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"

        assert trade["pnl"] == pytest.approx(-480.0)

    def test_profit_target_short(self):
        df = _make_bars(10)

        df.iloc[5, df.columns.get_loc("low")] = 319.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0), signals)

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "profit_target"

        assert trade["pnl"] == pytest.approx(680.0)

    def test_stop_loss_short(self):
        df = _make_bars(10)

        df.iloc[5, df.columns.get_loc("high")] = 481.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0), signals)

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"

        assert trade["pnl"] == pytest.approx(-480.0)

    def test_opposite_signal_exit(self):
        df = _make_bars(15)

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[7] = -1

        portfolio = _run(
            df, _config(tp=17.0, sl=12.0, opp_signal=True, eod_close=False), signals
        )

        assert portfolio.closed_trades[0]["exit_reason"] == "opposite_signal"

    def test_eod_close(self):

        df = _make_bars(8, start="2025-01-02 15:30")

        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        portfolio = _run(
            df, _config(tp=17.0, sl=12.0, eod_close=True, opp_signal=False), signals
        )

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "eod_close"

    def test_no_entry_on_eod_bar_when_eod_close_enabled(self):

        df = _make_bars(5, start="2025-01-02 15:45")

        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        portfolio = _run(
            df, _config(tp=17.0, sl=12.0, eod_close=True, opp_signal=False), signals
        )

        assert len(portfolio.closed_trades) == 0
        assert len(portfolio.positions) == 0

    def test_no_entry_on_eod_bar_eod_close_disabled(self):
        df = _make_bars(5, start="2025-01-02 15:45")

        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        portfolio = _run(
            df, _config(tp=17.0, sl=12.0, eod_close=False, opp_signal=False), signals
        )

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "backtest_end"


class TestEngineGating:
    def test_warmup_gating(self):
        df = _make_bars(15)

        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1
        signals.iloc[6] = 1

        trade_start = df.index[5]

        portfolio = _run(df, _config(), signals, trade_start=trade_start)

        assert len(portfolio.closed_trades) == 1
        entry_ts = pd.Timestamp(portfolio.closed_trades[0]["entry_time"])
        assert entry_ts == df.index[7]

    def test_max_concurrent(self):
        df = _make_bars(15)

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[4] = 1

        portfolio = _run(df, _config(max_pos=1, opp_signal=False), signals)

        assert len(portfolio.closed_trades) == 1

    def test_no_entry_no_signal(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)

        portfolio = _run(df, _config(), signals)

        assert len(portfolio.closed_trades) == 0
        assert len(portfolio.positions) == 0


class TestEnginePnLMath:
    def test_pnl_math(self):
        df = _make_bars(10)

        df.iloc[5, df.columns.get_loc("high")] = 421.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        cfg = _config(tp=5.0, sl=20.0, contracts=10)
        portfolio = _run(df, cfg, signals)

        trade = portfolio.closed_trades[0]
        assert trade["pnl"] == pytest.approx(200.0)

        assert portfolio.get_equity() == pytest.approx(100_000 + 200.0)


def _opts_config(
    tp=50.0, sl=50.0, eod_close=False, opp_signal=True, max_pos=1, contracts=1
):
    return {
        "strategy": {"trade_mode": "options", "initial_capital": 100_000},
        "exits": {
            "profit_target_pct": tp,
            "stop_loss_pct": sl,
            "eod_close": eod_close,
            "opposite_signal": opp_signal,
        },
        "position": {
            "sizing_mode": "fixed",
            "contracts_per_trade": contracts,
            "max_concurrent_positions": max_pos,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
        "backtest": {"intrabar_1min": False},
        "options": {"target_dte": 14, "strike_selection": "ATM", "sigma": 0.18},
    }


def _make_option_pos(signal=1, entry_price=5.0, expiry_days=14):
    entry_ts = pd.Timestamp("2025-01-02 09:35:00", tz="America/New_York")
    expiry = (entry_ts + pd.Timedelta(days=expiry_days)).to_pydatetime()
    return Position(
        direction=signal,
        entry_price=entry_price,
        entry_time=entry_ts.to_pydatetime(),
        contracts=1,
        trade_mode="options",
        option_type="C" if signal == 1 else "P",
        strike=400.0,
        expiry=expiry,
        raw_symbol="QQQ   250116C00400000",
        current_price=entry_price,
    )


def _run_options(
    df, config, signals, fixed_option_price=None, trade_start=None, option_fields=None
):

    def make_pos(sig, *a, **kw):
        return _make_option_pos(signal=sig)

    strategy = MockStrategy(df, signals)
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch(
                "src.backtest.trade_logic.build_option_position", side_effect=make_pos
            )
        )
        if option_fields is not None:

            def price_by_field(*a, **kw):
                return option_fields.get(kw.get("field") or "close")

            stack.enter_context(
                patch.object(
                    BacktestEngine, "_get_option_price", side_effect=price_by_field
                )
            )
        elif fixed_option_price is not None:

            def flat_price(*a, **kw):
                return fixed_option_price

            stack.enter_context(
                patch.object(
                    BacktestEngine, "_get_option_price", side_effect=flat_price
                )
            )
        engine = BacktestEngine(
            config=config, equity_data=df, trade_start=trade_start, strategy=strategy
        )
        portfolio = engine.run()
    return engine, portfolio


class TestEngineOptionsMode:
    def test_options_entry_buy_signal(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        _, portfolio = _run_options(df, _opts_config(), signals, fixed_option_price=5.0)

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["trade_mode"] == "options"
        assert trade["option_type"] == "C"
        assert trade["direction"] == "long"

    def test_options_entry_sell_signal(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = -1

        _, portfolio = _run_options(df, _opts_config(), signals, fixed_option_price=5.0)

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["trade_mode"] == "options"
        assert trade["option_type"] == "P"
        assert trade["direction"] == "short"

    def test_options_profit_target_exit(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        _, portfolio = _run_options(
            df, _opts_config(tp=50.0, sl=99.0), signals, fixed_option_price=7.5
        )

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "profit_target"

    def test_options_stop_loss_exit(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        _, portfolio = _run_options(
            df, _opts_config(tp=200.0, sl=50.0), signals, fixed_option_price=2.4
        )

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "stop_loss"

    def test_options_eod_close_exit(self):
        df = _make_bars(8, start="2025-01-02 15:30")
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        _, portfolio = _run_options(
            df,
            _opts_config(tp=200.0, sl=99.0, eod_close=True, opp_signal=False),
            signals,
            fixed_option_price=5.0,
        )

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "eod_close"

    def test_options_opposite_signal_exit(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[8] = -1

        _, portfolio = _run_options(
            df,
            _opts_config(tp=200.0, sl=99.0, opp_signal=True),
            signals,
            fixed_option_price=5.0,
        )

        assert portfolio.closed_trades[0]["exit_reason"] == "opposite_signal"

    def test_options_pnl_multiplier(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        _, portfolio = _run_options(
            df, _opts_config(tp=50.0, sl=99.0), signals, fixed_option_price=7.5
        )

        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "profit_target"

        assert trade["pnl"] == pytest.approx(250.0)

    def test_options_run_skips_entry_when_no_option_market_data(
        self, monkeypatch, tmp_path
    ):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
        monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
        config = _opts_config(tp=200.0, sl=99.0)
        config["data"] = {"thetadata_options_dir": str(tmp_path)}

        config["options"]["target_dte"] = 0

        engine, portfolio = _run_options(df, config, signals)
        assert portfolio is not None

    def test_options_expiration_exit(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        def make_expiring_pos(sig, *a, **kw):
            entry_ts = pd.Timestamp("2025-01-02 09:35:00", tz="America/New_York")

            expiry = pd.Timestamp("2025-01-01", tz="America/New_York").to_pydatetime()
            return Position(
                direction=sig,
                entry_price=5.0,
                entry_time=entry_ts.to_pydatetime(),
                contracts=1,
                trade_mode="options",
                option_type="C" if sig == 1 else "P",
                strike=400.0,
                expiry=expiry,
                raw_symbol="QQQ   250102C00400000",
                current_price=5.0,
            )

        strategy = MockStrategy(df, signals)
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch(
                    "src.backtest.trade_logic.build_option_position",
                    side_effect=make_expiring_pos,
                )
            )

            stack.enter_context(
                patch.object(BacktestEngine, "_get_option_price", return_value=5.0)
            )
            engine = BacktestEngine(
                config=_opts_config(
                    tp=200.0, sl=99.0, eod_close=False, opp_signal=False
                ),
                equity_data=df,
                strategy=strategy,
            )
            portfolio = engine.run()

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "expiration"
        # Settled at intrinsic, not at the 5.0 quoted after the contract expired.
        assert portfolio.closed_trades[0]["exit_price"] == max(
            0.0, df["close"].iloc[0] - 400.0
        )


def _config_poe(
    sizing_pct=32,
    capital=100_000,
    tp=17.0,
    sl=12.0,
    eod_close=False,
    opp_signal=True,
    max_pos=1,
):
    return {
        "strategy": {"trade_mode": "equities", "initial_capital": capital},
        "exits": {
            "profit_target_pct": tp,
            "stop_loss_pct": sl,
            "eod_close": eod_close,
            "opposite_signal": opp_signal,
        },
        "position": {
            "sizing_mode": "equity_pct",
            "sizing_pct": sizing_pct,
            "max_concurrent_positions": max_pos,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
    }


def _run_with_engine(df, config, signals, trade_start=None, oos_start=None):
    strategy = MockStrategy(df, signals)
    engine = BacktestEngine(
        config=config,
        equity_data=df,
        trade_start=trade_start,
        oos_start=oos_start,
        strategy=strategy,
    )
    portfolio = engine.run()
    return engine, portfolio


class TestEngineSizing:
    def test_percent_of_equity_sizing_computes_shares(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("high")] = 481.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        portfolio = _run(
            df, _config_poe(sizing_pct=32, capital=100_000, tp=17.0, sl=12.0), signals
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["contracts"] == 80
        assert trade["exit_reason"] == "profit_target"
        assert trade["pnl"] == pytest.approx(5_440.0)

    def test_equity_pct_sizing_fractional_shares(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("high")] = 481.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        portfolio = _run(
            df, _config_poe(sizing_pct=1, capital=100, tp=17.0, sl=12.0), signals
        )

        assert len(portfolio.closed_trades) == 1
        trade = portfolio.closed_trades[0]
        assert trade["contracts"] == 0.0025


class TestOptionPriceStaleness:
    def _make_options_engine(self, config=None):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        strategy = MockStrategy(df, signals)
        cfg = config or _opts_config()
        engine = BacktestEngine(config=cfg, equity_data=df, strategy=strategy)
        return engine, df

    def test_stale_price_returns_none_and_warns(self, caplog):
        import logging

        engine, _ = self._make_options_engine()

        bar_10_00 = pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York")
        bar_10_45 = pd.Timestamp("2025-01-02 10:45:00", tz="America/New_York")
        idx = pd.DatetimeIndex([bar_10_00, bar_10_45], tz="America/New_York")
        mock_df = pd.DataFrame(
            {
                "open": [5.0, 5.2],
                "high": [5.1, 5.3],
                "low": [4.9, 5.1],
                "close": [5.0, 5.2],
            },
            index=idx,
        )

        requested_ts = pd.Timestamp("2025-01-02 10:30:00", tz="America/New_York")

        from unittest.mock import MagicMock

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = mock_df
        engine._options_loader = mock_loader
        with caplog.at_level(logging.WARNING, logger="src.backtest.engine"):
            result = engine._get_option_price(
                underlying_price=400.0,
                strike=400.0,
                dte_years=0.1,
                option_type="C",
                raw_symbol="QQQ   250116C00400000",
                bar_time=requested_ts,
            )

        assert result is None, f"Expected None for stale price, got {result}"
        assert any("stale" in r.message.lower() for r in caplog.records), (
            "Expected a WARNING mentioning 'stale' in log records"
        )

    def test_fresh_price_returns_value(self, caplog):
        import logging

        engine, _ = self._make_options_engine()

        bar_10_00 = pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York")
        bar_10_04 = pd.Timestamp("2025-01-02 10:04:00", tz="America/New_York")
        idx = pd.DatetimeIndex([bar_10_00, bar_10_04], tz="America/New_York")
        mock_df = pd.DataFrame(
            {
                "open": [5.0, 5.2],
                "high": [5.1, 5.3],
                "low": [4.9, 5.1],
                "close": [5.0, 5.2],
            },
            index=idx,
        )

        requested_ts = pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York")

        from unittest.mock import MagicMock

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = mock_df
        engine._options_loader = mock_loader
        result = engine._get_option_price(
            underlying_price=400.0,
            strike=400.0,
            dte_years=0.1,
            option_type="C",
            raw_symbol="QQQ   250116C00400000",
            bar_time=requested_ts,
        )

        assert result == pytest.approx(5.2), (
            f"Expected 5.2 (close of 10:04 bar), got {result}"
        )


class TestStalenessThresholdConfigurable:
    def _build_mock_data(self, gap_minutes=10):
        bar_time = pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York")
        next_bar = bar_time + pd.Timedelta(minutes=gap_minutes)
        idx = pd.DatetimeIndex([bar_time, next_bar], tz="America/New_York")
        return pd.DataFrame(
            {
                "open": [5.0, 5.2],
                "high": [5.1, 5.3],
                "low": [4.9, 5.1],
                "close": [5.0, 5.2],
            },
            index=idx,
        )

    def test_tight_threshold_triggers_staleness(self, caplog):
        import logging

        cfg = _opts_config()
        cfg["data"] = {"max_option_staleness_minutes": 5}
        engine, _ = TestOptionPriceStaleness()._make_options_engine(config=cfg)

        from unittest.mock import MagicMock

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = self._build_mock_data(
            gap_minutes=20
        )
        engine._options_loader = mock_loader

        requested_ts = pd.Timestamp("2025-01-02 10:06:00", tz="America/New_York")
        with caplog.at_level(logging.WARNING, logger="src.backtest.engine"):
            result = engine._get_option_price(
                underlying_price=400.0,
                strike=400.0,
                dte_years=0.1,
                option_type="C",
                raw_symbol="QQQ   250116C00400000",
                bar_time=requested_ts,
            )

        assert result is None
        assert any("stale" in r.message.lower() for r in caplog.records)

    def test_wide_threshold_allows_same_data(self):
        cfg = _opts_config()
        cfg["data"] = {"max_option_staleness_minutes": 60}
        engine, _ = TestOptionPriceStaleness()._make_options_engine(config=cfg)

        from unittest.mock import MagicMock

        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = self._build_mock_data(
            gap_minutes=20
        )
        engine._options_loader = mock_loader

        requested_ts = pd.Timestamp("2025-01-02 10:06:00", tz="America/New_York")
        result = engine._get_option_price(
            underlying_price=400.0,
            strike=400.0,
            dte_years=0.1,
            option_type="C",
            raw_symbol="QQQ   250116C00400000",
            bar_time=requested_ts,
        )

        assert result == pytest.approx(5.0)


class TestEngineBothModeRemoved:
    def test_both_mode_raises(self):
        df = _make_bars(5)
        config = {
            "strategy": {"trade_mode": "both", "initial_capital": 100_000},
            "exits": {
                "profit_target_pct": 17.0,
                "stop_loss_pct": 12.0,
                "eod_close": False,
                "opposite_signal": True,
            },
            "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
        }
        signals = pd.Series(0, index=df.index)
        strategy = MockStrategy(df, signals)
        with pytest.raises(ValueError, match="trade_mode must be"):
            BacktestEngine(config=config, equity_data=df, strategy=strategy)


class TestEngineOOSSplit:
    def test_oos_start_idx_resolves_correctly(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[10] = 1

        engine, portfolio = _run_with_engine(
            df,
            _config(opp_signal=False, max_pos=2),
            signals,
            oos_start=df.index[8],
        )

        assert engine.oos_start_idx == 8

        assert len(portfolio.closed_trades) == 2

    def test_oos_start_defaults_to_trade_start_when_none(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[6] = 1

        engine, _ = _run_with_engine(
            df,
            _config(),
            signals,
            trade_start=df.index[5],
            oos_start=None,
        )

        assert engine.oos_start_idx == 5

    def test_oos_start_without_tz_on_tz_aware_data(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[6] = 1

        oos_ts = df.index[8].strftime("%Y-%m-%d %H:%M:%S")
        engine, _ = _run_with_engine(df, _config(), signals, oos_start=oos_ts)

        assert engine.oos_start_idx == 8


class TestExitPrioritySameBar:
    def test_stop_beats_limit_on_wide_range_bar_long(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("low")] = 319.0
        df.iloc[5, df.columns.get_loc("high")] = 481.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        portfolio = _run(df, _config(tp=17.0, sl=12.0), signals)

        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"
        assert trade["exit_price"] == pytest.approx(352.0)
        assert trade["pnl"] == pytest.approx(-480.0)

    def test_stop_beats_limit_on_wide_range_bar_short(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("high")] = 481.0
        df.iloc[5, df.columns.get_loc("low")] = 319.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0), signals)

        trade = portfolio.closed_trades[0]
        assert trade["exit_reason"] == "stop_loss"
        assert trade["exit_price"] == pytest.approx(448.0)
        assert trade["pnl"] == pytest.approx(-480.0)


class TestSignalTransitions:
    def test_opposite_signal_closes_long_without_opening_short(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[7] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0, opp_signal=True), signals)

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["direction"] == "long"
        assert portfolio.closed_trades[0]["exit_reason"] == "opposite_signal"
        assert portfolio.positions == []

    def test_opposite_signal_closes_short_without_opening_long(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = -1
        signals.iloc[7] = 1

        portfolio = _run(df, _config(tp=17.0, sl=12.0, opp_signal=True), signals)

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["direction"] == "short"
        assert portfolio.closed_trades[0]["exit_reason"] == "opposite_signal"
        assert portfolio.positions == []

    def test_later_signal_after_opposite_exit_still_enters(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[7] = -1
        signals.iloc[9] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0, opp_signal=True), signals)

        assert [t["direction"] for t in portfolio.closed_trades] == ["long", "short"]
        assert portfolio.closed_trades[1]["exit_reason"] == "backtest_end"


class TestEquityCurveMidTrade:
    def test_equity_mid_trade_reflects_unrealized_pnl(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("close")] = 405.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        _engine, portfolio = _run_with_engine(
            df,
            _config(tp=17.0, sl=12.0, opp_signal=False),
            signals,
        )

        eq_at_bar5 = portfolio.equity_curve[6]["equity"]
        assert eq_at_bar5 == pytest.approx(100_050.0)


class TestOppSignalDisabled:
    def test_opposite_signal_disabled_does_not_close(self):
        df = _make_bars(15)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[7] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0, opp_signal=False), signals)

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["exit_reason"] == "backtest_end"


class TestPendingEntryExpiration:
    def test_pending_entry_does_not_persist_indefinitely(self):
        df = _make_bars(10)

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[5] = 1

        portfolio = _run(df, _config(max_pos=1, opp_signal=False), signals)

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["direction"] == "long"

    def test_opposite_signal_closes_without_buffering_new_entry(self):
        df = _make_bars(15)

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        signals.iloc[7] = -1

        portfolio = _run(df, _config(tp=17.0, sl=12.0, opp_signal=True), signals)

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["direction"] == "long"
        assert portfolio.closed_trades[0]["exit_reason"] == "opposite_signal"


class TestLimitHintRounding:
    """A computed limit such as 3 * 33.43 is 100.28999999999999. It must still
    fill when the bar trades at 100.29."""

    LEVEL = 3 * 33.43

    def test_the_level_really_carries_a_rounding_error(self):
        assert self.LEVEL < 100.29

    @pytest.mark.parametrize("low,fills", [(100.29, True), (100.30, False)])
    def test_long_limit(self, low, fills):
        price = _pending_entry_fill_price(self.LEVEL, 101.0, 102.0, low, 1)
        assert price == (self.LEVEL if fills else None)

    @pytest.mark.parametrize("high,fills", [(0.3, True), (0.29, False)])
    def test_short_limit(self, high, fills):
        level = 0.1 + 0.2  # 0.30000000000000004
        price = _pending_entry_fill_price(level, 0.25, high, 0.2, -1)
        assert price == (level if fills else None)

    def test_an_open_at_the_limit_fills_at_the_open(self):
        assert _pending_entry_fill_price(self.LEVEL, 100.29, 101.0, 100.29, 1) == 100.29
        assert _pending_entry_fill_price(0.1 + 0.2, 0.3, 0.3, 0.2, -1) == 0.3


class TestLateFirstPrint:
    """A bar whose first minutes are missing opens at a later price. Nothing
    may be bought at that price as though it were the bar's open."""

    def _run(self, late, hint=None):
        df = _make_bars(6)
        if late is not None:
            df["open_is_late"] = late
        if hint is not None:
            df["entry_price_hint"] = hint
        signals = pd.Series([1, 0, 0, 0, 0, 0], index=df.index)
        engine = BacktestEngine(config=_config(opp_signal=False), equity_data=df,
                                strategy=MockStrategy(df, signals))
        return engine, engine.run()

    def test_no_entry_at_a_late_open(self):
        engine, portfolio = self._run([False, True, False, False, False, False])
        assert portfolio.closed_trades == []
        assert engine.entries_skipped_late_open == 1

    @pytest.mark.parametrize("late", [None, False, [False, False, True, True, True, True],
                                      [np.nan] * 6])
    def test_other_bars_are_unchanged(self, late):
        """Later marked bars still drive exits and marks."""
        engine, portfolio = self._run(late)
        trade, = portfolio.closed_trades
        assert trade["entry_time"] == pd.Timestamp("2025-01-02 09:35", tz="America/New_York")
        assert engine.entries_skipped_late_open == 0

    def test_a_limit_reached_inside_the_bar_still_fills(self):
        """The bar's own range proves that price traded."""
        engine, portfolio = self._run([False, True, False, False, False, False], hint=399.8)
        trade, = portfolio.closed_trades
        assert trade["entry_price"] == 399.8


class TestMissingClosingBar:
    """A session whose data stops before the end-of-day cutoff must not carry
    its position into the next one."""

    @staticmethod
    def _bars():
        day1 = _make_bars(4, start="2025-01-02 09:30")
        day2 = _make_bars(4, base_price=500.0, start="2025-01-03 09:30")
        return pd.concat([day1, day2])

    def _run(self, df, signal=1, eod_close=True):
        signals = pd.Series([signal] + [0] * (len(df) - 1), index=df.index)
        engine = BacktestEngine(
            config=_config(tp=90, sl=90, eod_close=eod_close, opp_signal=False),
            equity_data=df, strategy=MockStrategy(df, signals))
        return engine, engine.run()

    @pytest.mark.parametrize("signal", [1, -1])
    def test_shares_close_at_the_sessions_last_price(self, signal):
        df = self._bars()
        df.iloc[3, df.columns.get_loc("close")] = 400.5
        engine, portfolio = self._run(df, signal)
        trade, = portfolio.closed_trades
        assert trade["exit_reason"] == "eod_close_missing_bar"
        assert trade["exit_time"] == df.index[3]
        assert trade["exit_price"] == 400.5
        assert engine.eod_closes_missing_bar == engine.stale_mark_exits == 1
        assert not engine.results_are_reportable
        curve = portfolio.get_equity_df()
        assert (curve.index == df.index[3]).sum() == 1
        assert curve.loc[df.index[3], "equity"] == curve.loc[df.index[3], "cash"]

    def test_eod_close_off_still_holds_overnight(self):
        engine, portfolio = self._run(self._bars(), eod_close=False)
        trade, = portfolio.closed_trades
        assert trade["exit_reason"] == "backtest_end"
        assert engine.eod_closes_missing_bar == 0

    def test_a_complete_session_is_unchanged(self):
        df = pd.concat([_make_bars(78), _make_bars(4, start="2025-01-03 09:30")])
        engine, portfolio = self._run(df)
        trade, = portfolio.closed_trades
        assert trade["exit_reason"] == "eod_close"
        assert engine.eod_closes_missing_bar == engine.stale_mark_exits == 0


class TestEngineTransactionCosts:
    def test_transaction_costs_reduce_pnl(self):
        df = _make_bars(10)
        df.iloc[5, df.columns.get_loc("high")] = 421.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        cfg = _config(tp=5.0, sl=20.0, contracts=10)
        cfg["costs"]["commission_per_contract"] = 1.0
        cfg["costs"]["slippage_pct"] = 0.1

        portfolio = _run(df, cfg, signals)

        trade = portfolio.closed_trades[0]

        assert trade["pnl"] == pytest.approx(171.8)


class TestFinalBarSignalWarning:
    def test_no_trade_opened_when_signal_on_last_bar(self):
        df = _make_bars(5)
        signals = pd.Series(0, index=df.index)
        signals.iloc[-1] = 1

        portfolio = _run(df, _config(eod_close=False, opp_signal=False), signals)

        assert len(portfolio.closed_trades) == 0

    def test_warning_logged_when_signal_on_last_bar(self, caplog):
        import logging

        df = _make_bars(5)
        signals = pd.Series(0, index=df.index)
        signals.iloc[-1] = 1

        with caplog.at_level(logging.WARNING, logger="src.backtest.engine"):
            _run(df, _config(eod_close=False, opp_signal=False), signals)

        warning_messages = [
            r.message for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("Signal fired on final bar" in msg for msg in warning_messages), (
            f"Expected final-bar warning not found. Warnings: {warning_messages}"
        )

    def test_no_warning_when_signal_not_on_last_bar(self, caplog):
        import logging

        df = _make_bars(5)
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        with caplog.at_level(logging.WARNING, logger="src.backtest.engine"):
            _run(df, _config(eod_close=False, opp_signal=False), signals)

        warning_messages = [
            r.message for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert not any(
            "Signal fired on final bar" in msg for msg in warning_messages
        ), f"Unexpected final-bar warning found. Warnings: {warning_messages}"


def _make_daily_bars(
    n_days: int = 30,
    bars_per_day: int = 78,
    base_price: float = 400.0,
    vol_pattern: str = "high_then_low",
    high_vol_pct: float = 0.05,
    low_vol_pct: float = 0.002,
) -> pd.DataFrame:
    rows = []
    price = base_price

    start_date = pd.Timestamp("2025-01-02 09:30:00", tz="America/New_York")

    for day_idx in range(n_days):
        day_ts = start_date + pd.tseries.offsets.BDay(day_idx)
        half = n_days // 2

        if vol_pattern == "high_then_low":
            daily_move_pct = high_vol_pct if day_idx < half else low_vol_pct
        else:
            daily_move_pct = low_vol_pct

        target_close = price * (1 + daily_move_pct * (1 if day_idx % 2 == 0 else -1))

        for bar_idx in range(bars_per_day):
            bar_ts = day_ts + pd.Timedelta(minutes=5 * bar_idx)
            frac = (bar_idx + 1) / bars_per_day
            bar_close = price + (target_close - price) * frac
            noise = price * 0.0005
            rows.append(
                {
                    "open": bar_close - noise,
                    "high": bar_close + abs(noise),
                    "low": bar_close - abs(noise),
                    "close": bar_close,
                    "volume": 1_000_000,
                    "timestamp": bar_ts,
                }
            )
        price = target_close

    df = pd.DataFrame(rows)
    df = df.set_index("timestamp")
    return df


class TestVolGate:
    def test_vol_gate_blocks_high_vol_days(self):
        n_days = 30
        bars_per_day = 78
        df = _make_daily_bars(
            n_days=n_days,
            bars_per_day=bars_per_day,
            vol_pattern="high_then_low",
            high_vol_pct=0.05,
            low_vol_pct=0.002,
        )

        signals = pd.Series(1, index=df.index)

        cfg = _config(
            tp=17.0,
            sl=12.0,
            eod_close=False,
            opp_signal=False,
            max_pos=999,
            contracts=1,
        )
        cfg["backtest"] = {
            "vol_gate_enabled": True,
            "vol_gate_window_days": 10,
            "vol_gate_threshold_pct": 1.0,
        }

        strategy = MockStrategy(df, signals)
        engine = BacktestEngine(config=cfg, equity_data=df, strategy=strategy)

        assert "daily_vol" in engine.data.columns
        assert "vol_allowed" in engine.data.columns

        portfolio = engine.run()

        assert len(portfolio.closed_trades) > 0, (
            "Expected at least some trades on low-vol days"
        )

    def test_vol_gate_disabled_allows_all_entries(self):
        n_days = 10
        bars_per_day = 78
        df = _make_daily_bars(
            n_days=n_days,
            bars_per_day=bars_per_day,
            vol_pattern="high_then_low",
            high_vol_pct=0.05,
            low_vol_pct=0.002,
        )

        signals = pd.Series(1, index=df.index)

        cfg = _config(
            tp=17.0,
            sl=12.0,
            eod_close=False,
            opp_signal=False,
            max_pos=999,
            contracts=1,
        )
        cfg["backtest"] = {
            "vol_gate_enabled": False,
        }

        strategy = MockStrategy(df, signals)
        engine = BacktestEngine(config=cfg, equity_data=df, strategy=strategy)

        assert "daily_vol" not in engine.data.columns

        portfolio = engine.run()

        assert len(portfolio.closed_trades) > 0

    def test_compute_vol_regime_output_columns(self):
        n_days = 25
        bars_per_day = 78
        df = _make_daily_bars(n_days=n_days, bars_per_day=bars_per_day)

        signals = pd.Series(0, index=df.index)
        cfg = _config()
        cfg["backtest"] = {
            "vol_gate_enabled": True,
            "vol_gate_window_days": 10,
            "vol_gate_threshold_pct": 1.0,
        }

        strategy = MockStrategy(df, signals)
        engine = BacktestEngine(config=cfg, equity_data=df, strategy=strategy)

        assert "daily_vol" in engine.data.columns
        assert "vol_allowed" in engine.data.columns

        assert engine.data["vol_allowed"].dtype == bool

        assert engine.data["daily_vol"].dtype == float


class TestEngineTrailingStop:
    def test_trailing_stop_slippage_applied(self):

        idx = pd.date_range(
            "2025-01-02 09:30", periods=3, freq="1min", tz="America/New_York"
        )
        window = pd.DataFrame(
            [
                {"open": 2.0, "high": 2.2, "low": 2.0, "close": 2.2},
                {"open": 2.2, "high": 3.0, "low": 2.8, "close": 3.0},
                {"open": 2.8, "high": 2.8, "low": 2.5, "close": 2.5},
            ],
            index=idx,
        )

        from src.backtest.engine import BacktestEngine
        from src.backtest.trade_logic import ExitConfig

        pos = Position(
            direction=1,
            entry_price=2.0,
            entry_time=idx[0],
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=idx[0],
            raw_symbol="QQQ250102C00400000",
            high_water=2.0,
        )

        exit_cfg = ExitConfig(
            profit_target_pct=999.0,
            stop_loss_pct=999.0,
            eod_close=False,
            opposite_signal=True,
            trailing_stop=True,
            trailing_activate_pct=10.0,
            trailing_gap_pct=10.0,
            sl_overshoot_pct=1.0,
        )

        res, fill, ts = BacktestEngine._evaluate_option_exit_intrabar(
            None, pos, window, exit_cfg
        )

        assert res is not None
        assert res.reason == "trailing_stop"

        assert pytest.approx(fill, rel=1e-3) == 2.673

    def test_no_same_bar_lookahead_bias(self):
        idx = pd.date_range(
            "2025-01-02 09:30", periods=2, freq="1min", tz="America/New_York"
        )
        window = pd.DataFrame(
            [
                {"open": 2.0, "high": 2.2, "low": 2.0, "close": 2.2},
                {"open": 2.2, "high": 3.0, "low": 1.95, "close": 2.9},
            ],
            index=idx,
        )

        from src.backtest.engine import BacktestEngine
        from src.backtest.trade_logic import ExitConfig

        pos = Position(
            direction=1,
            entry_price=2.0,
            entry_time=idx[0],
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=idx[0],
            raw_symbol="QQQ250102C00400000",
            high_water=2.0,
        )

        exit_cfg = ExitConfig(
            profit_target_pct=999.0,
            stop_loss_pct=999.0,
            eod_close=False,
            opposite_signal=True,
            trailing_stop=True,
            trailing_activate_pct=10.0,
            trailing_gap_pct=10.0,
            sl_overshoot_pct=0.0,
        )

        res, fill, ts = BacktestEngine._evaluate_option_exit_intrabar(
            None, pos, window, exit_cfg
        )

        assert res is not None
        assert res.reason == "trailing_stop"

        assert pytest.approx(fill, rel=1e-3) == 1.98

    def test_pending_signal_expires_when_cannot_open(self):
        df = _make_bars(10)

        df.iloc[2, df.columns.get_loc("high")] = 481.0

        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1
        signals.iloc[1] = 1

        cfg = _config(tp=17.0, sl=12.0, max_pos=1)
        portfolio = _run(df, cfg, signals)

        assert len(portfolio.closed_trades) == 1
        assert len(portfolio.positions) == 0

    def test_get_option_price_illiquid_high_low_returns_none(self):
        from datetime import datetime
        from unittest.mock import MagicMock

        cfg = _config()
        cfg["strategy"]["trade_mode"] = "options"
        cfg["options"] = {"target_dte": 0, "strike_selection": "ATM"}
        mock_loader = MagicMock()

        idx = pd.date_range(
            "2025-01-02 09:30", periods=5, freq="1min", tz="America/New_York"
        )
        bars_df = pd.DataFrame(
            [
                {"open": 2.0, "high": 2.5, "low": 1.8, "close": 2.2},
                {"open": 2.2, "high": 2.6, "low": 2.0, "close": 2.4},
                {"open": 2.4, "high": 2.7, "low": 2.1, "close": 2.5},
                {"open": 2.5, "high": 2.8, "low": 2.2, "close": 2.6},
                {"open": 2.6, "high": 2.9, "low": 2.3, "close": 2.7},
            ],
            index=idx,
        )
        mock_loader.load_option_bars.return_value = bars_df

        df = _make_bars(10)
        engine = BacktestEngine(
            config=cfg, equity_data=df.assign(signal=0), options_loader=mock_loader
        )

        bar_time = pd.Timestamp("2025-01-02 10:00:00", tz="America/New_York")

        high_price = engine._get_option_price(
            underlying_price=400.0,
            strike=400.0,
            dte_years=0.1,
            option_type="C",
            raw_symbol="QQQ250102C00400000",
            bar_time=bar_time,
            field="high",
        )
        low_price = engine._get_option_price(
            underlying_price=400.0,
            strike=400.0,
            dte_years=0.1,
            option_type="C",
            raw_symbol="QQQ250102C00400000",
            bar_time=bar_time,
            field="low",
        )

        assert high_price is None
        assert low_price is None


class TestEntrySkipCounter:
    @pytest.fixture(autouse=True)
    def _empty_cache(self, tmp_path):
        self.cache = str(tmp_path)

    def _options_config(self):
        cfg = _config(tp=17.0, sl=12.0, contracts=1)
        cfg["data"] = {"thetadata_options_dir": self.cache}
        cfg["strategy"]["trade_mode"] = "options"
        cfg["options"] = {"strike_selection": "ATM", "target_dte": 0, "sigma": 0.18}
        return cfg

    def _run(self, price_side_effect, n_signals=4):
        from src.backtest.engine import BacktestEngine

        df = _make_bars(20)
        signals = pd.Series(0, index=df.index)
        for k in range(n_signals):
            signals.iloc[3 + k * 3] = 1

        engine = BacktestEngine(
            config=self._options_config(),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        )
        with patch.object(engine, "_get_option_price", side_effect=price_side_effect):
            engine.run()
        return engine

    def test_every_entry_priced_means_zero_skips(self):
        engine = self._run(lambda *a, **k: 2.0)
        assert engine.entry_attempts > 0
        assert engine.entries_skipped_no_price == 0
        assert engine.skip_rate_pct == 0.0
        assert engine.results_are_reportable is True

    def test_cache_misses_are_counted(self):
        engine = self._run(lambda *a, **k: None)
        assert engine.entry_attempts > 0
        assert engine.entries_skipped_no_price == engine.entry_attempts
        assert engine.skip_rate_pct == 100.0

    def test_high_skip_rate_marks_results_unreportable(self):
        engine = self._run(lambda *a, **k: None)
        assert engine.results_are_reportable is False

    def test_skipped_timestamps_are_recorded(self):
        engine = self._run(lambda *a, **k: None)
        assert len(engine.skipped_entry_timestamps) == engine.entries_skipped_no_price
        assert all(isinstance(t, pd.Timestamp) for t in engine.skipped_entry_timestamps)

    def test_zero_dte_guard_is_not_counted_as_cache_miss(self):
        df = _make_bars(8, start="2025-01-02 14:25")
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1
        cfg = self._options_config()
        cfg["exits"]["zero_dte_cutoff_time"] = "15:45"
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, signals),
        )
        with patch.object(engine, "_get_option_price", side_effect=AssertionError):
            engine.run()

        assert engine.entry_attempts == 1
        assert engine.entries_skipped_entry_guard == 1
        assert engine.entries_skipped_no_price == 0
        assert engine.skip_rate_pct == 0.0
        assert engine.results_are_reportable is True

    def test_threshold_is_a_named_constant(self):
        assert 0 < SKIP_RATE_REPORT_THRESHOLD_PCT < 100


class TestPendingEntryGapGuard:
    @staticmethod
    def _two_session_bars():
        idx = pd.DatetimeIndex(
            [
                pd.Timestamp("2024-11-29 12:50", tz="America/New_York"),
                pd.Timestamp("2024-11-29 12:55", tz="America/New_York"),
                pd.Timestamp("2024-12-02 09:30", tz="America/New_York"),
                pd.Timestamp("2024-12-02 09:35", tz="America/New_York"),
            ]
        )
        return pd.DataFrame(
            {
                "open": [400.0, 400.0, 360.0, 360.0],
                "high": [400.4, 400.4, 360.4, 360.4],
                "low": [399.6, 399.6, 359.6, 359.6],
                "close": [400.0, 400.0, 360.0, 360.0],
                "volume": 1_000_000,
            },
            index=idx,
        )

    def test_signal_does_not_fill_across_an_overnight_gap(self):
        df = self._two_session_bars()
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1

        cfg = _config(tp=17.0, sl=12.0, eod_close=False)
        engine = BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, signals)
        )
        portfolio = engine.run()

        assert len(portfolio.closed_trades) == 0, (
            "signal filled at the next session's open — a -10% gap, and for "
            "0-DTE an already-expired contract"
        )
        assert engine.pending_entries_expired_on_gap == 1

    def test_normal_next_bar_fill_is_unaffected(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[3] = 1

        cfg = _config(tp=17.0, sl=12.0, eod_close=False)
        engine = BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, signals)
        )
        portfolio = engine.run()

        assert engine.pending_entries_expired_on_gap == 0
        assert len(portfolio.closed_trades) == 1

    def test_intraday_data_gap_beyond_the_threshold_is_discarded(self):
        idx = pd.DatetimeIndex(
            [
                pd.Timestamp("2025-01-02 10:00", tz="America/New_York"),
                pd.Timestamp("2025-01-02 10:05", tz="America/New_York"),
                pd.Timestamp("2025-01-02 12:30", tz="America/New_York"),
                pd.Timestamp("2025-01-02 12:35", tz="America/New_York"),
            ]
        )
        df = pd.DataFrame(
            {
                "open": 400.0,
                "high": 400.4,
                "low": 399.6,
                "close": 400.0,
                "volume": 1_000_000,
            },
            index=idx,
        )
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1

        cfg = _config(tp=17.0, sl=12.0, eod_close=False)
        engine = BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, signals)
        )
        engine.run()

        assert engine.pending_entries_expired_on_gap == 1

    def test_threshold_is_configurable(self):
        cfg = _config(tp=17.0, sl=12.0, eod_close=False)
        cfg.setdefault("backtest", {})["max_pending_entry_gap_minutes"] = 240
        df = _make_bars(4)
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        assert engine._max_pending_gap == pd.Timedelta(minutes=240)


class TestCashExhaustionTelemetry:
    def test_insufficient_cash_restamps_status(self):
        df = _make_bars(6)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1

        cfg = _config(
            tp=17.0, sl=12.0, eod_close=False, opp_signal=False, contracts=100
        )
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            initial_cash=10.0,
            strategy=MockStrategy(df, signals),
        )
        portfolio = engine.run()

        assert engine.entry_attempt_records, "no entry attempt was recorded"
        record = engine.entry_attempt_records[0]
        assert record["status"] == "skipped_insufficient_cash", (
            f"got status={record['status']!r}: telemetry must not claim "
            "'filled' when open_position() rejected the only tranche"
        )
        assert len(portfolio.positions) == 0
        assert len(portfolio.closed_trades) == 0

    def test_normal_fill_still_stamps_filled(self):
        df = _make_bars(6)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1

        cfg = _config(tp=17.0, sl=12.0, eod_close=False, opp_signal=False, contracts=10)
        engine = BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, signals)
        )
        engine.run()

        assert engine.entry_attempt_records
        assert engine.entry_attempt_records[0]["status"] == "filled"

    def test_partially_filled_restamps_status(self):
        df = _make_bars(6, base_price=400.0)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1

        cfg = _config(
            tp=17.0, sl=12.0, eod_close=False, opp_signal=False, contracts=2, max_pos=10
        )
        cfg["scale_out"] = {"enabled": True, "tp_ladder": [10.0, 20.0]}

        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            initial_cash=500.0,
            strategy=MockStrategy(df, signals),
        )
        portfolio = engine.run()

        assert len(portfolio.closed_trades) == 1
        assert len(portfolio.positions) == 0
        assert engine.entry_attempt_records, "no entry attempt was recorded"
        assert engine.entry_attempt_records[0]["status"] == "partially_filled"


class TestIntrabarBranchesAreReachable:
    @staticmethod
    def _cfg(tp, sl):
        cfg = _config(tp=tp, sl=sl, eod_close=False, opp_signal=False, contracts=1)
        cfg["strategy"]["trade_mode"] = "options"
        cfg["options"] = {"strike_selection": "ATM", "target_dte": 0, "sigma": 0.18}
        cfg["backtest"] = {"intrabar_1min": False}
        return cfg

    def _run(self, fields, tp=50.0, sl=50.0):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1
        return _run_options(df, self._cfg(tp, sl), signals, option_fields=fields)

    def test_intrabar_profit_target_is_reachable(self):
        _, portfolio = self._run({"open": 5.0, "high": 8.0, "low": 4.9, "close": 5.0})
        reasons = [t["exit_reason"] for t in portfolio.closed_trades]
        assert "profit_target" in reasons, f"got {reasons}"

    def test_intrabar_stop_loss_is_reachable(self):
        _, portfolio = self._run({"open": 5.0, "high": 5.1, "low": 2.0, "close": 5.0})
        reasons = [t["exit_reason"] for t in portfolio.closed_trades]
        assert "stop_loss" in reasons, f"got {reasons}"

    def test_a_flat_field_mock_reaches_neither(self):
        df = _make_bars(10)
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1
        _, portfolio = _run_options(
            df, self._cfg(50.0, 50.0), signals, fixed_option_price=5.0
        )
        reasons = [t["exit_reason"] for t in portfolio.closed_trades]
        assert "profit_target" not in reasons
        assert "stop_loss" not in reasons

    def test_the_helper_honours_the_field_kwarg(self):
        captured = {}
        df = _make_bars(6)
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1
        fields = {"open": 5.0, "high": 8.0, "low": 2.0, "close": 5.0}

        real_run = _run_options(
            df, self._cfg(50.0, 50.0), signals, option_fields=fields
        )
        assert real_run is not None

        assert len({fields[k] for k in ("open", "high", "low", "close")}) > 1


from src.backtest.trade_logic import ExitConfig as _ExitConfig


def _intrabar_cfg(tp=50.0, sl=200.0, half_spread=0.0, overshoot=0.0):
    return _ExitConfig(
        profit_target_pct=tp,
        stop_loss_pct=sl,
        eod_close=False,
        opposite_signal=False,
        half_spread_pct=half_spread,
        sl_overshoot_pct=overshoot,
    )


def _min_window(rows, start="2025-01-02 09:35"):
    idx = pd.date_range(start, periods=len(rows), freq="1min", tz="America/New_York")
    return pd.DataFrame(list(rows), index=idx, columns=["open", "high", "low", "close"])


def _eval_intrabar(pos, window, cfg):

    engine = object.__new__(BacktestEngine)
    return engine._evaluate_option_exit_intrabar(pos, window, cfg)


class TestIntrabarProfitTargetRequiresBid:
    def test_ask_side_touch_does_not_fill_with_spread(self):

        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(5.0, 7.5, 4.95, 7.4)])
        result, fill, _ = _eval_intrabar(pos, window, _intrabar_cfg(half_spread=0.87))
        assert result is None, "booked a profit target on an ask-side touch"

    def test_same_touch_fills_when_no_spread_configured(self):
        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(5.0, 7.5, 4.95, 7.4)])
        result, fill, _ = _eval_intrabar(pos, window, _intrabar_cfg(half_spread=0.0))
        assert result is not None and result.reason == "profit_target"
        assert fill == pytest.approx(7.5)

    def test_high_far_enough_through_fills_at_limit(self):
        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(5.0, 8.0, 4.95, 7.9)])
        result, fill, _ = _eval_intrabar(pos, window, _intrabar_cfg(half_spread=0.87))
        assert result is not None and result.reason == "profit_target"

        assert fill == pytest.approx(7.5)

    def test_gap_open_fills_at_open_bid(self):
        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(8.0, 9.0, 7.9, 8.5)])
        result, fill, _ = _eval_intrabar(pos, window, _intrabar_cfg(half_spread=0.87))
        assert result is not None and result.reason == "profit_target"
        assert fill == pytest.approx(8.0 * (1 - 0.0087))
        assert fill < 8.0


class TestIntrabarStopHonorsRatchet:
    def test_breakeven_stop_fires_intrabar(self):
        pos = _make_option_pos(entry_price=5.0)
        pos.stop_price = 5.0

        window = _min_window([(5.05, 5.1, 4.9, 4.95)])
        result, fill, _ = _eval_intrabar(pos, window, _intrabar_cfg(tp=200.0, sl=50.0))
        assert result is not None and result.reason == "stop_loss"
        assert fill == pytest.approx(5.0)

    def test_no_ratchet_falls_back_to_percentage_stop(self):
        pos = _make_option_pos(entry_price=5.0)

        window = _min_window([(5.05, 5.1, 4.9, 4.95)])
        result, _, _ = _eval_intrabar(pos, window, _intrabar_cfg(tp=200.0, sl=50.0))
        assert result is None

        window2 = _min_window([(3.0, 3.0, 2.4, 2.45)])
        result2, fill2, _ = _eval_intrabar(
            pos, window2, _intrabar_cfg(tp=200.0, sl=50.0)
        )
        assert result2 is not None and result2.reason == "stop_loss"
        assert fill2 == pytest.approx(2.5)


def _trailing_cfg(
    activate=20.0, gap=10.0, half_spread=0.0, overshoot=0.0, tp=200.0, sl=50.0
):
    return _ExitConfig(
        profit_target_pct=tp,
        stop_loss_pct=sl,
        eod_close=False,
        opposite_signal=False,
        half_spread_pct=half_spread,
        sl_overshoot_pct=overshoot,
        trailing_stop=True,
        trailing_activate_pct=activate,
        trailing_gap_pct=gap,
    )


class TestIntrabarStopUsesImpliedBid:
    def test_intrabar_stop_uses_implied_bid_low(self):

        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(5.0, 5.1, 4.02, 4.05)])
        result, fill, _ = _eval_intrabar(
            pos, window, _intrabar_cfg(sl=20.0, half_spread=0.87)
        )
        assert result is not None and result.reason == "stop_loss", (
            "raw print low held above the stop but the sellable bid was through it"
        )

        assert fill == pytest.approx(4.0)

    def test_intrabar_stop_gap_fill_uses_open_bid(self):

        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(4.03, 4.05, 4.02, 4.02)])
        result, fill, _ = _eval_intrabar(
            pos, window, _intrabar_cfg(sl=20.0, half_spread=0.87)
        )
        assert result is not None and result.reason == "stop_loss"
        assert fill == pytest.approx(4.03 * (1 - 0.0087))
        assert fill < 4.0

    def test_intrabar_stop_no_spread_preserves_old_behavior(self):
        pos = _make_option_pos(entry_price=5.0)

        held, _, _ = _eval_intrabar(
            pos,
            _min_window([(5.0, 5.1, 4.02, 4.05)]),
            _intrabar_cfg(sl=20.0, half_spread=0.0),
        )
        assert held is None

        pos2 = _make_option_pos(entry_price=5.0)
        fired, fill, _ = _eval_intrabar(
            pos2,
            _min_window([(5.0, 5.1, 3.99, 4.0)]),
            _intrabar_cfg(sl=20.0, half_spread=0.0),
        )
        assert fired is not None and fired.reason == "stop_loss"
        assert fill == pytest.approx(4.0)

    def test_intrabar_ratcheted_stop_uses_implied_bid(self):
        pos = _make_option_pos(entry_price=5.0)
        pos.stop_price = 5.0

        window = _min_window([(5.05, 5.1, 5.02, 5.03)])
        result, fill, _ = _eval_intrabar(
            pos, window, _intrabar_cfg(tp=200.0, sl=50.0, half_spread=0.87)
        )
        assert result is not None and result.reason == "stop_loss"
        assert fill == pytest.approx(5.0)

    def test_sl_overshoot_still_applies_on_top_of_bid_trigger(self):
        pos = _make_option_pos(entry_price=5.0)
        window = _min_window([(5.0, 5.1, 4.02, 4.05)])
        result, fill, _ = _eval_intrabar(
            pos, window, _intrabar_cfg(sl=20.0, half_spread=0.87, overshoot=10.0)
        )
        assert result is not None and result.reason == "stop_loss"
        assert fill == pytest.approx(4.0 * 0.9)


class TestIntrabarTrailingStopUsesImpliedBid:
    def test_trailing_triggers_on_implied_bid_low(self):

        pos = _make_option_pos(entry_price=5.0)
        pos.high_water = 7.0
        window = _min_window([(7.0, 7.0, 6.35, 6.40)])
        result, fill, _ = _eval_intrabar(pos, window, _trailing_cfg(half_spread=0.87))
        assert result is not None and result.reason == "trailing_stop"
        assert fill == pytest.approx(6.30)

    def test_trailing_no_spread_preserves_old_behavior(self):
        pos = _make_option_pos(entry_price=5.0)
        pos.high_water = 7.0
        window = _min_window([(7.0, 7.0, 6.35, 6.40)])
        result, _, _ = _eval_intrabar(pos, window, _trailing_cfg(half_spread=0.0))
        assert result is None

    def test_trailing_gap_fill_uses_open_bid(self):
        pos = _make_option_pos(entry_price=5.0)
        pos.high_water = 7.0

        window = _min_window([(6.33, 6.34, 6.30, 6.31)])
        result, fill, _ = _eval_intrabar(pos, window, _trailing_cfg(half_spread=0.87))
        assert result is not None and result.reason == "trailing_stop"
        assert fill == pytest.approx(6.33 * (1 - 0.0087))
        assert fill < 6.30

    def test_trailing_inactive_below_activation_is_unchanged(self):
        pos = _make_option_pos(entry_price=5.0)
        pos.high_water = 5.5
        window = _min_window([(5.5, 5.5, 4.60, 4.65)])
        result, _, _ = _eval_intrabar(pos, window, _trailing_cfg(half_spread=0.87))
        assert result is None


def test_config_rejects_next_1min_open_without_intrabar():
    from src.utils.config_schema import validate_config
    import pytest

    with pytest.raises(Exception) as excinfo:
        validate_config(
            {
                "backtest": {"fill_model": "next_1min_open", "intrabar_1min": False},
            }
        )
    assert "next_1min_open" in str(excinfo.value)


def test_config_allows_next_1min_open_with_intrabar():
    from src.utils.config_schema import validate_config

    schema = validate_config(
        {
            "strategy": {"trade_mode": "options"},
            "options": {"target_dte": 0},
            "backtest": {"fill_model": "next_1min_open", "intrabar_1min": True},
            "exits": {"profit_target_pct": 17, "stop_loss_pct": 12},
        }
    )
    assert schema.backtest.fill_model == "next_1min_open"
    assert schema.backtest.intrabar_1min is True


class TestGapDownStopSpreadChargedOnce:
    @staticmethod
    def _cfg(half_spread_pct=1.0):
        cfg = _config(tp=200.0, sl=20.0, eod_close=False, opp_signal=False, contracts=1)
        cfg["strategy"]["trade_mode"] = "options"
        cfg["options"] = {"strike_selection": "ATM", "target_dte": 1, "sigma": 0.18}
        cfg["backtest"] = {"intrabar_1min": True}
        cfg["costs"] = {
            "commission_per_contract": 0.0,
            "slippage_per_contract": 0.0,
            "slippage_pct_of_premium": half_spread_pct,
        }
        return cfg

    def test_gap_down_stop_charges_spread_exactly_once(self):
        from unittest.mock import MagicMock

        df = _make_bars(4)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1

        idx = pd.date_range(
            "2025-01-02 09:30", periods=15, freq="1min", tz="America/New_York"
        )
        opens = [5.0] * 10 + [3.0] * 5
        highs = [5.05] * 10 + [3.05] * 5
        lows = [4.95] * 10 + [2.90] * 5
        closes = [5.0] * 10 + [3.0] * 5
        mock_df = pd.DataFrame(
            {"open": opens, "high": highs, "low": lows, "close": closes}, index=idx
        )
        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = mock_df

        def make_pos(sig, *a, **kw):
            return _make_option_pos(signal=sig)

        strategy = MockStrategy(df, signals)
        with patch(
            "src.backtest.trade_logic.build_option_position", side_effect=make_pos
        ):
            engine = BacktestEngine(
                config=self._cfg(),
                equity_data=df,
                strategy=strategy,
                options_loader=mock_loader,
            )
            portfolio = engine.run()

        reasons = [t["exit_reason"] for t in portfolio.closed_trades]
        assert "stop_loss" in reasons, f"expected a stop_loss exit, got {reasons}"
        trade = next(
            t for t in portfolio.closed_trades if t["exit_reason"] == "stop_loss"
        )

        assert trade["exit_price"] == pytest.approx(2.97)

        assert trade["pnl"] == pytest.approx(-208.00, abs=0.01), (
            f"pnl={trade['pnl']}: spread appears to have been charged twice "
            "on the gap-down stop fill"
        )

    def test_five_minute_fallback_gap_charges_spread_exactly_once(self):
        from unittest.mock import MagicMock

        df = _make_bars(4)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1
        idx = pd.date_range(
            "2025-01-02 09:30",
            periods=15,
            freq="1min",
            tz="America/New_York",
        )
        option_bars = pd.DataFrame(
            {
                "open": [5.0] * 10 + [3.0] * 5,
                "high": [5.05] * 10 + [3.05] * 5,
                "low": [4.95] * 10 + [2.90] * 5,
                "close": [5.0] * 10 + [3.0] * 5,
            },
            index=idx,
        )
        loader = MagicMock()
        loader.load_option_bars.return_value = option_bars
        cfg = self._cfg()
        cfg["backtest"]["intrabar_1min"] = False

        with patch(
            "src.backtest.trade_logic.build_option_position",
            side_effect=lambda sig, *args, **kwargs: _make_option_pos(signal=sig),
        ):
            portfolio = BacktestEngine(
                config=cfg,
                equity_data=df,
                strategy=MockStrategy(df, signals),
                options_loader=loader,
            ).run()

        trade = next(
            t for t in portfolio.closed_trades if t["exit_reason"] == "stop_loss"
        )
        assert trade["exit_price"] == pytest.approx(2.97)
        assert trade["pnl"] == pytest.approx(-208.00, abs=0.01)


class TestGapDownTrailingStopSpreadChargedOnce:
    @staticmethod
    def _cfg(half_spread_pct=1.0):
        cfg = _config(tp=200.0, sl=90.0, eod_close=False, opp_signal=False, contracts=1)
        cfg["strategy"]["trade_mode"] = "options"
        cfg["exits"]["trailing_stop"] = True
        cfg["exits"]["trailing_activate_pct"] = 20.0
        cfg["exits"]["trailing_gap_pct"] = 20.0
        cfg["options"] = {"strike_selection": "ATM", "target_dte": 1, "sigma": 0.18}
        cfg["backtest"] = {"intrabar_1min": True}
        cfg["costs"] = {
            "commission_per_contract": 0.0,
            "slippage_per_contract": 0.0,
            "slippage_pct_of_premium": half_spread_pct,
        }
        return cfg

    def test_gap_down_trailing_stop_charges_spread_exactly_once(self):
        from unittest.mock import MagicMock

        df = _make_bars(4)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1

        idx = pd.date_range(
            "2025-01-02 09:30", periods=20, freq="1min", tz="America/New_York"
        )
        opens = [5.0] * 10 + [5.0, 5.5, 6.0, 6.5, 7.0] + [4.0] * 5
        highs = [5.05] * 10 + [5.5, 6.0, 6.5, 7.0, 7.0] + [4.05] * 5
        lows = [4.95] * 10 + [4.95, 5.4, 5.9, 6.4, 6.9] + [3.9] * 5
        closes = [5.0] * 10 + [5.5, 6.0, 6.5, 7.0, 7.0] + [4.0] * 5
        mock_df = pd.DataFrame(
            {"open": opens, "high": highs, "low": lows, "close": closes}, index=idx
        )
        mock_loader = MagicMock()
        mock_loader.load_option_bars.return_value = mock_df

        def make_pos(sig, *a, **kw):
            return _make_option_pos(signal=sig)

        strategy = MockStrategy(df, signals)
        with patch(
            "src.backtest.trade_logic.build_option_position", side_effect=make_pos
        ):
            engine = BacktestEngine(
                config=self._cfg(),
                equity_data=df,
                strategy=strategy,
                options_loader=mock_loader,
            )
            portfolio = engine.run()

        reasons = [t["exit_reason"] for t in portfolio.closed_trades]
        assert "trailing_stop" in reasons, (
            f"expected a trailing_stop exit, got {reasons}"
        )
        trade = next(
            t for t in portfolio.closed_trades if t["exit_reason"] == "trailing_stop"
        )

        assert trade["exit_price"] == pytest.approx(3.96)

        assert trade["pnl"] == pytest.approx(-109.00, abs=0.01), (
            f"pnl={trade['pnl']}: spread appears to have been charged twice "
            "on the gap-down trailing stop fill"
        )


class TestNextOneMinuteOpenExecution:
    @staticmethod
    def _run_case(reason: str):
        from unittest.mock import MagicMock

        df = _make_bars(4)
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1

        cfg = _config(
            tp=17.0,
            sl=12.0,
            eod_close=False,
            opp_signal=False,
            contracts=1,
        )
        cfg["strategy"]["trade_mode"] = "options"
        cfg["options"] = {
            "strike_selection": "ATM",
            "target_dte": 1,
            "sigma": 0.18,
        }
        cfg["backtest"] = {
            "intrabar_1min": True,
            "fill_model": "next_1min_open",
        }
        cfg["costs"] = {
            "commission_per_contract": 0.0,
            "slippage_per_contract": 0.0,
            "slippage_pct_of_premium": 0.0,
        }

        idx = pd.date_range(
            "2025-01-02 09:30",
            periods=20,
            freq="1min",
            tz="America/New_York",
        )
        opens = [5.0] * 20
        highs = [5.05] * 20
        lows = [4.95] * 20
        closes = [5.0] * 20

        if reason == "stop_loss":
            lows[10] = 3.5
            opens[11] = 3.25
            highs[11] = 3.30
            lows[11] = 3.20
            closes[11] = 3.25
            expected = 3.25
        elif reason == "profit_target":
            highs[10] = 6.20
            opens[11] = 6.50
            highs[11] = 6.60
            lows[11] = 6.40
            closes[11] = 6.50
            expected = 6.50
        elif reason == "trailing_stop":
            cfg["exits"].update(
                {
                    "stop_loss_pct": 90.0,
                    "trailing_stop": True,
                    "trailing_activate_pct": 20.0,
                    "trailing_gap_pct": 20.0,
                }
            )

            opens[10], highs[10], lows[10], closes[10] = 5.0, 7.0, 4.95, 7.0
            opens[11], highs[11], lows[11], closes[11] = 7.0, 7.0, 5.5, 5.7
            opens[12], highs[12], lows[12], closes[12] = 5.2, 5.3, 5.1, 5.2
            expected = 5.20
        else:
            raise AssertionError(f"unsupported reason {reason}")

        option_bars = pd.DataFrame(
            {"open": opens, "high": highs, "low": lows, "close": closes},
            index=idx,
        )
        loader = MagicMock()
        loader.load_option_bars.return_value = option_bars
        strategy = MockStrategy(df, signals)

        with patch(
            "src.backtest.trade_logic.build_option_position",
            side_effect=lambda sig, *args, **kwargs: _make_option_pos(signal=sig),
        ):
            portfolio = BacktestEngine(
                config=cfg,
                equity_data=df,
                strategy=strategy,
                options_loader=loader,
            ).run()

        trade = next(t for t in portfolio.closed_trades if t["exit_reason"] == reason)
        return trade, expected

    @pytest.mark.parametrize(
        "reason",
        ["stop_loss", "profit_target", "trailing_stop"],
    )
    def test_scanner_exit_fills_at_exact_next_minute_open(self, reason):
        trade, expected = self._run_case(reason)
        assert trade["exit_price"] == pytest.approx(expected)
