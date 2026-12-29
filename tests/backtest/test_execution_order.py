"""Order of events inside a bar, and what an exit may know when it fills.

Each case runs the public engine on a few synthetic bars whose correct fill
can be worked out by hand.
"""

import numpy as np
import pandas as pd
import pytest

from main_runner.offline import example_config
from src.backtest.engine import BacktestEngine
from src.backtest.trade_logic import check_exit

NY = "America/New_York"


def _frame(prices, start="2024-01-03 09:30", freq="5min"):
    """Bars from (open, high, low, close) rows or flat prices, long on bar 0."""
    rows = [p if isinstance(p, tuple) else (p,) * 4 for p in prices]
    index = pd.date_range(start, periods=len(rows), freq=freq, tz=NY)
    frame = pd.DataFrame(rows, index, ["open", "high", "low", "close"], dtype=float)
    return frame.assign(volume=10, signal=[1] + [0] * (len(rows) - 1))


def _quotes(changes=None, n=15):
    """One-minute option bars at 1.00 from 09:35, with chosen rows replaced."""
    rows = [1.0] * n
    for i, row in (changes or {}).items():
        rows[i] = row
    return _frame(rows, "2024-01-03 09:35", "1min").drop(columns="signal")


class _Loader:
    def __init__(self, quotes):
        self.quotes = quotes

    def load_option_bars(self, symbol, start, end):
        return self.quotes.loc[start:end]


def _run(frame, quotes=None, engine_args=None, **sections):
    config = example_config("equities" if quotes is None else "options")
    config["costs"] = {}
    config["exits"].update(profit_target_pct=10, stop_loss_pct=10)
    for name, values in sections.items():
        config.setdefault(name, {}).update(values)
    engine = BacktestEngine(
        config,
        frame,
        options_loader=None if quotes is None else _Loader(quotes),
        **(engine_args or {}),
    )
    portfolio = engine.run()
    return engine, portfolio, portfolio.get_trade_log()


class TestTargetAtTheOpen:
    """The open is the first price of a bar, so a target it meets fills there."""

    @pytest.mark.parametrize(
        "side, bar, fill",
        [(1, (115, 116, 85, 100), 115), (-1, (85, 116, 84, 100), 85)],
    )
    def test_equity_gap_past_target_precedes_the_stop(self, side, bar, fill):
        frame = _frame([100, 100, bar, 100])
        frame["signal"] *= side
        _, _, trades = _run(frame)
        assert trades.exit_reason[0] == "profit_target"
        assert trades.exit_price[0] == fill
        assert trades.pnl[0] == 15

    @pytest.mark.parametrize("bar", [(100, 116, 85, 100), (109.9, 116, 85, 100)])
    def test_equity_bar_spanning_both_levels_still_books_the_stop(self, bar):
        _, _, trades = _run(_frame([100, 100, bar, 100]))
        assert trades.exit_reason[0] == "stop_loss"
        assert trades.exit_price[0] == 90

    @pytest.mark.parametrize("intrabar", [True, False])
    def test_option_gap_past_target_precedes_the_stop(self, intrabar):
        _, _, trades = _run(
            _frame([100] * 4),
            _quotes({5: (1.2, 1.2, 0.8, 1.0)}),
            backtest={"intrabar_1min": intrabar},
        )
        assert trades.exit_reason[0] == "profit_target"
        assert trades.exit_price[0] == pytest.approx(1.2)

    @pytest.mark.parametrize("intrabar", [True, False])
    def test_option_open_counts_at_the_bid(self, intrabar):
        """A 1.11 mark is a 1.0878 bid, short of the 1.10 target."""
        _, _, trades = _run(
            _frame([100] * 4),
            _quotes({5: (1.11, 1.11, 0.8, 1.0)}),
            backtest={"intrabar_1min": intrabar},
            costs={"slippage_pct_of_premium": 2},
        )
        assert trades.exit_reason[0] == "stop_loss"
        assert trades.exit_price[0] == pytest.approx(0.9)

    def test_trailing_stop_ignores_the_fixed_target(self):
        _, _, trades = _run(
            _frame([100] * 4),
            _quotes({5: (1.2, 1.2, 0.8, 1.0)}),
            exits={
                "trailing_stop": True,
                "trailing_activate_pct": 50,
                "trailing_gap_pct": 5,
            },
        )
        assert trades.exit_reason[0] == "stop_loss"
        assert trades.exit_price[0] == pytest.approx(0.9)


class TestExactLevels:
    """100 * 1.1 is a hair above 110 in floating point; 110 still reaches it."""

    def test_long_open_exactly_at_the_target(self):
        _, _, trades = _run(_frame([100, 100, (110, 111, 89, 100), 100]))
        assert trades.exit_reason[0] == "profit_target"
        assert trades.pnl[0] == 10

    def test_short_open_exactly_at_the_stop(self):
        frame = _frame([100, 100, (110, 110, 89, 100), 100])
        frame["signal"] *= -1
        _, _, trades = _run(frame)
        assert trades.exit_reason[0] == "stop_loss"
        assert trades.pnl[0] == -10

    def test_high_exactly_at_the_target(self):
        _, _, trades = _run(_frame([100, 100, (100, 110, 95, 100), 100]))
        assert trades.exit_reason[0] == "profit_target"


@pytest.mark.parametrize(
    "bar, fill",
    [
        ((1.18, 1.19, 0.89, 1.07), 1.08),  # falls through both stops
        ((1.05, 1.19, 0.89, 1.07), 1.05),  # opens below the trailing stop
        ((1.18, 1.19, 1.01, 1.07), 1.08),
    ],
)
def test_active_trailing_stop_is_met_before_the_lower_fixed_stop(bar, fill):
    _, _, trades = _run(
        _frame([100] * 4),
        _quotes({0: (1.0, 1.2, 0.99, 1.18), 1: bar}),
        exits={
            "trailing_stop": True,
            "trailing_activate_pct": 15,
            "trailing_gap_pct": 10,
        },
    )
    assert trades.exit_reason[0] == "trailing_stop"
    assert trades.exit_price[0] == pytest.approx(fill)


class TestRatchetKeepsTheOldStopUntilItApplies:
    ladder = {"enabled": True, "tp_ladder": [10, 20]}

    @pytest.mark.parametrize("mode", ["breakeven", "last_tier", "none"])
    @pytest.mark.parametrize("asset", ["equities", "minutes", "bars"])
    def test_a_sibling_stopped_in_the_same_bar(self, asset, mode):
        """The first leg fills at the open; the second then falls to its
        original stop, which the ratchet replaces only afterwards."""
        frame = _frame([100, 100, (112, 113, 85, 105), 105])
        quotes = _quotes({5: (1.12, 1.13, 0.85, 1.05), **dict.fromkeys(range(6, 15), 1.05)})
        _, _, trades = _run(
            frame if asset == "equities" else _frame([100] * 4),
            None if asset == "equities" else quotes,
            backtest={} if asset == "equities" else {"intrabar_1min": asset == "minutes"},
            position={"contracts_per_trade": 2},
            scale_out={**self.ladder, "ratchet_mode": mode},
        )
        assert trades.exit_reason.tolist() == ["profit_target", "stop_loss"]
        assert trades.pnl.tolist() == [12, -10]

    @pytest.mark.parametrize("next_open", [1.05, 1.15])
    def test_a_later_quote_cannot_undo_a_stop(self, next_open):
        quotes = _quotes(
            {
                4: (1.12, 1.13, 0.85, 1.05),
                5: next_open,
                **dict.fromkeys(range(6, 15), 1.19),
            }
        )
        _, _, trades = _run(
            _frame([100] * 4),
            quotes,
            backtest={"fill_model": "next_1min_open"},
            position={"contracts_per_trade": 2},
            scale_out=self.ladder,
        )
        assert trades.exit_reason.tolist() == ["profit_target", "stop_loss"]
        assert trades.exit_time.tolist() == [quotes.index[5]] * 2


def test_bar_close_target_needs_an_executable_bid():
    """The five-minute check must not take a target the minute scan refused."""
    _, _, trades = _run(
        _frame([100] * 4),
        _quotes({4: (1.0, 1.11, 1.0, 1.11), 5: 0.8}),
        costs={"slippage_pct_of_premium": 2},
        backtest={"fill_model": "next_1min_open"},
    )
    assert trades.exit_reason[0] == "stop_loss"


def test_delayed_fill_of_an_untimed_trigger_waits_for_the_next_bar():
    """The bar rule cannot say which minute hit the stop, so the fill may not
    use a minute that could precede it."""
    quotes = _quotes({4: (1.0, 1.0, 0.8, 0.85), 5: 0.7})
    _, portfolio, trades = _run(
        _frame([100] * 4),
        quotes,
        {"intrabar_rule": lambda *args: None},
        backtest={"fill_model": "next_1min_open"},
    )
    assert trades.exit_time[0] == quotes.index[5]
    assert trades.exit_price[0] == pytest.approx(0.7)
    # The bar before the fill still holds the option at its own close.
    assert portfolio.get_equity_df().equity.iloc[2] == pytest.approx(9985)


class TestQuietOption:
    """A minute without a trade leaves the last price standing. That price was
    already judged when it traded, so it cannot trigger a stop or target later."""

    @staticmethod
    def _trades(prices, intrabar, **sections):
        """Bought at 1.00; None is a minute without a trade."""
        quotes = _quotes({i: p for i, p in enumerate(prices) if p is not None})
        silent = [i for i, p in enumerate(prices) if p is None]
        return _run(
            _frame([100] * 5),
            quotes.drop(quotes.index[silent]),
            backtest={"intrabar_1min": intrabar},
            **sections,
        )[2]

    @pytest.mark.parametrize("intrabar", [True, False])
    @pytest.mark.parametrize("held, later", [(1.2, 0.8), (0.8, 1.2)])
    def test_a_price_from_the_minimum_hold_is_not_used_after_it(
        self, intrabar, held, later
    ):
        trades = self._trades(
            [1, 1, held] + [None] * 7 + [later] * 5,
            intrabar,
            exits={"min_hold_minutes": 5},
        )
        assert trades.exit_price[0] == pytest.approx(later)

    @pytest.mark.parametrize("intrabar", [True, False])
    def test_a_raised_stop_waits_for_the_next_trade(self, intrabar):
        """The minute that sells the first leg closes below the raised stop."""
        trades = self._trades(
            [1, 1, 1, 1, (1, 1.1, 1, 1.05)] + [None] * 5 + [1.22] * 5,
            intrabar,
            position={"contracts_per_trade": 2},
            scale_out={
                "enabled": True, "tp_ladder": [10, 20], "ratchet_mode": "last_tier"
            },
        )
        assert trades.exit_price.tolist() == pytest.approx([1.1, 1.22])

    @pytest.mark.parametrize("intrabar", [True, False])
    def test_other_exits_still_use_the_last_price(self, intrabar):
        trades = self._trades(
            [1, 1, 1.05] + [None] * 12, intrabar, exits={"eod_cutoff_time": "09:40"}
        )
        assert trades.exit_reason[0] == "eod_close"
        assert trades.exit_price[0] == pytest.approx(1.05)


class TestScaleOutOrderCosts:
    costs = {"commission_min_per_order": 1}

    def _run(self, cash=10_000, **costs):
        return _run(
            _frame([100] * 4),
            _quotes(),
            strategy={"initial_capital": cash},
            position={"contracts_per_trade": 3},
            scale_out={"enabled": True},
            costs=costs or self.costs,
        )

    def test_the_entry_minimum_is_charged_once(self):
        _, portfolio, trades = self._run()
        assert portfolio.get_equity_df().cash.iloc[2] == pytest.approx(9699)
        # One entry order and three exits.
        assert portfolio.cash == pytest.approx(9996)
        assert trades.pnl.tolist() == [-1.33] * 3

    def test_per_contract_commission_is_unchanged(self):
        _, portfolio, _ = self._run(commission_per_contract=0.5)
        assert portfolio.cash == pytest.approx(9997)

    def test_a_smaller_order_carries_the_whole_minimum(self):
        """Cash for two of three contracts: the $1 is split over two."""
        engine, portfolio, trades = self._run(cash=250)
        assert engine.entry_attempt_records[0]["status"] == "partially_filled"
        assert len(trades) == 2
        assert portfolio.get_equity_df().cash.iloc[2] == pytest.approx(49)
        assert portfolio.cash == pytest.approx(247)

    def test_cash_for_exactly_the_whole_order_opens_every_leg(self):
        engine, portfolio, trades = _run(
            _frame([100] * 4),
            _quotes(),
            strategy={"initial_capital": 601},
            position={"contracts_per_trade": 6},
            scale_out={"enabled": True},
            costs=self.costs,
        )
        assert engine.entry_attempt_records[0]["status"] == "filled"
        assert len(trades) == 6
        assert portfolio.cash == pytest.approx(594)

    @pytest.mark.parametrize(
        "asset, price, legs", [("equities", 2000, 4000), ("options", 100, 1953)]
    )
    def test_a_large_order_does_not_lose_a_leg_to_rounding(self, asset, price, legs):
        options = asset == "options"
        cost = price * legs * (100 if options else 1)
        quotes = _quotes(dict.fromkeys(range(15), price)) if options else None
        engine, portfolio, _ = _run(
            _frame([price] * 4),
            quotes,
            strategy={"initial_capital": cost + 1},
            position={"contracts_per_trade": legs},
            scale_out={"enabled": True, "tp_step_pct": 0.01},
            costs=self.costs,
        )
        assert engine.entry_attempt_records[0]["status"] == "filled"
        assert portfolio.get_equity_df().cash.iloc[2] == pytest.approx(0, abs=0.005)

    def test_no_leg_affordable_leaves_cash_untouched(self, caplog):
        caplog.set_level("INFO", logger="src.backtest.engine")
        engine, portfolio, trades = self._run(cash=100)
        assert "Entry fills: 0 of 1 attempted" in caplog.text
        assert trades.empty
        assert portfolio.cash == 100
        assert engine.entry_attempt_records[0]["status"] == "skipped_insufficient_cash"


class TestStaleExitsAreNotReportable:
    def test_forced_close_on_an_old_print(self):
        engine, _, trades = _run(_frame([100] * 78), _quotes(n=1))
        assert trades.exit_reason[0] == "eod_close"
        assert engine.stale_mark_exits == 1
        assert engine.stale_exit_rate_pct == 100
        assert not engine.results_are_reportable

    def test_position_left_at_the_end_of_the_data(self):
        engine, _, trades = _run(
            _frame([100] * 55),
            _quotes(n=1),
            data={
                "max_option_staleness_minutes": 1,
                "max_exit_mark_staleness_minutes": 5,
            },
        )
        assert trades.exit_reason[0] == "backtest_end"
        assert engine.stale_mark_exits == 1
        assert not engine.results_are_reportable

    @pytest.mark.parametrize("age, reportable", [(5, True), (6, False), (11, False)])
    @pytest.mark.parametrize("cutoff", ["09:45", "15:55"])
    def test_exit_age_limit_holds_below_the_valuation_limit(
        self, age, reportable, cutoff
    ):
        """A quote good enough to value a position can be too old to exit on."""
        engine, _, _ = _run(
            _frame([100] * 4),
            _quotes(n=16 - age),
            data={
                "max_option_staleness_minutes": 20,
                "max_exit_mark_staleness_minutes": 5,
            },
            exits={"eod_cutoff_time": cutoff},
        )
        assert engine.stale_mark_exits == (0 if reportable else 1)
        assert engine.results_are_reportable is reportable

    @pytest.mark.parametrize("cutoff", ["09:45", "15:55"])
    def test_a_custom_rule_does_not_bypass_the_limit(self, cutoff):
        engine, _, _ = _run(
            _frame([100] * 4),
            _quotes(n=5),
            {"exit_rule": lambda *a, **k: check_exit(*a, **k)},
            data={
                "max_option_staleness_minutes": 20,
                "max_exit_mark_staleness_minutes": 5,
            },
            exits={"eod_cutoff_time": cutoff},
        )
        assert engine.stale_mark_exits == 1
        assert not engine.results_are_reportable

    def test_the_end_of_the_data_uses_the_newest_print(self):
        """The 09:45 print is too old to value the position, not to exit on."""
        engine, _, trades = _run(
            _frame([100] * 4),
            _quotes({10: 1.05}, n=11),
            data={
                "max_option_staleness_minutes": 2,
                "max_exit_mark_staleness_minutes": 5,
            },
            backtest={"intrabar_1min": False},
        )
        assert trades.exit_price[0] == 1.05
        assert engine.results_are_reportable

    def test_fresh_exits_stay_reportable(self):
        engine, _, trades = _run(_frame([100] * 4), _quotes())
        assert trades.exit_reason[0] == "backtest_end"
        assert engine.stale_mark_exits == 0
        assert engine.results_are_reportable


class TestMissingClosingBar:
    """The first day's data stops at 09:45, long before the 15:55 close."""

    @pytest.mark.parametrize("side", [1, -1])
    @pytest.mark.parametrize("quotes, price", [
        (_quotes({14: 1.05}), 1.05),
        (_quotes({10: 1.05}, n=11), 1.05),  # too old to value it, still the newest
    ])
    def test_an_option_is_sold_at_that_days_last_print(self, side, quotes, price):
        frame = pd.concat([_frame([100] * 4), _frame([150] * 4, "2024-01-04 09:30")])
        frame["signal"] = [side] + [0] * 7
        engine, portfolio, trades = _run(
            frame, quotes,
            data={"max_option_staleness_minutes": 2, "max_exit_mark_staleness_minutes": 5},
            backtest={"intrabar_1min": False},
        )
        assert trades.exit_reason.tolist() == ["eod_close_missing_bar"]
        assert trades.exit_time[0] == frame.index[3]
        assert trades.exit_price[0] == price
        assert engine.eod_closes_missing_bar == engine.stale_mark_exits == 1
        assert not engine.results_are_reportable


class TestConfigIsUsedAsWritten:
    @pytest.mark.parametrize(
        "section, values, match",
        [
            ("exits", {"opposite_signal": "false"}, "exits.opposite_signal"),
            ("exits", {"eod_close": "no"}, "exits.eod_close"),
            ("exits", {"profit_target_pct": "10"}, "exits.profit_target_pct"),
            ("exits", {"profit_target_pct": True}, "exits.profit_target_pct"),
            ("costs", {"slippage_pct": "0.1"}, "costs.slippage_pct"),
        ],
    )
    def test_quoted_values_are_refused(self, section, values, match):
        with pytest.raises(ValueError, match=match):
            _run(_frame([100] * 4), **{section: values})

    @pytest.mark.parametrize(
        "window, match",
        [
            ({"entry_start_time": "15:55"}, "entry_start_time"),
            ({"entry_start_time": "15:50"}, "entry_start_time"),
            ({"entry_start_time": "15:46"}, "entry_start_time"),
            ({"entry_end_time": "09:00"}, "entry_end_time"),
        ],
    )
    def test_a_window_without_entries_is_refused(self, window, match):
        with pytest.raises(ValueError, match=match):
            _run(_frame([100] * 78), backtest=window)

    def test_the_last_usable_entry_window_still_trades(self):
        frame = _frame([100] * 78).assign(signal=0)
        frame.iloc[-3, frame.columns.get_loc("signal")] = 1
        _, _, trades = _run(frame, backtest={"entry_start_time": "15:45"})
        assert len(trades) == 1
        assert np.isfinite(trades.pnl).all()
