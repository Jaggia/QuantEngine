import numpy as np
import pandas as pd
import pytest

from src.analysis.metrics import (
    collapse_scale_out_legs,
    compute_metrics,
    compute_buy_hold_benchmark,
    save_report_md,
    _capm_metrics,
)


def _trade_log(pnls: list[float], pnl_pcts: list[float] | None = None) -> pd.DataFrame:
    if pnl_pcts is None:
        pnl_pcts = [p / 100.0 for p in pnls]
    return pd.DataFrame({"pnl": pnls, "pnl_pct": pnl_pcts})


def _equity_curve(values: list[float], start: str = "2025-01-02") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(values), freq="D", tz="America/New_York")
    return pd.DataFrame({"equity": values}, index=idx)


class TestEmptyTradeLog:
    def test_returns_total_trades_only(self):
        metrics = compute_metrics(_trade_log([]), _equity_curve([100_000]))
        assert metrics == {"total_trades": 0}


class TestTradeStatistics:
    def setup_method(self):

        self.trades = _trade_log(
            [200, 100, 150, -50, -100], [2.0, 1.0, 1.5, -0.5, -1.0]
        )
        self.m = compute_metrics(self.trades, pd.DataFrame())

    def test_total_trades(self):
        assert self.m["total_trades"] == 5

    def test_winning_and_losing_counts(self):
        assert self.m["winning_trades"] == 3
        assert self.m["losing_trades"] == 2

    def test_win_rate(self):
        assert self.m["win_rate"] == pytest.approx(60.0)

    def test_avg_win(self):
        assert self.m["avg_win"] == pytest.approx(round((200 + 100 + 150) / 3, 2))

    def test_avg_loss(self):
        assert self.m["avg_loss"] == pytest.approx(round((-50 + -100) / 2, 2))

    def test_total_pnl(self):
        assert self.m["total_pnl"] == pytest.approx(
            round(200 + 100 + 150 - 50 - 100, 2)
        )

    def test_avg_pnl_pct(self):
        expected = round((2.0 + 1.0 + 1.5 - 0.5 - 1.0) / 5, 2)
        assert self.m["avg_pnl_pct"] == pytest.approx(expected)

    def test_profit_factor(self):
        gross_profit = 200 + 100 + 150
        gross_loss = 50 + 100
        assert self.m["profit_factor"] == pytest.approx(
            round(gross_profit / gross_loss, 2)
        )


class TestProfitFactorEdgeCases:
    def test_no_losses_capped(self):
        trades = _trade_log([100, 200, 50])
        m = compute_metrics(trades, pd.DataFrame())
        assert m["profit_factor"] == 999.99

    def test_all_losses_yields_zero_profit_factor(self):
        trades = _trade_log([-100, -200])
        m = compute_metrics(trades, pd.DataFrame())

        assert m["profit_factor"] == pytest.approx(0.0)


class TestExitReasons:
    def test_exit_reason_counts(self):
        trades = _trade_log([100, -50, 200, -30, 150])
        trades["exit_reason"] = [
            "profit_target",
            "stop_loss",
            "profit_target",
            "stop_loss",
            "eod",
        ]
        m = compute_metrics(trades, pd.DataFrame())
        assert m["exit_reasons"]["profit_target"] == 2
        assert m["exit_reasons"]["stop_loss"] == 2
        assert m["exit_reasons"]["eod"] == 1

    def test_no_exit_reason_column_ok(self):
        trades = _trade_log([100])
        m = compute_metrics(trades, pd.DataFrame())
        assert "exit_reasons" not in m


class TestEquityCurveStatistics:
    def test_final_equity_and_total_return(self):
        trades = _trade_log([100])
        equity = _equity_curve([100_000, 105_000])
        m = compute_metrics(trades, equity)
        assert m["final_equity"] == pytest.approx(105_000.0)
        assert m["total_return_pct"] == pytest.approx(5.0)

    def test_max_drawdown_flat_is_zero(self):
        trades = _trade_log([100])
        equity = _equity_curve([100_000, 100_000, 100_000])
        m = compute_metrics(trades, equity)
        assert m["max_drawdown_pct"] == pytest.approx(0.0)

    def test_max_drawdown_known_value(self):
        trades = _trade_log([100])
        equity = _equity_curve([100, 120, 90])
        m = compute_metrics(trades, equity)
        expected = round((90 - 120) / 120 * 100, 2)
        assert m["max_drawdown_pct"] == pytest.approx(expected)

    def test_sharpe_nonzero_for_trending_equity(self):
        trades = _trade_log([100])

        values = [100_000 * (1.01**i) for i in range(90)]
        equity = _equity_curve(values)
        m = compute_metrics(trades, equity)
        assert m["sharpe_ratio"] > 0

    def test_sharpe_none_when_insufficient_months(self):
        trades = _trade_log([0])
        equity = _equity_curve([100_000, 100_000, 100_000, 100_000])
        m = compute_metrics(trades, equity)
        assert m["sharpe_ratio"] is None

    def test_sortino_inf_when_no_down_days(self):
        trades = _trade_log([100])

        values = [100_000 * (1.005**i) for i in range(90)]
        equity = _equity_curve(values)
        m = compute_metrics(trades, equity)
        assert m["sortino_ratio"] == float("inf")

    def test_empty_equity_curve_skips_equity_metrics(self):
        trades = _trade_log([100])
        m = compute_metrics(trades, pd.DataFrame())
        assert "sharpe_ratio" not in m
        assert "max_drawdown_pct" not in m
        assert "final_equity" not in m


class TestSharpeAndSortinoNumericValues:
    def test_sharpe_exact_value_known_returns(self):
        trades = _trade_log([100])

        dec_days = pd.date_range(
            "2024-12-31", "2024-12-31", freq="D", tz="America/New_York"
        )
        jan_days = pd.date_range(
            "2025-01-01", "2025-01-31", freq="D", tz="America/New_York"
        )
        feb_days = pd.date_range(
            "2025-02-01", "2025-02-28", freq="D", tz="America/New_York"
        )
        idx = dec_days.union(jan_days).union(feb_days)
        values = (
            [100_000.0] * len(dec_days)
            + [110_000.0] * len(jan_days)
            + [115_500.0] * len(feb_days)
        )
        equity = pd.DataFrame({"equity": values}, index=idx)

        m = compute_metrics(trades, equity)

        assert m["sharpe_ratio"] == pytest.approx(7.19, abs=0.01)

    @pytest.mark.parametrize("growth", [1.0, 1.01])
    def test_sharpe_is_undefined_without_variation(self, growth):
        months = pd.date_range("2024-12-31", periods=13, freq="ME", tz="America/New_York")
        equity = pd.DataFrame({"equity": 100_000 * growth ** np.arange(13)}, index=months)
        assert compute_metrics(_trade_log([100]), equity)["sharpe_ratio"] is None

    @pytest.mark.parametrize("final", [0.0, -20_000.0])
    def test_no_annual_return_after_losing_everything(self, final):
        m = compute_metrics(_trade_log([-100]), _equity_curve([100_000, 50_000, final]))
        assert m["total_return_pct"] <= -100
        assert m["annualized_return_pct"] is None
        assert m["calmar_ratio"] is None

    def test_sortino_exact_value_mixed_returns(self):
        trades = _trade_log([100])

        dec_days = pd.date_range(
            "2024-12-31", "2024-12-31", freq="D", tz="America/New_York"
        )
        jan_days = pd.date_range(
            "2025-01-01", "2025-01-31", freq="D", tz="America/New_York"
        )
        feb_days = pd.date_range(
            "2025-02-01", "2025-02-28", freq="D", tz="America/New_York"
        )
        mar_days = pd.date_range(
            "2025-03-01", "2025-03-31", freq="D", tz="America/New_York"
        )
        idx = dec_days.union(jan_days).union(feb_days).union(mar_days)

        values = (
            [100_000.0] * len(dec_days)
            + [110_000.0] * len(jan_days)
            + [104_500.0] * len(feb_days)
            + [107_635.0] * len(mar_days)
        )
        equity = pd.DataFrame({"equity": values}, index=idx)

        m = compute_metrics(trades, equity)

        assert m["sortino_ratio"] == pytest.approx(0.87, abs=0.01)

    def test_sortino_finite_with_mixed_returns(self):
        trades = _trade_log([100])

        jan_days = pd.date_range(
            "2025-01-02", "2025-01-31", freq="D", tz="America/New_York"
        )
        feb_days = pd.date_range(
            "2025-02-01", "2025-02-28", freq="D", tz="America/New_York"
        )
        mar_days = pd.date_range(
            "2025-03-01", "2025-03-31", freq="D", tz="America/New_York"
        )
        apr_days = pd.date_range(
            "2025-04-01", "2025-04-30", freq="D", tz="America/New_York"
        )
        idx = jan_days.union(feb_days).union(mar_days).union(apr_days)
        values = (
            [100_000.0] * len(jan_days)
            + [108_000.0] * len(feb_days)
            + [102_000.0] * len(mar_days)
            + [110_000.0] * len(apr_days)
        )
        equity = pd.DataFrame({"equity": values}, index=idx)

        m = compute_metrics(trades, equity)

        assert 0 < m["sortino_ratio"] < float("inf")


def _equity_curve_exact_span(values: list[float], start: str, end: str) -> pd.DataFrame:
    idx = [
        pd.Timestamp(start, tz="America/New_York"),
        pd.Timestamp(start, tz="America/New_York") + pd.Timedelta(days=1),
        pd.Timestamp(end, tz="America/New_York"),
    ]
    return pd.DataFrame({"equity": values}, index=idx)


class TestCalmarRatio:
    def test_known_values(self):
        trades = _trade_log([100])
        equity = _equity_curve_exact_span([100, 110, 105], "2025-01-01", "2026-01-01")
        m = compute_metrics(trades, equity)

        assert m["annualized_return_pct"] == pytest.approx(m["total_return_pct"])
        expected = round(5.0 / abs(round((105 - 110) / 110 * 100, 2)), 2)
        assert m["calmar_ratio"] == pytest.approx(expected)

    def test_inf_when_no_drawdown(self):
        trades = _trade_log([100])
        equity = _equity_curve([100_000, 100_000, 110_000])
        m = compute_metrics(trades, equity)
        assert m["calmar_ratio"] == float("inf")

    def test_negative_return_with_drawdown(self):
        trades = _trade_log([-100])
        equity = _equity_curve_exact_span(
            [100_000, 100_000, 90_000], "2025-01-01", "2026-01-01"
        )
        m = compute_metrics(trades, equity)

        assert m["annualized_return_pct"] == pytest.approx(m["total_return_pct"])
        assert m["calmar_ratio"] == pytest.approx(-1.0)

    def test_absent_without_equity_curve(self):
        trades = _trade_log([100])
        m = compute_metrics(trades, pd.DataFrame())
        assert "calmar_ratio" not in m

    def test_annualized_return_compounds_over_a_multi_year_window(self):
        trades = _trade_log([100])

        equity = _equity_curve_exact_span(
            [100_000, 100_000, 121_000], "2024-01-01", "2026-01-01"
        )
        m = compute_metrics(trades, equity)
        assert m["total_return_pct"] == pytest.approx(21.0)
        assert m["annualized_return_pct"] == pytest.approx(10.0, abs=0.05)
        assert m["annualized_return_pct"] < m["total_return_pct"]


class TestBuyHoldBenchmark:
    def _price_series(self, prices: list[float]) -> pd.Series:
        idx = pd.date_range("2025-01-02", periods=len(prices), freq="D")
        return pd.Series(prices, index=idx)

    def test_empty_series_returns_empty_dict(self):
        assert (
            compute_buy_hold_benchmark(pd.Series([], dtype=float), 100_000, 105_000)
            == {}
        )

    def test_single_bar_returns_empty_dict(self):
        assert (
            compute_buy_hold_benchmark(self._price_series([500.0]), 100_000, 105_000)
            == {}
        )

    def test_known_values_with_first_trade_price(self):
        prices = self._price_series([400.0, 500.0])
        result = compute_buy_hold_benchmark(
            prices, 100_000, 130_000, first_trade_price=400.0
        )
        assert result["bh_return_usd"] == pytest.approx(25_000.0)
        assert result["bh_return_pct"] == pytest.approx(25.0)
        assert result["bh_outperformance_usd"] == pytest.approx(
            130_000 - (100_000 + 25_000)
        )

    def test_fallback_uses_first_bar_when_no_first_trade_price(self):
        prices = self._price_series([400.0, 500.0])
        result = compute_buy_hold_benchmark(prices, 100_000, 130_000)
        assert result["bh_return_usd"] == pytest.approx(25_000.0)
        assert result["bh_return_pct"] == pytest.approx(25.0)

    def test_negative_bh_return(self):
        prices = self._price_series([500.0, 400.0])
        result = compute_buy_hold_benchmark(
            prices, 100_000, 98_000, first_trade_price=500.0
        )
        assert result["bh_return_usd"] == pytest.approx(-20_000.0)
        assert result["bh_return_pct"] == pytest.approx(-20.0)
        assert result["bh_outperformance_usd"] == pytest.approx(
            98_000 - (100_000 - 20_000)
        )


class TestCAPMMetrics:
    def _monthly_returns(
        self, returns: list[float], start: str = "2024-12-31"
    ) -> pd.Series:
        idx = pd.date_range(start, periods=len(returns), freq="ME")
        return pd.Series(returns, index=idx)

    def _benchmark_prices(
        self, prices: list[float], start: str = "2024-12-31"
    ) -> pd.Series:
        idx = pd.date_range(start, periods=len(prices), freq="ME")
        return pd.Series(prices, index=idx)

    def test_beta_one_for_identical_returns(self):
        returns = self._monthly_returns([0.05, 0.03, -0.02, 0.04, -0.01])
        capm = _capm_metrics(returns, returns)
        assert capm["beta"] == pytest.approx(1.0, abs=0.001)
        assert capm["jensen_alpha"] == pytest.approx(0.0, abs=1e-6)
        assert capm["correlation"] == pytest.approx(1.0, abs=0.001)

    def test_beta_zero_for_uncorrelated_returns(self):

        strat = self._monthly_returns([0.01, -0.01, 0.01, -0.01, 0.01])
        bench = self._monthly_returns([0.02, 0.02, 0.02, 0.02, 0.02])
        capm = _capm_metrics(strat, bench)

        assert capm == {}

    def test_beta_negative_for_inverse_correlation(self):
        strat = self._monthly_returns([-0.05, 0.03, -0.02, 0.04, -0.01])
        bench = self._monthly_returns([0.05, -0.03, 0.02, -0.04, 0.01])
        capm = _capm_metrics(strat, bench)
        assert capm["beta"] == pytest.approx(-1.0, abs=0.01)
        assert capm["correlation"] == pytest.approx(-1.0, abs=0.01)

    def test_jensen_alpha_positive_for_outperformance(self):

        bench_rets = [0.04, 0.02, -0.01, 0.03, -0.02]
        strat_rets = [r + 0.01 for r in bench_rets]
        strat = self._monthly_returns(strat_rets)
        bench = self._monthly_returns(bench_rets)
        capm = _capm_metrics(strat, bench)
        assert capm["jensen_alpha"] > 0
        assert capm["jensen_alpha"] == pytest.approx(0.01, abs=0.001)

    def test_treynor_ratio_excess_return_per_beta(self):
        bench_rets = [0.04, 0.02, -0.01, 0.03, 0.05]
        strat_rets = [0.08, 0.04, -0.02, 0.06, 0.10]
        strat = self._monthly_returns(strat_rets)
        bench = self._monthly_returns(bench_rets)
        capm = _capm_metrics(strat, bench)
        assert "treynor_ratio" in capm
        assert capm["treynor_ratio"] is not None

    def test_insufficient_data_returns_empty(self):
        strat = self._monthly_returns([0.01, 0.02])
        bench = self._monthly_returns([0.03, 0.01])
        capm = _capm_metrics(strat, bench)
        assert capm == {}

    def test_compute_metrics_with_benchmark_prices(self):
        trades = _trade_log([100])

        values = [100_000 * (1.005**i) for i in range(120)]
        equity = _equity_curve(values)

        bench_idx = pd.date_range(
            "2024-12-30", periods=120, freq="D", tz="America/New_York"
        )
        bench_prices = pd.Series(
            [500 * (1.003**i) for i in range(120)], index=bench_idx
        )
        m = compute_metrics(trades, equity, benchmark_prices=bench_prices)
        assert "beta" in m
        assert "jensen_alpha" in m
        assert "correlation" in m
        assert "treynor_ratio" in m

    def test_compute_metrics_without_benchmark_prices(self):
        trades = _trade_log([100])
        equity = _equity_curve([100_000 * (1.01**i) for i in range(90)])
        m = compute_metrics(trades, equity)
        assert "beta" not in m
        assert "jensen_alpha" not in m

    def test_empty_benchmark_prices(self):
        trades = _trade_log([100])
        equity = _equity_curve([100_000 * (1.01**i) for i in range(90)])
        m = compute_metrics(trades, equity, benchmark_prices=pd.Series(dtype=float))
        assert "beta" not in m


class TestResultsPathsAreRepoAnchored:
    def test_resolve_results_path_anchors_relative_paths(self):
        from src.analysis.metrics import resolve_results_path, repo_root
        import os

        resolved = resolve_results_path("results/backtest.csv")
        assert os.path.isabs(resolved)
        assert resolved.startswith(repo_root())

    def test_resolve_results_path_leaves_absolute_paths_alone(self):
        from src.analysis.metrics import resolve_results_path

        assert resolve_results_path("/tmp/x/backtest.csv") == "/tmp/x/backtest.csv"


class TestReportEntryFillCoverage:
    def test_entry_guard_skips_are_reported_separately(self, tmp_path):
        path = tmp_path / "report.md"
        save_report_md(
            {"total_trades": 1},
            {"strategy": {"trade_mode": "options", "initial_capital": 100_000}},
            "2026-01-01 to 2026-01-02",
            str(path),
            entry_fill_stats={
                "entry_attempts": 3,
                "entries_skipped_no_price": 1,
                "entries_skipped_entry_guard": 1,
                "skip_rate_pct": 33.3,
                "results_are_reportable": True,
            },
        )

        text = path.read_text()
        assert "| Filled | 1 |" in text
        assert "| Skipped (strike not in options cache) | 1 |" in text
        assert "| Skipped (entry guard) | 1 |" in text


class TestTradeSharpeAndPsrCharacterization:
    def _metrics(self):
        trades = _trade_log([100, -50, 200], pnl_pcts=[1.0, -0.5, 2.0])
        equity = _equity_curve([100_000, 110_000, 105_000, 125_000], start="2026-01-02")
        return compute_metrics(trades, equity)

    def test_trades_per_year(self):
        assert self._metrics()["trades_per_year"] == pytest.approx(365.0, abs=1e-9)

    def test_trade_sharpe_pinned_ddof0_unaffected_by_refactor(self):
        assert self._metrics()["trade_sharpe"] == pytest.approx(15.5, abs=1e-9)

    def test_psr_pinned_ddof1(self):
        assert self._metrics()["psr"] == pytest.approx(0.7876, abs=1e-9)

    def test_dsr_absent_without_n_trials_or_context(self):
        m = self._metrics()
        assert "dsr" not in m
        assert "dsr_status" not in m

    def test_psr_available_without_equity_curve(self):
        trades = _trade_log([100, -50, 200], pnl_pcts=[1.0, -0.5, 2.0])
        m = compute_metrics(trades, pd.DataFrame())
        assert "psr" in m
        assert "trade_sharpe" not in m


class TestReportFormattingCharacterization:
    def test_psr_still_appears_in_ordinary_report(self, tmp_path):
        path = tmp_path / "report.md"
        trades = _trade_log([100, -50, 200], pnl_pcts=[1.0, -0.5, 2.0])
        equity = _equity_curve([100_000, 110_000, 105_000, 125_000], start="2026-01-02")
        save_report_md(
            compute_metrics(trades, equity),
            {"strategy": {"initial_capital": 100_000}},
            "2026-01-02 to 2026-01-05",
            str(path),
        )
        assert "| Probabilistic Sharpe (PSR) | 0.79 |" in path.read_text()
        assert "Deflated Sharpe (DSR)" not in path.read_text()

    def test_psr_and_dsr_rows_absent_without_equity_curve_sharpe(self, tmp_path):
        path = tmp_path / "report.md"
        trades = _trade_log([100], pnl_pcts=[1.0])
        equity = _equity_curve([100_000, 101_000], start="2026-01-02")
        metrics = compute_metrics(trades, equity)

        save_report_md(
            metrics,
            {"strategy": {"trade_mode": "options", "initial_capital": 100_000}},
            "2026-01-02 to 2026-01-03",
            str(path),
        )
        text = path.read_text()
        assert "Probabilistic Sharpe (PSR)" not in text
        assert "Deflated Sharpe (DSR)" not in text


def _scale_out_leg(
    entry_time,
    entry_price,
    pnl,
    pnl_pct,
    exit_reason,
    exit_time=None,
    strike=400.0,
    expiry="2026-01-02",
    option_type="C",
):
    return {
        "entry_time": pd.Timestamp(entry_time, tz="America/New_York"),
        "exit_time": pd.Timestamp(exit_time or entry_time, tz="America/New_York"),
        "direction": "long",
        "trade_mode": "options",
        "entry_price": entry_price,
        "exit_price": entry_price,
        "contracts": 1,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "exit_reason": exit_reason,
        "strike": strike,
        "expiry": expiry,
        "option_type": option_type,
        "delta": 0.5,
        "gamma": 0.1,
        "theta": -0.05,
        "vega": 0.2,
    }


def _three_leg_scale_out_trade_log() -> pd.DataFrame:
    rows = [
        _scale_out_leg("2026-01-02 10:00", 2.00, 50.0, 25.0, "profit_target"),
        _scale_out_leg("2026-01-02 10:00", 2.00, 30.0, 15.0, "profit_target"),
        _scale_out_leg("2026-01-02 10:00", 2.00, -20.0, -10.0, "stop_loss"),
        _scale_out_leg(
            "2026-01-02 11:00", 2.00, 10.0, 5.0, "profit_target", strike=410.0
        ),
    ]
    return pd.DataFrame(rows)


class TestCollapseScaleOutLegs:
    def test_collapses_legs_sharing_entry_identity(self):
        collapsed = collapse_scale_out_legs(_three_leg_scale_out_trade_log())
        assert len(collapsed) == 2

    def test_sums_pnl_and_contracts_across_legs(self):
        collapsed = collapse_scale_out_legs(_three_leg_scale_out_trade_log())
        scaled_row = collapsed[collapsed["n_legs"] == 3].iloc[0]
        assert scaled_row["pnl"] == pytest.approx(60.0)
        assert scaled_row["contracts"] == pytest.approx(3.0)

    def test_recomputes_pnl_pct_from_total_entry_notional(self):
        collapsed = collapse_scale_out_legs(_three_leg_scale_out_trade_log())
        scaled_row = collapsed[collapsed["n_legs"] == 3].iloc[0]

        assert scaled_row["pnl_pct"] == pytest.approx(10.0)

    def test_ordinary_single_leg_entry_untouched(self):
        collapsed = collapse_scale_out_legs(_three_leg_scale_out_trade_log())
        single_row = collapsed[collapsed["n_legs"] == 1].iloc[0]
        assert single_row["pnl"] == pytest.approx(10.0)
        assert single_row["pnl_pct"] == pytest.approx(5.0)

    def test_exit_reason_and_exit_time_come_from_last_closing_leg(self):
        rows = [
            _scale_out_leg(
                "2026-01-02 10:00",
                2.00,
                50.0,
                25.0,
                "profit_target",
                exit_time="2026-01-02 10:05",
            ),
            _scale_out_leg(
                "2026-01-02 10:00",
                2.00,
                -20.0,
                -10.0,
                "stop_loss",
                exit_time="2026-01-02 10:20",
            ),
        ]
        collapsed = collapse_scale_out_legs(pd.DataFrame(rows))
        assert len(collapsed) == 1
        assert collapsed.iloc[0]["exit_reason"] == "stop_loss"
        assert collapsed.iloc[0]["exit_time"] == pd.Timestamp(
            "2026-01-02 10:20", tz="America/New_York"
        )

    def test_empty_trade_log_returns_empty(self):
        empty = pd.DataFrame(columns=["pnl", "pnl_pct"])
        collapsed = collapse_scale_out_legs(empty)
        assert collapsed.empty

    def test_missing_entry_identity_columns_is_a_no_op(self):
        minimal = pd.DataFrame({"pnl": [10.0, -5.0, 20.0], "pnl_pct": [1.0, -0.5, 2.0]})
        collapsed = collapse_scale_out_legs(minimal)
        assert len(collapsed) == 3
        assert (collapsed["n_legs"] == 1).all()

    def test_two_different_entries_at_the_same_timestamp_are_not_merged(self):
        rows = [
            _scale_out_leg(
                "2026-01-02 10:00", 2.00, 50.0, 25.0, "profit_target", strike=400.0
            ),
            _scale_out_leg(
                "2026-01-02 10:00", 1.00, -10.0, -10.0, "stop_loss", strike=410.0
            ),
        ]
        collapsed = collapse_scale_out_legs(pd.DataFrame(rows))
        assert len(collapsed) == 2


class TestComputeMetricsUsesEntryLevelStats:
    def _metrics(self):
        trades = _three_leg_scale_out_trade_log()
        equity = _equity_curve([100_000, 100_060, 100_070], start="2026-01-02")
        return compute_metrics(trades, equity)

    def test_total_trades_is_entry_level(self):

        assert self._metrics()["total_trades"] == 2

    def test_win_rate_is_entry_level(self):

        assert self._metrics()["win_rate"] == pytest.approx(100.0)

    def test_profit_factor_is_entry_level(self):

        assert self._metrics()["profit_factor"] == pytest.approx(999.99)

    def test_leg_level_secondary_metrics_present_and_distinct(self):
        m = self._metrics()
        assert m["leg_total_trades"] == 4
        assert m["leg_winning_trades"] == 3
        assert m["leg_losing_trades"] == 1
        assert m["leg_win_rate"] == pytest.approx(75.0)
        assert m["leg_profit_factor"] == pytest.approx(4.5)

        assert m["winning_trades"] == 2
        assert m["losing_trades"] == 0

    def test_no_leg_level_block_without_scale_out(self):
        trades = _trade_log([100, -50, 200], pnl_pcts=[1.0, -0.5, 2.0])
        m = compute_metrics(trades, pd.DataFrame())
        assert "leg_total_trades" not in m

    def test_trades_per_year_and_trade_sharpe_use_entry_count(self):
        m = self._metrics()

        assert m["trades_per_year"] is not None

        assert "trade_sharpe" in m


def test_entry_with_an_unknown_leg_is_left_out_whole(caplog):
    """Two known legs are not the result of a three-leg entry."""
    log = _three_leg_scale_out_trade_log()
    whole = collapse_scale_out_legs(log)
    assert whole["n_legs"].tolist() == [3, 1]
    log["pnl"] = log["pnl"].astype(float)
    log.loc[1, "pnl"] = np.nan
    collapsed = collapse_scale_out_legs(log)
    assert collapsed["entry_time"].tolist() == whole["entry_time"].tolist()[1:]
    assert collapsed["pnl"].tolist() == whole["pnl"].tolist()[1:]
    assert "unknown result" in caplog.text
    assert collapse_scale_out_legs(log.iloc[:3]).empty


def test_unknown_results_without_entry_columns_are_left_out():
    collapsed = collapse_scale_out_legs(pd.DataFrame({"pnl": [1.0, np.nan, 3.0]}))
    assert collapsed["pnl"].tolist() == [1.0, 3.0]
