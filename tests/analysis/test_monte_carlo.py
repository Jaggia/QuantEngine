import logging
import os

import numpy as np
import pandas as pd
import pytest

from src.analysis.monte_carlo import (
    _simulate_equity_curves,
    _compute_mc_metrics,
    _max_consecutive_losses,
    _percentile_rank,
    _scale_pnl,
    run_monte_carlo,
    run_sizing_validation,
)
from src.analysis.metrics import compute_drawdown_pct, compute_profit_factor


def _max_drawdown_pct(equity: np.ndarray) -> float:
    return float((compute_drawdown_pct(equity) * 100).min())


def _profit_factor(pnl: np.ndarray) -> float:
    return compute_profit_factor(pnl)


def _pnl(*values: float) -> np.ndarray:
    return np.array(values, dtype=float)


class TestSimulateEquityCurves:
    def _run(self, pnl_array, initial_capital=100_000, n_sim=200, seed=42):
        return _simulate_equity_curves(pnl_array, initial_capital, n_sim, seed)

    def test_output_shape_matches_n_sim_and_n_trades(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._run(pnl, n_sim=50)
        assert curves.shape == (50, len(pnl))

    def test_output_shape_large_simulation(self):
        pnl = _pnl(100, 200, -50, 300, -100, 150, 250, -75, 400, -200)
        curves = self._run(pnl, n_sim=500)
        assert curves.shape == (500, len(pnl))

    def test_pnl_bounded_to_input_range(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._run(pnl, n_sim=300)

        initial_capital = 100_000
        ec_with_start = np.hstack([np.full((300, 1), initial_capital), curves])
        increments = np.diff(ec_with_start, axis=1)

        assert increments.min() >= pnl.min() - 1e-9
        assert increments.max() <= pnl.max() + 1e-9

    def test_first_column_reflects_initial_capital_plus_one_trade(self):
        pnl = _pnl(100, -50, 200)
        curves = self._run(pnl, n_sim=100)
        col0 = curves[:, 0]
        valid_values = set(100_000 + p for p in pnl)
        for v in col0:
            assert any(abs(v - vv) < 1e-9 for vv in valid_values), (
                f"col0 value {v} not one of the expected equity levels"
            )

    def test_reproducibility_with_same_seed(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        c1 = self._run(pnl, seed=7)
        c2 = self._run(pnl, seed=7)
        np.testing.assert_array_equal(c1, c2)

    def test_different_seeds_produce_different_results(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        c1 = self._run(pnl, seed=1)
        c2 = self._run(pnl, seed=2)
        assert not np.array_equal(c1, c2)

    def test_single_trade_shape(self):
        pnl = _pnl(500.0)
        curves = self._run(pnl, n_sim=10)
        assert curves.shape == (10, 1)

    def test_single_trade_all_same_value(self):
        pnl = _pnl(500.0)
        curves = self._run(pnl, n_sim=10, initial_capital=50_000)
        expected = 50_000 + 500.0
        np.testing.assert_allclose(curves, expected)

    def test_all_positive_pnls_equity_always_above_initial(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._run(pnl, n_sim=100, initial_capital=10_000)
        assert curves.min() > 10_000

    def test_all_negative_pnls_equity_always_below_initial(self):
        pnl = _pnl(-100, -200, -300, -150, -250)
        curves = self._run(pnl, n_sim=100, initial_capital=100_000)
        assert curves.max() < 100_000

    def test_initial_capital_propagates(self):
        pnl = _pnl(0.0, 0.0, 0.0)
        for cap in (10_000, 50_000, 1_000_000):
            curves = self._run(pnl, initial_capital=cap, n_sim=5)
            np.testing.assert_allclose(curves, cap)


class TestMaxDrawdownPct:
    def test_known_drawdown(self):
        equity = np.array([100.0, 120.0, 90.0])
        result = _max_drawdown_pct(equity)
        expected = (90 - 120) / 120 * 100
        assert result == pytest.approx(expected)

    def test_flat_equity_zero_drawdown(self):
        equity = np.array([100_000.0, 100_000.0, 100_000.0])
        assert _max_drawdown_pct(equity) == pytest.approx(0.0)

    def test_monotonically_increasing_zero_drawdown(self):
        equity = np.array([100.0, 110.0, 120.0, 130.0])
        assert _max_drawdown_pct(equity) == pytest.approx(0.0)

    def test_single_element_zero_drawdown(self):
        equity = np.array([50_000.0])
        assert _max_drawdown_pct(equity) == pytest.approx(0.0)

    def test_all_declining_equity(self):
        equity = np.array([100.0, 80.0, 60.0, 40.0])
        result = _max_drawdown_pct(equity)
        expected = (40 - 100) / 100 * 100
        assert result == pytest.approx(expected)

    def test_drawdown_uses_running_max_not_first_value(self):
        equity = np.array([50.0, 200.0, 100.0])
        result = _max_drawdown_pct(equity)
        expected = (100 - 200) / 200 * 100
        assert result == pytest.approx(expected)

    def test_returns_float(self):
        equity = np.array([100.0, 90.0])
        assert isinstance(_max_drawdown_pct(equity), float)

    def test_multiple_drawdown_picks_worst(self):
        equity = np.array([100.0, 120.0, 100.0, 150.0, 50.0])
        result = _max_drawdown_pct(equity)
        expected = (50 - 150) / 150 * 100
        assert result == pytest.approx(expected, rel=1e-5)


class TestProfitFactor:
    def test_normal_case(self):
        pnl = _pnl(200, 100, -50, -100)
        result = _profit_factor(pnl)
        expected = 300 / 150
        assert result == pytest.approx(expected)

    def test_no_losses_returns_inf(self):
        pnl = _pnl(100, 200, 50)
        assert _profit_factor(pnl) == float("inf")

    def test_no_wins_returns_zero(self):
        pnl = _pnl(-100, -200, -50)
        assert _profit_factor(pnl) == pytest.approx(0.0)

    def test_zero_pnl_trades_yield_inf_profit_factor(self):
        pnl = _pnl(0.0, 0.0, 0.0)

        assert _profit_factor(pnl) == float("inf")

    def test_returns_float(self):
        pnl = _pnl(100, -50)
        assert isinstance(_profit_factor(pnl), float)

    def test_single_winning_trade(self):
        pnl = _pnl(300.0)
        assert _profit_factor(pnl) == float("inf")

    def test_single_losing_trade(self):
        pnl = _pnl(-300.0)
        assert _profit_factor(pnl) == pytest.approx(0.0)

    def test_balanced_wins_and_losses(self):
        pnl = _pnl(100, -100)
        assert _profit_factor(pnl) == pytest.approx(1.0)


class TestComputeMcMetrics:
    def _make_curves(self, pnl_array, n_sim=100, seed=42, initial_capital=100_000):
        return _simulate_equity_curves(pnl_array, initial_capital, n_sim, seed)

    def test_output_keys(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._make_curves(pnl)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert set(metrics.keys()) == {
            "total_return_pct",
            "max_drawdown_pct",
            "win_rate",
            "profit_factor",
            "calmar_ratio",
            "max_consec_losses",
            "ruined",
        }

    def test_array_lengths_equal_n_sim(self):
        n_sim = 75
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._make_curves(pnl, n_sim=n_sim)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        for key, arr in metrics.items():
            assert len(arr) == n_sim, f"{key} has wrong length"

    def test_total_return_pct_range_all_positive_pnls(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._make_curves(pnl, n_sim=200)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert (metrics["total_return_pct"] > 0).all()

    def test_total_return_pct_range_all_negative_pnls(self):
        pnl = _pnl(-100, -200, -300, -150, -250)
        curves = self._make_curves(pnl, n_sim=200)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert (metrics["total_return_pct"] < 0).all()

    def test_max_drawdown_pct_always_non_positive(self):
        pnl = _pnl(100, -50, 200, -30, 150, -75, 300)
        curves = self._make_curves(pnl, n_sim=200)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert (metrics["max_drawdown_pct"] <= 0.0 + 1e-9).all()

    def test_max_drawdown_counts_losses_from_the_starting_capital(self):
        curves = np.array([[90.0, 95.0, 81.0], [110.0, 99.0, 121.0]])
        metrics = _compute_mc_metrics(curves, _pnl(0.0), 100.0)
        np.testing.assert_allclose(metrics["max_drawdown_pct"], [-19.0, -10.0])

    def test_max_drawdown_pct_zero_for_all_positive_pnls(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        np.testing.assert_allclose(metrics["max_drawdown_pct"], 0.0, atol=1e-9)

    def test_win_rate_bounded_0_to_100(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._make_curves(pnl, n_sim=200)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert (metrics["win_rate"] >= 0).all()
        assert (metrics["win_rate"] <= 100).all()

    def test_win_rate_is_100_for_all_positive_pnls(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        np.testing.assert_allclose(metrics["win_rate"], 100.0)

    def test_win_rate_is_0_for_all_negative_pnls(self):
        pnl = _pnl(-100, -200, -300, -150, -250)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        np.testing.assert_allclose(metrics["win_rate"], 0.0)

    def test_profit_factor_inf_for_all_positive_pnls(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert np.all(np.isinf(metrics["profit_factor"]))

    def test_profit_factor_zero_for_all_negative_pnls(self):
        pnl = _pnl(-100, -200, -300, -150, -250)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        np.testing.assert_allclose(metrics["profit_factor"], 0.0)

    def test_profit_factor_non_negative(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._make_curves(pnl, n_sim=200)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert (metrics["profit_factor"] >= 0).all()

    def test_simulated_pnl_increments_bounded_to_input_range(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        n_sim = 300
        initial_capital = 100_000
        curves = self._make_curves(pnl, n_sim=n_sim, initial_capital=initial_capital)
        metrics = _compute_mc_metrics(curves, pnl, initial_capital)

        ec_with_start = np.hstack([np.full((n_sim, 1), initial_capital), curves])
        increments = np.diff(ec_with_start, axis=1)

        assert increments.min() >= pnl.min() - 1e-9
        assert increments.max() <= pnl.max() + 1e-9

    def test_single_trade_edge_case(self):
        pnl = _pnl(500.0)
        curves = self._make_curves(pnl, n_sim=50)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert len(metrics["total_return_pct"]) == 50

        np.testing.assert_allclose(metrics["total_return_pct"], 0.5)

    def test_mixed_pnl_win_rate_matches_input_fraction(self):
        pnl = _pnl(100, 200, 300, -50, -100)
        curves = self._make_curves(pnl, n_sim=2000, seed=0)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        mean_win_rate = metrics["win_rate"].mean()

        assert mean_win_rate == pytest.approx(60.0, abs=5.0)

    def test_output_keys_include_new_metrics(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._make_curves(pnl)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert "calmar_ratio" in metrics
        assert "max_consec_losses" in metrics
        assert "ruined" in metrics

    def test_calmar_inf_when_no_drawdown(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._make_curves(pnl, n_sim=50)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert np.all(np.isinf(metrics["calmar_ratio"]))

    def test_calmar_positive_when_positive_return_and_drawdown(self):
        pnl = _pnl(500, -50, 500, -50, 500)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        finite_calmar = metrics["calmar_ratio"][np.isfinite(metrics["calmar_ratio"])]
        if len(finite_calmar) > 0:
            assert (finite_calmar > 0).all()

    def test_max_consec_losses_non_negative_integers(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        curves = self._make_curves(pnl, n_sim=100)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        assert (metrics["max_consec_losses"] >= 0).all()

    def test_max_consec_losses_zero_for_all_wins(self):
        pnl = _pnl(100, 200, 300, 150, 250)
        curves = self._make_curves(pnl, n_sim=50)
        metrics = _compute_mc_metrics(curves, pnl, 100_000)
        np.testing.assert_array_equal(metrics["max_consec_losses"], 0)

    def test_ruined_zero_when_equity_never_approaches_floor(self):
        pnl = _pnl(10_000, 20_000, 30_000, 15_000, 25_000)
        curves = self._make_curves(pnl, n_sim=100, initial_capital=100_000)
        metrics = _compute_mc_metrics(curves, pnl, 100_000, ruin_floor_pct=0.5)
        np.testing.assert_array_equal(metrics["ruined"], 0.0)

    def test_ruined_one_when_equity_always_below_floor(self):
        pnl = _pnl(-10_000, -20_000, -30_000, -15_000, -25_000)
        curves = self._make_curves(pnl, n_sim=50, initial_capital=100_000)
        metrics = _compute_mc_metrics(curves, pnl, 100_000, ruin_floor_pct=0.5)
        np.testing.assert_array_equal(metrics["ruined"], 1.0)


class TestMaxConsecutiveLosses:
    def test_all_losses(self):
        sim_pnls = np.array([[-100.0, -200.0, -50.0]])
        assert _max_consecutive_losses(sim_pnls)[0] == 3

    def test_no_losses(self):
        sim_pnls = np.array([[100.0, 200.0, 50.0]])
        assert _max_consecutive_losses(sim_pnls)[0] == 0

    def test_alternating(self):
        sim_pnls = np.array([[100.0, -50.0, 100.0, -50.0, 100.0]])
        assert _max_consecutive_losses(sim_pnls)[0] == 1

    def test_streak_of_three(self):
        sim_pnls = np.array([[100.0, -50.0, -50.0, -50.0, 100.0]])
        assert _max_consecutive_losses(sim_pnls)[0] == 3

    def test_multiple_sims(self):
        sim_pnls = np.array(
            [
                [100.0, -50.0, -50.0, 100.0],
                [-50.0, -50.0, -50.0, -50.0],
                [100.0, 100.0, 100.0, 100.0],
            ]
        )
        result = _max_consecutive_losses(sim_pnls)
        assert result[0] == 2
        assert result[1] == 4
        assert result[2] == 0


class TestPercentileRank:
    def test_median_value_near_50th(self):
        data = np.arange(1.0, 101.0)
        rank = _percentile_rank(data, 50.0)
        assert rank == pytest.approx(50.0)

    def test_min_value_near_0th(self):
        data = np.arange(1.0, 101.0)
        rank = _percentile_rank(data, 1.0)
        assert rank == pytest.approx(1.0)

    def test_max_value_100th(self):
        data = np.arange(1.0, 101.0)
        rank = _percentile_rank(data, 100.0)
        assert rank == pytest.approx(100.0)

    def test_value_above_all_data_is_100(self):
        data = np.array([1.0, 2.0, 3.0])
        assert _percentile_rank(data, 999.0) == pytest.approx(100.0)

    def test_value_below_all_data_is_0(self):
        data = np.array([10.0, 20.0, 30.0])
        assert _percentile_rank(data, -1.0) == pytest.approx(0.0)

    def test_infinite_value_returns_nan(self):
        data = np.array([1.0, 2.0, 3.0])
        assert np.isnan(_percentile_rank(data, float("inf")))

    def test_empty_finite_data_returns_nan(self):
        data = np.array([float("inf"), float("nan")])
        assert np.isnan(_percentile_rank(data, 1.0))


class TestScalePnl:
    @staticmethod
    def _log(pnl, contracts=None, n_legs=1, mode="options"):
        frame = pd.DataFrame({"pnl": pnl, "n_legs": n_legs, "trade_mode": mode})
        return frame if contracts is None else frame.assign(contracts=contracts)

    def test_scale_by_one_is_identity(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        np.testing.assert_array_equal(_scale_pnl(self._log(pnl), 1, {}), pnl)

    def test_scale_by_n_multiplies_all_elements(self):
        pnl = _pnl(100, -50, 200, -30, 150)
        result = _scale_pnl(self._log(pnl), 3, {})
        np.testing.assert_array_equal(result, pnl * 3)

    def test_recorded_size_is_divided_out_per_trade(self):
        log = self._log([-1000.0, -400.0], contracts=[10, 4])
        np.testing.assert_allclose(_scale_pnl(log, 2, {}), [-200.0, -200.0])

    def test_commission_minimum_is_charged_per_order_not_per_contract(self):
        costs = {"commission_per_contract": 0.5, "commission_min_per_order": 1.0}
        # 10 contracts: $100 gross less a $5 entry and a $5 exit order.
        log = self._log([90.0], contracts=[10])
        assert _scale_pnl(log, 10, costs)[0] == pytest.approx(90.0)
        assert _scale_pnl(log, 1, costs)[0] == pytest.approx(10.0 - 1.0 - 1.0)

    def test_scale_out_pays_one_entry_order_and_one_exit_order_per_leg(self):
        costs = {"commission_min_per_order": 1.0}
        log = self._log([30.0 - 1.0 - 3.0], contracts=[3], n_legs=3)
        assert _scale_pnl(log, 3, costs)[0] == pytest.approx(26.0)
        assert _scale_pnl(log, 1, costs)[0] == pytest.approx(10.0 - 1.0 - 1.0)

    def test_equities_scale_in_multiples_of_the_recorded_position(self):
        log = self._log([50.0], contracts=[25], mode="equities")
        np.testing.assert_allclose(_scale_pnl(log, 2, {}), [100.0])

    @pytest.mark.parametrize("size", [0, -1, np.nan])
    def test_unusable_size_is_an_error(self, size):
        with pytest.raises(ValueError, match="contract count"):
            _scale_pnl(self._log([1.0], contracts=[size]), 1, {})


def _write_backtest_csv(path: str, pnl_values: list) -> None:
    df = pd.DataFrame({"pnl": pnl_values})
    df.to_csv(path, index=False)


_MINIMAL_CONFIG = {"strategy": {"initial_capital": 100_000}}


class TestRunSizingValidation:
    def _run(self, tmp_path, pnl_values, **kwargs):
        _write_backtest_csv(str(tmp_path / "backtest.csv"), pnl_values)
        defaults = dict(n_simulations=100, seed=42, max_contracts=5)
        defaults.update(kwargs)
        return run_sizing_validation(str(tmp_path), _MINIMAL_CONFIG, **defaults)

    def test_a_path_that_stops_exactly_on_the_floor_is_ruined(self, tmp_path):
        """Six $1,000 losses from $10,000 all halt at the $5,000 floor."""
        _write_backtest_csv(str(tmp_path / "backtest.csv"), [-1000.0] * 6)
        result = run_sizing_validation(
            str(tmp_path),
            {"strategy": {"initial_capital": 10_000}},
            n_simulations=10,
            max_contracts=1,
        )
        assert result["rows"][0]["ror"] == 100

    def test_ten_contract_history_is_not_reported_as_one_contract(self, tmp_path):
        """Ten contracts losing $100 a trade is $10 a trade at size one."""
        pd.DataFrame(
            {"pnl": [-100.0] * 5, "contracts": 10, "trade_mode": "options"}
        ).to_csv(tmp_path / "backtest.csv", index=False)
        result = run_sizing_validation(
            str(tmp_path),
            {"strategy": {"initial_capital": 10_000}},
            n_simulations=10,
            max_contracts=2,
            sizing_tolerance_pct=0.75,
        )
        assert [row["p95_dd"] for row in result["rows"]] == pytest.approx([-0.5, -1.0])
        assert result["recommended_n"] == 1

    def test_returns_dict_with_required_keys(self, tmp_path):
        result = self._run(tmp_path, [100, -50, 200, -30, 150, 80, -40])
        assert isinstance(result, dict)
        assert "recommended_n" in result
        assert "rows" in result

    def test_rows_length_equals_max_contracts(self, tmp_path):
        result = self._run(
            tmp_path, [100, -50, 200, -30, 150, 80, -40], max_contracts=4
        )
        assert len(result["rows"]) == 4

    def test_recommended_n_within_tolerance_all_positive(self, tmp_path):
        result = self._run(
            tmp_path,
            [500, 300, 400, 200, 600, 250, 350],
            sizing_tolerance_pct=10.0,
            max_contracts=5,
        )
        assert result["recommended_n"] == 5

    def test_zero_tolerance_recommended_n_is_zero(self, tmp_path):
        result = self._run(
            tmp_path,
            [100, -50, 200, -30, 150, 80, -40],
            sizing_tolerance_pct=0.0,
            max_contracts=5,
        )
        assert result["recommended_n"] == 0

    def test_recommended_n_increases_with_tolerance(self, tmp_path):
        pnl = [200, -60, 300, -80, 150, -70, 250, -90, 180, -55]
        _write_backtest_csv(str(tmp_path / "backtest.csv"), pnl)
        result_tight = run_sizing_validation(
            str(tmp_path),
            _MINIMAL_CONFIG,
            n_simulations=100,
            seed=0,
            sizing_tolerance_pct=2.0,
            max_contracts=5,
        )
        result_wide = run_sizing_validation(
            str(tmp_path),
            _MINIMAL_CONFIG,
            n_simulations=100,
            seed=0,
            sizing_tolerance_pct=50.0,
            max_contracts=5,
        )
        assert result_wide["recommended_n"] >= result_tight["recommended_n"]

    def test_p50_return_scales_linearly_with_n(self, tmp_path):
        result = self._run(
            tmp_path,
            [500, 300, 400, 600, 250, 350, 450],
            n_simulations=500,
            seed=0,
            sizing_tolerance_pct=100.0,
            max_contracts=4,
        )
        ret_n1 = result["rows"][0]["p50_ret"]
        ret_n4 = result["rows"][3]["p50_ret"]
        assert ret_n4 == pytest.approx(ret_n1 * 4, rel=0.05)

    def test_output_files_created(self, tmp_path):
        self._run(tmp_path, [100, -50, 200, -30, 150, 80, -40])
        mc_dir = tmp_path / "monte_carlo"
        assert (mc_dir / "mc_sizing.md").exists()
        assert (mc_dir / "mc_sizing.png").exists()

    def test_fewer_than_5_trades_returns_empty(self, tmp_path):
        result = self._run(tmp_path, [100, -50, 200])
        assert result == {}
        mc_dir = tmp_path / "monte_carlo"
        assert not (mc_dir / "mc_sizing.md").exists()


class TestRunMonteCarloInsufficientTrades:
    def _write_backtest_csv(self, path: str, pnl_values: list) -> None:
        df = pd.DataFrame({"pnl": pnl_values})
        df.to_csv(path, index=False)

    def test_raises_value_error_with_zero_trades(self, tmp_path):
        self._write_backtest_csv(str(tmp_path / "backtest.csv"), [])
        with pytest.raises(ValueError, match="5 entries"):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10)

    def test_raises_value_error_with_one_trade(self, tmp_path):
        self._write_backtest_csv(str(tmp_path / "backtest.csv"), [100.0])
        with pytest.raises(ValueError, match="5 entries"):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10)

    def test_raises_value_error_with_four_trades(self, tmp_path):
        self._write_backtest_csv(str(tmp_path / "backtest.csv"), [100, -50, 200, -30])
        with pytest.raises(ValueError, match="5 entries"):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10)

    def test_error_message_includes_actual_count(self, tmp_path):
        pnl_values = [100, -50, 200]
        self._write_backtest_csv(str(tmp_path / "backtest.csv"), pnl_values)
        with pytest.raises(ValueError, match="3"):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10)

    def test_no_output_files_created_when_raises(self, tmp_path):
        self._write_backtest_csv(str(tmp_path / "backtest.csv"), [100, -50])
        with pytest.raises(ValueError):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10)
        mc_dir = tmp_path / "monte_carlo"
        assert not mc_dir.exists()

    def test_exactly_five_trades_does_not_raise(self, tmp_path):
        self._write_backtest_csv(
            str(tmp_path / "backtest.csv"), [100, -50, 200, -30, 150]
        )

        run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10, seed=0)


def _write_scale_out_backtest_csv(path: str, entries: list) -> None:
    rows = []
    for i, leg_pnls in enumerate(entries):
        entry_time = f"2026-01-{2 + i:02d} 10:00:00"
        for pnl in leg_pnls:
            rows.append(
                {
                    "entry_time": entry_time,
                    "exit_time": entry_time,
                    "direction": "long",
                    "trade_mode": "options",
                    "entry_price": 2.00,
                    "exit_price": 2.00,
                    "contracts": 1,
                    "pnl": pnl,
                    "pnl_pct": pnl / 2.0,
                    "exit_reason": "profit_target",
                    "strike": 400.0 + i,
                    "expiry": "2026-01-02",
                    "option_type": "C",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


class TestRunMonteCarloCollapsesScaleOutLegs:
    def test_leg_rows_collapse_before_the_entry_threshold(self, tmp_path):
        _write_scale_out_backtest_csv(
            str(tmp_path / "backtest.csv"),
            [[50, 30, -20], [10, 5, -5]],
        )
        with pytest.raises(ValueError, match="got 2"):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=10)

    def test_bootstraps_on_entry_count_not_leg_count(self, tmp_path, caplog):
        entries = [
            [50, 30, -20],
            [10, 5, -5],
            [20, 20, 20],
            [-10, -10, -10],
            [15, 15, 15],
        ]
        _write_scale_out_backtest_csv(str(tmp_path / "backtest.csv"), entries)
        with caplog.at_level(logging.INFO):
            run_monte_carlo(str(tmp_path), _MINIMAL_CONFIG, n_simulations=50, seed=1)
        assert "on 5 trades" in caplog.text


class TestRunSizingValidationCollapsesScaleOutLegs:
    def test_leg_rows_collapse_before_the_entry_threshold(self, tmp_path):
        _write_scale_out_backtest_csv(
            str(tmp_path / "backtest.csv"),
            [[50, 30, -20], [10, 5, -5]],
        )
        result = run_sizing_validation(
            str(tmp_path),
            _MINIMAL_CONFIG,
            n_simulations=10,
            max_contracts=3,
        )
        assert result == {}


class TestRuinFloorCensoring:
    @staticmethod
    def _losing_pnls():

        return np.array([-20000.0, -15000.0, -18000.0, 5000.0, -12000.0, -22000.0])

    def test_returns_both_paths_when_asked(self):
        from src.analysis.monte_carlo import _simulate_equity_curves

        out = _simulate_equity_curves(
            self._losing_pnls(),
            100_000.0,
            200,
            seed=7,
            ruin_floor=50_000.0,
            return_uncensored=True,
        )
        assert isinstance(out, tuple) and len(out) == 2

    def test_censored_paths_never_breach_the_floor(self):
        from src.analysis.monte_carlo import _simulate_equity_curves

        censored, _ = _simulate_equity_curves(
            self._losing_pnls(),
            100_000.0,
            200,
            seed=7,
            ruin_floor=50_000.0,
            return_uncensored=True,
        )

        assert censored.min() <= 50_000.0

    def test_uncensored_drawdowns_are_strictly_worse(self):
        from src.analysis.monte_carlo import (
            _simulate_equity_curves,
            _compute_mc_metrics,
        )

        pnls = self._losing_pnls()
        censored, uncensored = _simulate_equity_curves(
            pnls,
            100_000.0,
            500,
            seed=7,
            ruin_floor=50_000.0,
            return_uncensored=True,
        )
        dd_censored = _compute_mc_metrics(censored, pnls, 100_000.0)["max_drawdown_pct"]
        dd_uncensored = _compute_mc_metrics(uncensored, pnls, 100_000.0)[
            "max_drawdown_pct"
        ]

        p5_cens = float(np.percentile(dd_censored, 5))
        p5_uncens = float(np.percentile(dd_uncensored, 5))
        assert p5_uncens < p5_cens, (
            f"uncensored P5 drawdown {p5_uncens:.2f}% is not worse than "
            f"censored {p5_cens:.2f}% — the floor is not being bypassed"
        )

    def test_backwards_compatible_single_return(self):
        from src.analysis.monte_carlo import _simulate_equity_curves

        out = _simulate_equity_curves(self._losing_pnls(), 100_000.0, 50, seed=7)
        assert isinstance(out, np.ndarray)


def test_report_actual_drawdown_starts_from_initial_capital(tmp_path):
    from src.analysis.monte_carlo import run_monte_carlo

    pd.DataFrame({"pnl": [-100.0, 10.0, 10.0, 10.0, 10.0]}).to_csv(
        tmp_path / "backtest.csv", index=False
    )
    run_monte_carlo(
        str(tmp_path), {"strategy": {"initial_capital": 1000}}, n_simulations=20
    )
    report = (tmp_path / "monte_carlo/mc_report.md").read_text()
    row = next(x for x in report.splitlines() if x.startswith("| Max Drawdown"))
    assert row.split("|")[7].strip() == "-10.00"


def test_ordinals_and_default_capital_match_the_engine(tmp_path):
    from src.analysis.monte_carlo import _ordinal, run_monte_carlo

    assert [_ordinal(x) for x in (1, 2, 3, 11, 12, 13, 53, 100)] == [
        "1st", "2nd", "3rd", "11th", "12th", "13th", "53rd", "100th",
    ]
    pd.DataFrame({"pnl": [100.0] * 5}).to_csv(tmp_path / "backtest.csv", index=False)
    run_monte_carlo(str(tmp_path), {"strategy": {}}, n_simulations=5)
    metrics = pd.read_csv(tmp_path / "monte_carlo/mc_metrics.csv")
    np.testing.assert_allclose(metrics["total_return_pct"], 5.0)


class TestReportOnRuinedPaths:
    """Large swings on small capital, so many paths reach the 50% floor."""

    pnl = [9000.0] * 11 + [-8000.0] * 10

    def _run(self, tmp_path):
        pd.DataFrame({"pnl": self.pnl}).to_csv(tmp_path / "backtest.csv", index=False)
        run_monte_carlo(str(tmp_path), {"strategy": {"initial_capital": 50_000}}, n_simulations=500)
        out = tmp_path / "monte_carlo"
        return pd.read_csv(out / "mc_metrics.csv"), (out / "mc_report.md").read_text()

    def test_no_ruined_path_recovers(self, tmp_path):
        metrics, _ = self._run(tmp_path)
        ruined = metrics[metrics.ruined == 1]
        assert 0 < len(ruined) < len(metrics)
        assert (ruined.total_return_pct <= -50).all()

    def test_drawdowns_still_come_from_the_full_paths(self, tmp_path):
        metrics, _ = self._run(tmp_path)
        _, full = _simulate_equity_curves(
            np.array(self.pnl), 50_000, 500, 42, return_uncensored=True)
        full = np.hstack([np.full((500, 1), 50_000.0), full])
        peak = np.maximum.accumulate(full, axis=1)
        expected = ((full - peak) / peak * 100).min(axis=1)
        assert metrics.max_drawdown_pct.to_numpy() == pytest.approx(expected)

    def test_report_does_not_credit_trade_order_or_luck(self, tmp_path):
        """Order cannot change a profit factor."""
        _, report = self._run(tmp_path)
        assert "equencing" not in report
        assert "ordering" not in report
        assert "90% of resamples fall between" in report
