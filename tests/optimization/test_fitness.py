from src.optimization.fitness import (
    compute_fitness,
    fitness_breakdown,
    MIN_IS_TRADES,
)


class TestComputeFitness:
    def test_zero_trades_returns_zero(self):
        is_m = {"total_trades": 0, "trade_sharpe": 0.0}
        assert compute_fitness(is_m) == 0.0

    def test_positive_sharpe_no_penalty(self):
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": 1.0}
        f = compute_fitness(is_m)
        assert f == pytest_approx(1.0)

    def test_negative_is_sharpe_floored_at_zero(self):
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": -1.0}
        f = compute_fitness(is_m)
        assert f == 0.0

    def test_trade_count_penalty(self):
        is_m = {"total_trades": 25, "trade_sharpe": 1.0}
        f = compute_fitness(is_m)
        assert f == pytest_approx(0.5)

    def test_exactly_50_trades_no_penalty(self):
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": 0.5}
        f = compute_fitness(is_m)
        assert f == pytest_approx(0.5)

    def test_none_sharpe_treated_as_zero(self):
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": None}
        assert compute_fitness(is_m) == 0.0

    def test_nan_sharpe_treated_as_zero(self):
        nan = float("nan")
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": nan}
        assert compute_fitness(is_m) == 0.0

    def test_inf_sharpe_treated_as_zero(self):
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": float("inf")}
        assert compute_fitness(is_m) == 0.0

    def test_backwards_compatible_with_optional_oos_arg(self):
        is_m = {"total_trades": MIN_IS_TRADES, "trade_sharpe": 1.5}
        oos_m = {"total_trades": 100, "trade_sharpe": -2.0}
        f = compute_fitness(is_m, oos_m)
        assert f == pytest_approx(1.5)


class TestFitnessBreakdown:
    def test_returns_all_fields(self):
        is_m = {"total_trades": 100, "trade_sharpe": 1.5}
        bd = fitness_breakdown(is_m)
        assert "is_sharpe" in bd
        assert "trade_penalty" in bd
        assert "fitness" in bd
        assert "n_is_trades" in bd
        assert bd["is_sharpe"] == 1.5
        assert bd["trade_penalty"] == 1.0
        assert bd["fitness"] == 1.5
        assert bd["n_is_trades"] == 100

    def test_fitness_matches_compute(self):
        is_m = {"total_trades": 30, "trade_sharpe": 1.5}
        f = compute_fitness(is_m)
        bd = fitness_breakdown(is_m)
        assert abs(bd["fitness"] - round(f, 3)) < 0.01


def pytest_approx(expected, rel=1e-6):

    class Approx:
        def __init__(self, expected, rel):
            self.expected = expected
            self.rel = rel

        def __eq__(self, other):
            return abs(other - self.expected) < self.rel * max(abs(self.expected), 1.0)

        def __repr__(self):
            return f"~{self.expected}"

    return Approx(expected, rel)


class TestCrashedEvaluationRank:
    def test_crashed_empty_metrics_rank_below_losers(self):
        crashed = compute_fitness({})
        loser = compute_fitness({"total_trades": 100, "trade_sharpe": -3.0})
        zero = compute_fitness({"total_trades": 100, "trade_sharpe": 0.0})
        assert crashed == -1.0
        assert crashed < loser == 0.0
        assert crashed < zero

    def test_breakdown_handles_empty_metrics(self):
        bd = fitness_breakdown({})
        assert bd["fitness"] == -1.0
        assert bd["n_is_trades"] == 0
