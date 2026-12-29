from src.analysis.metrics import DSR_ESTIMATOR_ID, TradeSharpeInputs
from src.optimization.ga_optimizer import run_ga
from src.optimization.param_space import decode_genome


class _FakeEvaluator:
    def __init__(self):
        self.calls = []

    def evaluate(self, params, apply_fn=None):
        self.calls.append(params)
        candidate_id = f"cand_{round(params['profit_target_pct'])}"
        raw_sr = float(params["profit_target_pct"]) / 100.0
        return {
            "trade_sharpe": 1.0,
            "total_trades": 60,
            "candidate_id": candidate_id,
            "is_trade_inputs": TradeSharpeInputs(
                raw_sr, 60, 0.0, 3.0, DSR_ESTIMATOR_ID, None
            ),
        }

    @property
    def eval_count(self):
        return len(self.calls)

    @property
    def cache_hits(self):
        return 0


class TestAllEvalsCarryDsrProvenance:
    def test_every_eval_has_candidate_id_and_raw_sharpe(self):
        evaluator = _FakeEvaluator()
        _, _, all_evals = run_ga(
            evaluator=evaluator,
            population_size=6,
            generations=1,
            seed=1,
        )
        assert len(all_evals) > 0
        for e in all_evals:
            assert e["candidate_id"] is not None
            assert e["candidate_id"].startswith("cand_")
            assert e["is_raw_sharpe"] is not None
            assert e["is_raw_sharpe_undefined_reason"] is None

    def test_raw_sharpe_differs_from_annualized_fitness_sharpe(self):
        evaluator = _FakeEvaluator()
        _, _, all_evals = run_ga(
            evaluator=evaluator,
            population_size=6,
            generations=1,
            seed=1,
        )
        for e in all_evals:
            assert e["is_raw_sharpe"] != e["is_sharpe"]

    def test_undefined_raw_sharpe_is_recorded_not_dropped(self):
        class _UndefinedEvaluator(_FakeEvaluator):
            def evaluate(self, params, apply_fn=None):
                self.calls.append(params)
                return {
                    "trade_sharpe": 0.0,
                    "total_trades": 1,
                    "candidate_id": "cand_undefined",
                    "is_trade_inputs": TradeSharpeInputs(
                        None,
                        1,
                        0.0,
                        3.0,
                        DSR_ESTIMATOR_ID,
                        "undefined_current_sharpe",
                    ),
                }

        evaluator = _UndefinedEvaluator()
        _, _, all_evals = run_ga(
            evaluator=evaluator,
            population_size=4,
            generations=0,
            seed=1,
        )
        assert len(all_evals) > 0
        for e in all_evals:
            assert e["is_raw_sharpe"] is None
            assert e["is_raw_sharpe_undefined_reason"] == "undefined_current_sharpe"
