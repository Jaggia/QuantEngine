import copy
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.optimization.is_only_evaluator import (
    EvaluationError,
    ISOnlyEvaluator,
    _hash_params,
)


IS_START = "2023-01-01"
IS_END = "2025-12-31"
OOS_START = "2026-01-01"
OOS_END = "2026-06-20"


def _make_dummy_equity(
    start_date: str, end_date: str, tz: str = "America/New_York"
) -> pd.DataFrame:
    idx = pd.date_range(start_date, end_date, freq="5min", tz=tz)
    return pd.DataFrame(
        {
            "open": 100.0,
            "high": 105.0,
            "low": 95.0,
            "close": 102.0,
            "volume": 1000,
        },
        index=idx,
    )


def _dummy_trade_log():
    return pd.DataFrame(
        {
            "entry_time": pd.to_datetime(["2023-06-01", "2023-07-01"]).tz_localize(
                "America/New_York"
            ),
            "exit_time": pd.to_datetime(["2023-06-02", "2023-07-02"]).tz_localize(
                "America/New_York"
            ),
            "pnl": [100.0, -50.0],
            "pnl_pct": [2.0, -1.0],
            "exit_reason": ["profit_target", "stop_loss"],
            "direction": ["call", "put"],
        }
    )


def _dummy_equity_curve():
    idx = pd.date_range("2023-01-01", "2023-12-31", freq="D", tz="America/New_York")
    return pd.DataFrame(
        {
            "equity": [100000.0 + i * 10 for i in range(len(idx))],
            "cash": [100000.0 + i * 10 for i in range(len(idx))],
        },
        index=idx,
    )


class _DummyPortfolio:
    def get_trade_log(self):
        return _dummy_trade_log()

    def get_equity_df(self):
        return _dummy_equity_curve()


@pytest.fixture
def base_config():
    return {
        "strategy": {
            "label": "TestStrategy",
            "timeframe": "5min",
            "trade_mode": "options",
        },
        "exits": {"profit_target_pct": 15.0, "stop_loss_pct": 60.0},
        "data": {"data_source": "databento", "options_loader_source": "thetadata"},
    }


@pytest.fixture
def mock_provider():
    provider = MagicMock()

    is_df = _make_dummy_equity("2022-10-01", "2025-12-31 16:00:00")
    oos_df = _make_dummy_equity("2025-10-01", "2026-06-20 16:00:00")

    def _load_equity(start, end):
        if "2026" in str(end):
            return oos_df
        return is_df

    provider.load_equity_data.side_effect = _load_equity
    return provider


@pytest.fixture
def mock_options_loader():
    loader = MagicMock()
    loader.preload_count = 10
    return loader


def dummy_apply_fn(cfg: dict, params: dict) -> dict:
    new_cfg = copy.deepcopy(cfg)
    if "tp" in params:
        new_cfg["exits"]["profit_target_pct"] = params["tp"]
    if "sl" in params:
        new_cfg["exits"]["stop_loss_pct"] = params["sl"]
    return new_cfg


class TestISOnlyEvaluator:
    def test_init_loads_is_equity_and_defers_oos(
        self, base_config, mock_provider, mock_options_loader
    ):
        with patch(
            "src.optimization.is_only_evaluator.create_provider",
            return_value=mock_provider,
        ):
            evaluator = ISOnlyEvaluator(
                base_config=base_config,
                is_start=IS_START,
                is_end=IS_END,
                oos_start=OOS_START,
                oos_end=OOS_END,
                options_loader=mock_options_loader,
            )

            assert evaluator._is_equity is not None
            assert not evaluator._is_equity.empty
            assert evaluator._oos_equity is None
            assert evaluator.eval_count == 0
            assert evaluator.cache_hits == 0

    def test_is_equity_boundary_check(self, base_config, mock_options_loader):

        bad_provider = MagicMock()
        bad_provider.load_equity_data.return_value = _make_dummy_equity(
            "2022-10-01", "2026-01-05"
        )

        with patch(
            "src.optimization.is_only_evaluator.create_provider",
            return_value=bad_provider,
        ):
            with pytest.raises(
                ValueError, match="IS equity extends into the OOS window"
            ):
                ISOnlyEvaluator(
                    base_config=base_config,
                    is_start=IS_START,
                    is_end=IS_END,
                    oos_start=OOS_START,
                    oos_end=OOS_END,
                    options_loader=mock_options_loader,
                )

    def test_evaluate_runs_on_is_only(
        self, base_config, mock_provider, mock_options_loader
    ):
        with (
            patch(
                "src.optimization.is_only_evaluator.create_provider",
                return_value=mock_provider,
            ),
            patch("src.optimization.is_only_evaluator.BacktestEngine") as MockEngine,
        ):
            mock_engine_instance = MagicMock()
            mock_engine_instance.run.return_value = _DummyPortfolio()
            MockEngine.return_value = mock_engine_instance

            evaluator = ISOnlyEvaluator(
                base_config=base_config,
                is_start=IS_START,
                is_end=IS_END,
                oos_start=OOS_START,
                oos_end=OOS_END,
                options_loader=mock_options_loader,
            )

            params = {"tp": 20.0, "sl": 40.0}
            metrics = evaluator.evaluate(params, apply_fn=dummy_apply_fn)

            assert isinstance(metrics, dict)
            assert "total_trades" in metrics
            assert evaluator._oos_equity is None
            assert evaluator.eval_count == 1

            MockEngine.assert_called_once()
            call_kwargs = MockEngine.call_args.kwargs
            assert call_kwargs["equity_data"] is evaluator._is_equity
            assert call_kwargs["trade_start"] == evaluator.is_start
            assert call_kwargs["oos_start"] == evaluator.is_start
            assert call_kwargs["config"]["exits"]["profit_target_pct"] == 20.0

    def test_evaluate_caching(self, base_config, mock_provider, mock_options_loader):
        with (
            patch(
                "src.optimization.is_only_evaluator.create_provider",
                return_value=mock_provider,
            ),
            patch("src.optimization.is_only_evaluator.BacktestEngine") as MockEngine,
        ):
            mock_engine_instance = MagicMock()
            mock_engine_instance.run.return_value = _DummyPortfolio()
            MockEngine.return_value = mock_engine_instance

            evaluator = ISOnlyEvaluator(
                base_config=base_config,
                is_start=IS_START,
                is_end=IS_END,
                oos_start=OOS_START,
                oos_end=OOS_END,
                options_loader=mock_options_loader,
            )

            params = {"tp": 20.0, "sl": 40.0}
            m1 = evaluator.evaluate(params, apply_fn=dummy_apply_fn)
            m2 = evaluator.evaluate(params, apply_fn=dummy_apply_fn)

            assert m1 == m2
            assert MockEngine.call_count == 1
            assert evaluator.eval_count == 1
            assert evaluator.cache_hits == 1

    def test_evaluate_oos_loads_lazily_and_evaluates_once(
        self, base_config, mock_provider, mock_options_loader
    ):
        with (
            patch(
                "src.optimization.is_only_evaluator.create_provider",
                return_value=mock_provider,
            ),
            patch("src.optimization.is_only_evaluator.BacktestEngine") as MockEngine,
        ):
            mock_engine_instance = MagicMock()
            mock_engine_instance.run.return_value = _DummyPortfolio()
            MockEngine.return_value = mock_engine_instance

            evaluator = ISOnlyEvaluator(
                base_config=base_config,
                is_start=IS_START,
                is_end=IS_END,
                oos_start=OOS_START,
                oos_end=OOS_END,
                options_loader=mock_options_loader,
            )

            assert evaluator._oos_equity is None

            params = {"tp": 25.0, "sl": 50.0}
            oos_metrics, oos_tl = evaluator.evaluate_oos(
                params, apply_fn=dummy_apply_fn
            )

            assert evaluator._oos_equity is not None
            assert isinstance(oos_metrics, dict)
            assert isinstance(oos_tl, pd.DataFrame)
            assert MockEngine.call_count == 1

            call_kwargs = MockEngine.call_args.kwargs
            assert call_kwargs["equity_data"] is evaluator._oos_equity
            assert call_kwargs["trade_start"] == evaluator.oos_start
            assert call_kwargs["oos_start"] == evaluator.oos_start

    def test_nearly_equal_parameters_are_different_candidates(self):
        assert _hash_params({"tp": 1.0000001}) != _hash_params({"tp": 1.0000002})

    @pytest.mark.parametrize(
        "error, attempts", [(RuntimeError("Simulated crash"), 3), (ValueError("bad"), 1)]
    )
    def test_engine_failure_raises_instead_of_looking_like_no_trades(
        self, base_config, mock_provider, mock_options_loader, error, attempts
    ):
        with (
            patch(
                "src.optimization.is_only_evaluator.create_provider",
                return_value=mock_provider,
            ),
            patch("src.optimization.is_only_evaluator.BacktestEngine") as MockEngine,
        ):
            MockEngine.side_effect = error

            evaluator = ISOnlyEvaluator(
                base_config=base_config,
                is_start=IS_START,
                is_end=IS_END,
                oos_start=OOS_START,
                oos_end=OOS_END,
                options_loader=mock_options_loader,
            )

            params = {"tp": 99.0}
            with pytest.raises(EvaluationError, match=str(error)):
                evaluator.evaluate(params, apply_fn=dummy_apply_fn)

            assert MockEngine.call_count == attempts

            assert not any(k[1] == _hash_params(params) for k in evaluator._cache)


def _example(mode="equities"):
    from main_runner.offline import example_bars, example_config

    config = example_config(mode)
    config["strategy"]["underlying"] = "QQQ"
    return config, example_bars()


def test_short_lived_injectors_do_not_share_cached_results():
    config, bars = _example()
    provider = MagicMock()
    provider.load_equity_data.return_value = bars
    with patch(
        "src.optimization.is_only_evaluator.create_provider", return_value=provider
    ):
        evaluator = ISOnlyEvaluator(config, "2024-01-03", "2024-01-03", "2024-01-04")

    def injector(target):
        return lambda cfg, params: {
            **cfg, "exits": {**cfg["exits"], "profit_target_pct": target}
        }

    targets = [0.1, 0.5, 1.0, 5.0]
    seen = [evaluator.evaluate({}, injector(t))["_candidate_id"] for t in targets]
    assert len(set(seen)) == len(targets)
    assert evaluator.cache_hits == 0


def test_backtest_evaluator_rejects_bad_bars_and_skips_options_for_equities(
    tmp_path, monkeypatch
):
    from src.optimization.evaluator import BacktestEvaluator

    monkeypatch.chdir(tmp_path)
    config, bars = _example()
    window = {"is_start": "2024-01-03 09:30", "oos_start": "2024-01-03 12:00"}
    good = BacktestEvaluator(config, bars, **window).evaluate({})
    assert good["is_metrics"]["total_trades"] > 0
    assert not list(tmp_path.iterdir())

    naive = BacktestEvaluator(config, bars.tz_localize(None), **window)
    with pytest.raises(EvaluationError, match="timezone-aware"):
        naive.evaluate({})


@pytest.mark.parametrize("broken", [1, 6])
def test_ga_survives_one_failed_candidate_but_not_a_whole_generation(tmp_path, broken):
    from src.optimization.ga_optimizer import run_ga

    class Evaluator:
        calls = 0

        def evaluate(self, params, apply_fn):
            self.calls += 1
            if self.calls <= broken:
                raise EvaluationError("bars were rejected")
            return {"trade_sharpe": 1, "total_trades": 100}

    options = dict(population_size=6, generations=0, checkpoint_dir=str(tmp_path))
    if broken == 6:
        with pytest.raises(RuntimeError, match="bars were rejected"):
            run_ga(Evaluator(), **options)
    else:
        _, _, evaluations = run_ga(Evaluator(), **options)
        assert [bool(e.get("crashed")) for e in evaluations] == [True] + [False] * 5
