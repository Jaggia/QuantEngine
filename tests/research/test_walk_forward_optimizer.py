from __future__ import annotations

import pandas as pd
import pytest

from src.research import walk_forward_optimizer as wfo_mod
from src.research.walk_forward_optimizer import (
    WalkForwardOptimizer,
    param_grid,
)

IS_START, IS_END = "2023-01-01", "2023-06-30"
OOS_START, OOS_END = "2023-07-01", "2023-12-31"


def _bars(start, end):
    idx = pd.date_range(start, end, freq="D", tz="America/New_York")
    return pd.DataFrame({"close": range(len(idx))}, index=idx)


class _FakeProvider:
    def __init__(self):
        self.calls: list[tuple] = []

    def load_equity_data(self, start, end):
        self.calls.append((start, end))
        return _bars(start, end)


class _FakePortfolio:
    def __init__(self, trade_log, equity_curve):
        self._tl, self._ec = trade_log, equity_curve

    def get_trade_log(self):
        return self._tl

    def get_equity_df(self):
        return self._ec


def _trade_log(pnls, start):
    idx = pd.date_range(start, periods=len(pnls), freq="D", tz="America/New_York")
    return pd.DataFrame(
        {"entry_time": idx, "pnl": pnls, "pnl_pct": [p / 10.0 for p in pnls]}
    )


from src.optimization import is_only_evaluator as is_eval_mod


def _stub_provider(monkeypatch):
    provider = _FakeProvider()
    monkeypatch.setattr(is_eval_mod, "create_provider", lambda cfg: provider)
    return provider


def _stub_engine(monkeypatch, trade_log_fn):
    calls = []

    class _FakeEngine:
        def __init__(
            self, config, equity_data, trade_start, oos_start, options_loader=None
        ):
            self.config, self.equity_data, self.trade_start = (
                config,
                equity_data,
                trade_start,
            )
            calls.append(self)

        def run(self):
            tl = trade_log_fn(self.config, self.equity_data, self.trade_start)
            ec = pd.DataFrame(
                {"equity": [100.0] * max(len(self.equity_data), 1)},
                index=self.equity_data.index
                if len(self.equity_data)
                else pd.DatetimeIndex([]),
            )
            return _FakePortfolio(tl, ec)

    monkeypatch.setattr(is_eval_mod, "BacktestEngine", _FakeEngine)
    return calls


def _identity_apply(cfg, params):
    cfg = dict(cfg)
    cfg["params"] = params
    return cfg


def _build(monkeypatch, trade_log_fn, **kwargs):
    provider = _stub_provider(monkeypatch)
    calls = _stub_engine(monkeypatch, trade_log_fn)
    opt = WalkForwardOptimizer(
        base_config={},
        is_start=IS_START,
        is_end=IS_END,
        oos_start=OOS_START,
        oos_end=OOS_END,
        warmup_months=0,
        **kwargs,
    )
    return opt, provider, calls


class TestIsSelectionCannotSeeOosData:
    def test_is_optimization_only_ever_runs_at_is_start(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            return _trade_log([10.0, -5.0], IS_START)

        opt, _, calls = _build(monkeypatch, tl)
        opt.run_is_optimization(param_grid(x=[1, 2, 3]), _identity_apply)

        assert len(calls) == 3
        for c in calls:
            assert c.trade_start == opt.is_start
            assert c.equity_data.index.max() < opt.oos_start

    def test_oos_evaluation_runs_exactly_once_at_oos_start(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            return _trade_log(
                [10.0, -5.0],
                IS_START
                if trade_start == pd.Timestamp(IS_START, tz="America/New_York")
                else OOS_START,
            )

        opt, _, calls = _build(monkeypatch, tl)
        result = opt.run(param_grid(x=[1, 2]), _identity_apply)

        oos_calls = [c for c in calls if c.trade_start == opt.oos_start]
        assert len(oos_calls) == 1, (
            "the frozen winner must be evaluated on OOS exactly once"
        )
        assert oos_calls[0].config["params"] == result.best_params
        assert oos_calls[0].equity_data.index.min() >= opt.oos_start - pd.DateOffset(
            days=1
        )

    def test_constructor_loads_is_and_oos_as_two_separate_calls(self, monkeypatch):
        opt, provider, _ = _build(
            monkeypatch, lambda c, e, t: _trade_log([1.0], IS_START)
        )
        assert len(provider.calls) == 1
        opt.run_oos_evaluation({}, _identity_apply)
        assert len(provider.calls) == 2
        (is_start, is_end), (oos_start, oos_end) = provider.calls
        assert is_end == IS_END and oos_start == OOS_START
        assert is_end == IS_END and oos_start == OOS_START

    def test_leaking_provider_raises(self, monkeypatch):
        class _LeakyProvider:
            def load_equity_data(self, start, end):

                return _bars(start, OOS_END)

        monkeypatch.setattr(
            is_eval_mod, "create_provider", lambda cfg: _LeakyProvider()
        )
        monkeypatch.setattr(is_eval_mod, "BacktestEngine", object)

        with pytest.raises(ValueError, match="extends into the OOS window"):
            WalkForwardOptimizer(
                base_config={},
                is_start=IS_START,
                is_end=IS_END,
                oos_start=OOS_START,
                oos_end=OOS_END,
                warmup_months=0,
            )


class TestCrashedGridRefusesToPickWinner:
    def _crashing_engine(self, monkeypatch, crash_when):
        class _BoomEngine:
            def __init__(
                self, config, equity_data, trade_start, oos_start, options_loader=None
            ):
                self.config = config
                self.equity_data = equity_data

            def run(self):
                if crash_when(self.config):
                    raise RuntimeError("boom: simulated engine crash")
                tl = _trade_log([10.0, -5.0], IS_START)
                ec = pd.DataFrame(
                    {"equity": [100.0] * len(self.equity_data)},
                    index=self.equity_data.index,
                )
                return _FakePortfolio(tl, ec)

        monkeypatch.setattr(is_eval_mod, "BacktestEngine", _BoomEngine)

    def test_majority_crash_raises(self, monkeypatch):
        opt, _, _ = _build(monkeypatch, lambda c, e, t: _trade_log([10.0], IS_START))

        self._crashing_engine(monkeypatch, crash_when=lambda cfg: True)

        with pytest.raises(RuntimeError, match="broken grid"):
            opt.run_is_optimization(param_grid(x=[1, 2, 3]), _identity_apply)

    def test_minority_crash_completes_with_dead_row(self, monkeypatch):
        opt, _, _ = _build(monkeypatch, lambda c, e, t: _trade_log([10.0], IS_START))

        self._crashing_engine(
            monkeypatch, crash_when=lambda cfg: cfg["params"]["x"] == 99
        )

        best, grid = opt.run_is_optimization(
            param_grid(x=[1, 2, 3, 99]), _identity_apply
        )
        assert best is not None
        dead = [g for g in grid if g.params["x"] == 99]
        assert len(dead) == 1 and dead[0].metrics == {}

    def test_exact_half_crash_raises(self, monkeypatch):
        opt, _, _ = _build(monkeypatch, lambda c, e, t: _trade_log([10.0], IS_START))
        self._crashing_engine(
            monkeypatch, crash_when=lambda cfg: cfg["params"]["x"] in (1, 2)
        )

        with pytest.raises(RuntimeError, match="broken grid"):
            opt.run_is_optimization(param_grid(x=[1, 2, 3, 4]), _identity_apply)

    def test_single_combo_grid_crash_raises(self, monkeypatch):
        opt, _, _ = _build(monkeypatch, lambda c, e, t: _trade_log([10.0], IS_START))
        self._crashing_engine(monkeypatch, crash_when=lambda cfg: True)

        with pytest.raises(RuntimeError, match="broken grid"):
            opt.run_is_optimization(param_grid(x=[1]), _identity_apply)

    def test_single_combo_grid_alive_chooses_it(self, monkeypatch):
        opt, _, _ = _build(monkeypatch, lambda c, e, t: _trade_log([10.0], IS_START))
        best, grid = opt.run_is_optimization(param_grid(x=[1]), _identity_apply)
        assert best == {"x": 1}
        assert len(grid) == 1 and grid[0].metrics.get("total_trades") == 1


class TestWinnerSelection:
    def test_winner_is_the_best_is_metric_combo(self, monkeypatch):

        def tl(cfg, equity, trade_start):
            x = cfg["params"]["x"]
            pnls = [5.0, -4.0] if x == 1 else [20.0, -2.0]
            return _trade_log(pnls, IS_START)

        opt, _, _ = _build(monkeypatch, tl, metric="profit_factor")
        best, grid = opt.run_is_optimization(param_grid(x=[1, 2]), _identity_apply)

        assert best == {"x": 2}
        assert len(grid) == 2

    def test_min_is_trades_excludes_thin_combos(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            x = cfg["params"]["x"]
            if x == "thin_but_great":
                return _trade_log([100.0, -1.0], IS_START)
            return _trade_log([10.0] * 15 + [-9.0] * 15, IS_START)

        opt, _, _ = _build(monkeypatch, tl, min_is_trades=20)
        best, _ = opt.run_is_optimization(
            param_grid(x=["thin_but_great", "solid"]), _identity_apply
        )
        assert best == {"x": "solid"}

    def test_falls_back_to_full_pool_and_warns_if_nothing_clears_the_bar(
        self, monkeypatch
    ):
        def tl(cfg, equity, trade_start):
            return _trade_log([10.0, -5.0], IS_START)

        opt, _, _ = _build(monkeypatch, tl, min_is_trades=50)
        result = opt.run(param_grid(x=[1, 2]), _identity_apply)

        assert result.best_params is not None
        assert any("min_is_trades" in w for w in result.warnings)


class TestOosNeverClaimsDsr:
    def test_oos_compute_metrics_receives_no_n_trials_or_dsr_context(self, monkeypatch):
        captured = {}
        real_compute_metrics = is_eval_mod.compute_metrics
        calls = []

        def spy(tl, ec, *args, **kwargs):
            calls.append((args, kwargs))
            return real_compute_metrics(tl, ec, *args, **kwargs)

        monkeypatch.setattr(is_eval_mod, "compute_metrics", spy)
        opt, _, _ = _build(
            monkeypatch, lambda c, e, t: _trade_log([10.0, -5.0], IS_START)
        )
        opt.run(param_grid(x=[1, 2, 3, 4]), _identity_apply)

        oos_args, oos_kwargs = calls[-1]
        assert oos_args == ()
        assert "n_trials" not in oos_kwargs
        assert "dsr_context" not in oos_kwargs

    def test_oos_metrics_report_unavailable_dsr(self, monkeypatch):
        opt, _, _ = _build(
            monkeypatch, lambda c, e, t: _trade_log([10.0, -5.0], IS_START)
        )
        result = opt.run(param_grid(x=[1, 2, 3, 4]), _identity_apply)
        assert result.oos_metrics["dsr"] is None
        assert result.oos_metrics["dsr_status"] == "out_of_sample_validation"

    def test_oos_metrics_still_contain_psr(self, monkeypatch):
        opt, _, _ = _build(
            monkeypatch, lambda c, e, t: _trade_log([10.0, -5.0], IS_START)
        )
        result = opt.run(param_grid(x=[1, 2, 3, 4]), _identity_apply)
        assert "psr" in result.oos_metrics


def _apply_into_exits(cfg, params):
    cfg = dict(cfg)
    cfg["exits"] = dict(cfg.get("exits", {}))
    cfg["exits"]["x"] = params["x"]
    return cfg


def test_in_memory_compatibility_cannot_claim_is_dsr(monkeypatch):
    opt, _, _ = _build(
        monkeypatch, lambda c, e, t: _trade_log([3.0, -5.0, 10.0], IS_START)
    )
    result = opt.run(param_grid(x=[1, 2]), _apply_into_exits)
    assert result.is_metrics["dsr"] is None
    assert result.dsr_unavailable_reason == "legacy_research_outside_catalog"


class TestDegradationWarning:
    def test_warns_when_oos_much_better_than_is(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            if trade_start == pd.Timestamp(IS_START, tz="America/New_York"):
                return _trade_log([10.0, -9.0], IS_START)
            return _trade_log([30.0, 30.0, -1.0], OOS_START)

        opt, _, _ = _build(monkeypatch, tl)
        result = opt.run(param_grid(x=[1]), _identity_apply)

        assert result.degradation_ratio is not None and result.degradation_ratio > 1.5
        assert any("usually looks WORSE" in w for w in result.warnings)

    def test_no_warning_when_oos_degrades_normally(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            if trade_start == pd.Timestamp(IS_START, tz="America/New_York"):
                return _trade_log([10.0] * 15 + [-5.0] * 5, IS_START)
            return _trade_log([10.0] * 8 + [-8.0] * 8, OOS_START)

        opt, _, _ = _build(monkeypatch, tl)
        result = opt.run(param_grid(x=[1]), _identity_apply)

        assert not any("usually looks WORSE" in w for w in result.warnings)

    def test_warns_when_is_negative_and_oos_flips_strongly_positive(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            if trade_start == pd.Timestamp(IS_START, tz="America/New_York"):
                return _trade_log([10.0, -60.0], IS_START)
            return _trade_log([150.0, 150.0], OOS_START)

        opt, _, _ = _build(monkeypatch, tl, metric="total_pnl", min_is_trades=1)
        result = opt.run(param_grid(x=[1]), _identity_apply)

        assert any("usually looks WORSE" in w for w in result.warnings)

    def test_warns_when_both_negative_and_oos_recovers_most_of_the_loss(
        self, monkeypatch
    ):
        def tl(cfg, equity, trade_start):
            if trade_start == pd.Timestamp(IS_START, tz="America/New_York"):
                return _trade_log([10.0, -210.0], IS_START)
            return _trade_log([10.0, -60.0], OOS_START)

        opt, _, _ = _build(monkeypatch, tl, metric="total_pnl", min_is_trades=1)
        result = opt.run(param_grid(x=[1]), _identity_apply)

        assert any("usually looks WORSE" in w for w in result.warnings)

    def test_no_false_warning_when_both_negative_and_oos_merely_less_bad(
        self, monkeypatch
    ):
        def tl(cfg, equity, trade_start):
            if trade_start == pd.Timestamp(IS_START, tz="America/New_York"):
                return _trade_log([10.0, -210.0], IS_START)
            return _trade_log([10.0, -190.0], OOS_START)

        opt, _, _ = _build(monkeypatch, tl, metric="total_pnl", min_is_trades=1)
        result = opt.run(param_grid(x=[1]), _identity_apply)

        assert not any("usually looks WORSE" in w for w in result.warnings)

    def test_no_false_warning_when_both_negative_and_oos_got_worse(self, monkeypatch):
        def tl(cfg, equity, trade_start):
            if trade_start == pd.Timestamp(IS_START, tz="America/New_York"):
                return _trade_log([10.0, -60.0], IS_START)
            return _trade_log([10.0, -210.0], OOS_START)

        opt, _, _ = _build(monkeypatch, tl, metric="total_pnl", min_is_trades=1)
        result = opt.run(param_grid(x=[1]), _identity_apply)

        assert not any("usually looks WORSE" in w for w in result.warnings)


def test_param_grid_is_a_cartesian_product():
    grid = param_grid(tp=[5, 10], sl=[30, 40])
    assert grid == [
        {"tp": 5, "sl": 30},
        {"tp": 5, "sl": 40},
        {"tp": 10, "sl": 30},
        {"tp": 10, "sl": 40},
    ]


def test_summary_does_not_crash_on_empty_dsr():
    from src.research.walk_forward_optimizer import WalkForwardResult

    r = WalkForwardResult(
        is_grid=[],
        best_params={"x": 1},
        is_metrics={"total_trades": 5, "total_pnl": 1.0},
        oos_metrics={"total_trades": 3, "total_pnl": -1.0},
        oos_trade_log=pd.DataFrame(),
        metric="profit_factor",
        n_trials=1,
        degradation_ratio=None,
        warnings=[],
    )
    assert "winner" in r.summary()


class TestSaveSweepTrials:
    def test_writes_one_entry_per_grid_candidate_with_provenance(
        self, monkeypatch, tmp_path
    ):
        def tl(cfg, equity, trade_start):
            x = cfg["exits"]["x"]
            pnls = {1: [5.0, -1.0, 3.0], 2: [9.0, -1.0, 4.0]}[x]
            return _trade_log(pnls, IS_START)

        _stub_provider(monkeypatch)
        _stub_engine(monkeypatch, tl)
        opt = WalkForwardOptimizer(
            base_config={"strategy": {}},
            is_start=IS_START,
            is_end=IS_END,
            oos_start=OOS_START,
            oos_end=OOS_END,
            warmup_months=0,
        )
        result = opt.run(param_grid(x=[1, 2]), _apply_into_exits)

        out = tmp_path / "sweep_trials.json"
        result.save_sweep_trials(str(out))

        import json

        payload = json.loads(out.read_text())
        assert payload["schema_version"] == 1
        assert payload["metric"] == "profit_factor"
        assert payload["n_unique_candidates"] == 2
        assert payload["dsr_unavailable_reason"] == "legacy_research_outside_catalog"
        assert len(payload["candidates"]) == 2
        for entry in payload["candidates"]:
            assert "params" in entry
            assert "candidate_id" in entry
            assert "raw_sharpe" in entry
            assert "invalid_reason" in entry

    def test_unregistered_experiment_reason_persisted(self, monkeypatch, tmp_path):
        opt, _, _ = _build(
            monkeypatch, lambda c, e, t: _trade_log([10.0, -5.0], IS_START)
        )
        result = opt.run(param_grid(x=[1, 2]), _identity_apply)

        out = tmp_path / "sweep_trials.json"
        result.save_sweep_trials(str(out))

        import json

        payload = json.loads(out.read_text())
        assert payload["dsr_unavailable_reason"] == "legacy_research_outside_catalog"


def test_catalog_walk_forward_freezes_winner(tmp_path):
    from src.experiments.lifecycle import CandidateOutcome
    from src.results.catalog import ResultsCatalog
    from src.results.runner_service import RunSpec

    catalog = ResultsCatalog(tmp_path)
    calls = []

    def runner(spec, *, hooks=None):
        calls.append((spec.role, spec.parameters, spec.experiment_id))
        assert spec.role != "oos_validation" or len(calls) == 3
        return CandidateOutcome(
            metrics={
                "profit_factor": spec.parameters["exits.stop_loss_pct"],
                "psr": 0.6,
                "total_trades": 20,
            },
            trade_returns=[-0.05, 0.1, 0.2],
            protocol_fingerprint="same-window",
        )

    result = WalkForwardOptimizer.run_catalog(
        catalog,
        RunSpec("databento", IS_START, IS_END, "config.yaml"),
        RunSpec("databento", OOS_START, OOS_END, "config.yaml"),
        [{"exits.stop_loss_pct": 10}, {"exits.stop_loss_pct": 20}],
        runner=runner,
    )
    assert calls[-1][1] == {"exits.stop_loss_pct": 20}
    assert result["validation"]["dsr"]["dsr"] is None
    assert result["validation"]["dsr"]["psr"] == 0.6
    assert result["degradation"]["profit_factor"]["delta"] == 0
