import importlib
import importlib.util
import logging

logger = logging.getLogger(__name__)


def test_lifecycle_records_predeclared_candidates_before_work(tmp_path):
    assert importlib.util.find_spec("src.experiments") is not None, (
        "Experiment lifecycle is missing"
    )
    lifecycle = importlib.import_module("src.experiments.lifecycle")
    from src.results.catalog import ResultsCatalog

    catalog = ResultsCatalog(tmp_path)
    experiment = lifecycle.Experiment.create(
        catalog,
        kind=lifecycle.ExperimentKind.GRID_SEARCH,
        candidate_fields=("x",),
        candidates=({"x": 1}, {"x": 2}, {"x": 1}),
    )
    rows = catalog.candidate_rows(experiment.experiment_id)
    assert len(rows) == 2
    assert {r["status"] for r in rows} == {"PENDING"}
    assert catalog.experiment_rows()[0]["expected_count"] == 2


def _runner():
    class FakeRunner:
        calls = []

        def run(self, spec, *, hooks=None):
            from src.experiments.lifecycle import CandidateOutcome

            self.calls.append(spec)
            value = spec.parameters["x"]
            if value == 3:
                raise RuntimeError("missing option prices")
            returns = {
                1: [0.03, -0.02, 0.04, 0.01],
                2: [0.04, -0.01, 0.05, 0.03],
                4: [0.01, 0.01, 0.01, 0.01],
            }[value]
            return CandidateOutcome(
                trade_returns=returns,
                protocol_fingerprint="test-protocol",
                metrics={
                    "profit_factor": float(value),
                    "total_trades": len(returns),
                    "total_pnl": float(value),
                    "max_drawdown_pct": -1.0,
                    "psr": 0.7,
                },
                artifact_sha256="a" * 64,
            )

    return FakeRunner()


def _contracts():
    assert importlib.util.find_spec("src.experiments") is not None, (
        "Experiment workflows are missing"
    )
    from src.experiments import grid, ga, walk_forward
    from src.results.runner_service import RunSpec

    return (
        grid,
        ga,
        walk_forward,
        RunSpec("databento", "2025-01-02", "2025-01-03", "config.yaml"),
    )


def test_grid_seals_unique_members_evaluates_dsr_and_rebuilds(tmp_path):
    from src.results.catalog import ResultsCatalog
    from src.results.query import get_experiment

    grid, _, _, spec = _contracts()
    catalog = ResultsCatalog(tmp_path)
    runner = _runner()
    result = grid.run_grid(catalog, spec, [{"x": 1}, {"x": 2}, {"x": 2}], runner=runner)
    assert len(runner.calls) == 2
    assert result["dsr"]["eligible"]
    assert result["dsr"]["nominal_n"] == 2
    assert any(edge["relation"] == "selected_by" for edge in result["lineage"]["edges"])
    exp_id = result["experiment"]["experiment_id"]
    assert (tmp_path / "experiments" / exp_id / "parameter_surface.json").is_file()
    replacement = catalog.db_path.with_suffix(".backup")
    catalog.db_path.rename(replacement)
    assert ResultsCatalog.rebuild_catalog(tmp_path)["indexed_experiments"] == 1
    assert get_experiment(ResultsCatalog(tmp_path), exp_id)["dsr"] == result["dsr"]


def test_grid_preserves_failures_invalids_and_metric_gates(tmp_path):
    from src.results.catalog import ResultsCatalog

    grid, _, _, spec = _contracts()
    catalog = ResultsCatalog(tmp_path)
    for values, metric, expected_reason in [
        ([1, 2, 3], None, "invalid_candidate_in_distribution"),
        ([1, 2, 4], None, "invalid_candidate_in_distribution"),
        ([1, 2], "profit_factor", "selection_metric_incompatible"),
        ([1] * 10, None, "single_trial_no_multiple_testing"),
    ]:
        runner = _runner()
        result = grid.run_grid(
            catalog,
            spec,
            [{"x": x} for x in values],
            runner=runner,
            **({"selection_metric": metric} if metric else {}),
        )
        assert result["dsr"]["dsr"] is None
        assert result["dsr"]["reason"] == expected_reason
        assert result["dsr"]["nominal_n"] == len(set(values))
        assert len(result["candidates"]) == len(set(values))
        if 3 in values:
            assert result["experiment"]["status"] == "COMPLETED_WITH_FAILURES"


def test_ga_counts_cache_hits_and_seals_only_discovered_family(tmp_path):
    from src.results.catalog import ResultsCatalog

    _, ga, _, spec = _contracts()
    catalog = ResultsCatalog(tmp_path)
    runner = _runner()

    def search(evaluate):
        for genome in [1, 1, 2, 3, 1]:
            evaluate(genome)
        return [{"gen": 0, "population": 5}]

    result = ga.run_ga(
        catalog,
        spec,
        search,
        runner=runner,
        decode=lambda x: {"x": x},
        candidate_fields=("x",),
        fitness=lambda outcome: outcome.metrics["profit_factor"],
    )
    assert len(runner.calls) == 3
    assert result["evaluation_counts"] == {
        "total": 5,
        "duplicate_cache_hits": 2,
        "unique": 3,
        "failed": 1,
        "invalid": 0,
    }
    assert result["experiment"]["status"] == "COMPLETED_WITH_FAILURES"


def test_oos_runner_observes_frozen_selection_and_runs_once(tmp_path):
    from dataclasses import replace

    from src.results.catalog import ResultsCatalog
    from src.results.query import get_experiment

    _, _, walk_forward, spec = _contracts()
    catalog = ResultsCatalog(tmp_path)
    fake = _runner()

    def run(run_spec, *, hooks=None):
        if run_spec.role == "oos_validation":
            selection = next(
                row
                for row in catalog.experiment_rows()
                if row["kind"] == "walk_forward_is"
            )
            result = get_experiment(catalog, selection["experiment_id"])
            assert selection["status"] == "COMPLETED"
            assert selection["selected_candidate_id"] == run_spec.candidate_id
            assert any(
                edge["relation"] == "selected_by" for edge in result["lineage"]["edges"]
            )
        return fake.run(run_spec, hooks=hooks)

    oos = replace(spec, start="2025-01-06", end="2025-01-07")
    result = walk_forward.run_walk_forward(
        catalog, spec, oos, [{"x": 1}, {"x": 2}], runner=run
    )
    assert sum(call.role == "oos_validation" for call in fake.calls) == 1
    assert result["validation"]["dsr"]["dsr"] is None
    assert result["validation"]["dsr"]["psr"] == 0.7
    assert result["degradation"]["total_trades"]["delta"] == 0


def test_repeated_candidate_preserves_n_and_records_artifact_conflict(tmp_path):
    from dataclasses import replace

    from src.experiments.lifecycle import Experiment
    from src.results.catalog import ResultsCatalog

    grid, _, _, spec = _contracts()
    catalog = ResultsCatalog(tmp_path)
    runner = _runner()
    result = grid.run_grid(catalog, spec, [{"x": 1}, {"x": 2}], runner=runner)
    experiment = Experiment.open(catalog, result["experiment"]["experiment_id"])
    spec = runner.calls[0]
    identical = runner.run(spec)
    for _ in range(10):
        experiment.record(spec.candidate_id, identical)
    assert experiment.detail()["dsr"] == result["dsr"]
    experiment.record(spec.candidate_id, replace(identical, artifact_sha256="b" * 64))
    detail = experiment.detail()
    assert detail["dsr"]["nominal_n"] == 2
    assert detail["dsr"]["dsr"] is None
    assert detail["dsr"]["reason"] == "artifact_identity_conflict"


def test_grid_surface_spans_only_the_axes_while_identity_keeps_fixed_parameters(
    tmp_path,
):
    from dataclasses import replace

    from src.results.catalog import ResultsCatalog
    from src.results.identity import candidate_id

    grid, _, _, spec = _contracts()
    catalog = ResultsCatalog(tmp_path)
    fixed = {"position.contracts_per_trade": 5}
    result = grid.run_grid(
        catalog,
        replace(spec, parameters=fixed),
        {"x": [1, 2], "y": [5]},
        runner=_runner(),
        candidate_fields=("x", "y"),
    )
    surface = result["parameter_surface"]
    assert (surface["x_param"], surface["y_param"]) == ("x", "y")
    assert surface["x_values"] == [1, 2] and surface["y_values"] == [5]
    assert {(cell["x"], cell["y"]) for cell in surface["cells"]} == {(1, 5), (2, 5)}
    assert surface["fixed_params"] == fixed
    fields = ("x", "y", "position.contracts_per_trade")
    assert {row["candidate_id"] for row in result["candidates"]} == {
        candidate_id({**fixed, "x": 1, "y": 5}, fields),
        candidate_id({**fixed, "x": 2, "y": 5}, fields),
    }
    assert all(
        row["params"] == {**fixed, "x": row["params"]["x"], "y": 5}
        for row in result["candidates"]
    )

    plain = grid.run_grid(
        catalog,
        spec,
        {"x": [1, 2], "y": [5]},
        runner=_runner(),
        candidate_fields=("x", "y"),
    )
    assert set(plain["parameter_surface"]) == {
        "x_param",
        "y_param",
        "x_values",
        "y_values",
        "cells",
    }
    assert {(cell["x"], cell["y"]) for cell in plain["parameter_surface"]["cells"]} == {
        (1, 5),
        (2, 5),
    }
    assert all(
        cell["params"] == {"x": cell["x"], "y": 5}
        for cell in plain["parameter_surface"]["cells"]
    )
