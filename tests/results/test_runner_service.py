import logging
from dataclasses import replace

import pytest

logger = logging.getLogger(__name__)


def test_run_configuration_reproducibility_and_cancellation(
    api, publisher, write_raw, tmp_path, monkeypatch
):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(
        "strategy: {trade_mode: equities, underlying: QQQ, timeframe: 5min, signal_system: demo}\nexits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
    )
    spec = runner.RunSpec(
        "databento",
        "2025-01-02",
        "2025-01-03",
        str(config),
        parameters={"strategy.initial_capital": 2000},
    )
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)

    class Hooks:
        cancelled = False

        def report(self, message):
            pass

        def is_cancelled(self):
            return self.cancelled

    hooks = Hooks()

    def engine(spec, effective, protocol, stage, hooks):
        assert effective["strategy"]["initial_capital"] == 2000
        return write_raw(stage)

    monkeypatch.setattr(service, "_execute", engine)
    first = service.run(spec)
    second = service.run(spec)
    assert first.candidate_id == second.candidate_id
    assert [(item.relation_type, item.parent_id) for item in second.relationships] == [
        ("reproduces", first.run_id),
    ]

    def changed(spec, effective, protocol, stage, hooks):
        receipt = write_raw(stage)
        csv = stage / "backtest.csv"
        csv.write_bytes(csv.read_bytes().replace(b",10,10", b",11,10", 1))
        return receipt

    monkeypatch.setattr(service, "_execute", changed)
    third = service.run(spec)
    assert "reproducibility_conflict" in {
        rel.relation_type for rel in third.relationships
    }

    def cancel(*args):
        hooks.cancelled = True
        return engine(*args)

    monkeypatch.setattr(service, "_execute", cancel)
    with pytest.raises(runner.RunnerError, match="cancelled") as exc:
        service.run(spec, hooks=hooks)
    row = writer.catalog.get_run(exc.value.run_id)
    assert row["status"] == "ABORTED"
    assert row["artifact_dir"] is None

    # Any file name is an acceptable config name.
    named = tmp_path / "live.yaml"
    named.write_text(config.read_text())
    errors = service.preflight(replace(spec, config_path=str(named)))["errors"]
    assert not any("cannot use" in err for err in errors)


def test_standalone_run_reports_single_trial_dsr_status(
    api, publisher, write_raw, tmp_path, monkeypatch
):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(
        "strategy: {trade_mode: equities, underlying: QQQ, timeframe: 5min, signal_system: demo}\n"
        "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
    )
    spec = runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    monkeypatch.setattr(
        service,
        "_execute",
        lambda spec, effective, protocol, stage, hooks: write_raw(stage),
    )
    manifest = service.run(spec)
    metrics = api("metrics_io").load_metrics(
        writer.catalog.relative_path(
            writer.catalog.get_run(manifest.run_id)["artifact_dir"]
        )
        / "metrics.json"
    )
    assert metrics["metrics"]["dsr"] is None
    assert metrics["metrics"]["dsr_status"] == "single_trial_no_multiple_testing"
    roles = {
        "grid_search": "experiment_gate_required",
        "ga_search": "experiment_gate_required",
        "oos_validation": "out_of_sample_validation",
        "reproducibility_check": "single_trial_no_multiple_testing",
    }
    for role, expected in roles.items():
        _, request = service._prepare(replace(spec, role=role, experiment_id="exp"))
        assert request.protocol["dsr_status"] == expected, role


OPTIONS_CONFIG = (
    "strategy: {trade_mode: options, signal_system: demo}\n"
    "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
    "options: {target_dte: 0}\n"
)
EQUITIES = "data/DataBento/equities/QQQ/5min"
OPTIONS = "data/ThetaData/options/QQQ/1min"


def test_default_options_config_binds_the_declared_dataset_paths(
    api, publisher, write_raw, tmp_path, monkeypatch
):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(OPTIONS_CONFIG + "data: {options_loader_source: thetadata}\n")
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    result = service.preflight(
        runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))
    )
    assert result["ok"], result["errors"]
    assert result["resolved_provenance"]["id"] == "db_thetadata_v1"
    assert result["resolved_provenance"]["eligible"]
    assert result["resolved_provenance"]["reasons"] == []
    assert result["resolved_provenance"]["dataset_paths"] == {
        "equities": EQUITIES,
        "options": OPTIONS,
    }
    assert "provenance_path_mismatch" not in result["warnings"]


def test_symbol_key_propagates_to_protocol_and_default_cache_paths(
    api, publisher, write_raw, tmp_path, monkeypatch
):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "spy_params.yaml"
    config.write_text(
        "strategy: {trade_mode: options, symbol: SPY, signal_system: demo}\n"
        "options: {target_dte: 0}\n"
        "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
        "data: {options_loader_source: thetadata}\n"
    )
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    spec = runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))
    result = service.preflight(spec)
    assert result["ok"], result["errors"]
    assert result["resolved_provenance"]["dataset_paths"] == {
        "equities": "data/DataBento/equities/SPY/5min",
        "options": "data/ThetaData/options/SPY/1min",
    }
    captured = {}

    def _fake_execute(run_spec, effective, protocol, stage, hooks):
        captured["protocol"] = protocol
        return write_raw(stage)

    monkeypatch.setattr(service, "_execute", _fake_execute)
    service.run(spec)
    assert captured["protocol"]["underlying"] == "SPY"
    assert captured["protocol"]["benchmark"]["instrument"] == "SPY"


def test_restricted_options_dir_is_not_reportable(
    api, publisher, write_raw, tmp_path, monkeypatch
):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(
        OPTIONS_CONFIG
        + "data: {options_loader_source: thetadata, thetadata_options_dir: data/options/QQQ/1min}\n"
    )
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    spec = runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))
    result = service.preflight(spec)
    assert result["ok"], result["errors"]
    assert result["resolved_provenance"]["id"] == "db_thetadata_v1"
    assert not result["resolved_provenance"]["eligible"]
    assert "provenance_path_mismatch" in result["resolved_provenance"]["reasons"]
    assert "provenance_path_mismatch" in result["warnings"]
    assert result["resolved_provenance"]["dataset_paths"] == {
        "equities": EQUITIES,
        "options": "data/options/QQQ/1min",
    }

    monkeypatch.setattr(
        service,
        "_execute",
        lambda spec, effective, protocol, stage, hooks: write_raw(stage),
    )
    run = service.run(spec)
    assert run.status == "COMPLETED"
    assert run.reportability["status"] == "NOT_REPORTABLE"
    assert "provenance_path_mismatch" in run.reportability["reasons"]
    assert run.provenance["dataset_paths"] == {
        "equities": EQUITIES,
        "options": "data/options/QQQ/1min",
    }
    assert run.protocol["data"]["thetadata_options_dir"] == "data/options/QQQ/1min"
    assert api("verification").verify_run(writer.catalog, run.run_id)["ok"]


def test_equities_dir_override_is_bound_to_provenance(api, publisher, tmp_path):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(
        "strategy: {trade_mode: equities, underlying: QQQ, timeframe: 5min, signal_system: demo}\n"
        "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
    )
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    spec = runner.RunSpec(
        "databento",
        "2025-01-02",
        "2025-01-03",
        str(config),
        parameters={"data.databento_equities_dir": "data/Alpaca/equities/QQQ/5min"},
    )
    result = service.preflight(spec)
    assert result["ok"], result["errors"]
    assert result["resolved_provenance"]["id"] == "db_equities_v1"
    assert "provenance_path_mismatch" in result["resolved_provenance"]["reasons"]
    assert result["resolved_provenance"]["dataset_paths"] == {
        "equities": "data/Alpaca/equities/QQQ/5min"
    }


def test_publish_time_rejects_a_swapped_dataset_directory(
    api, publisher, write_raw, tmp_path, monkeypatch
):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(OPTIONS_CONFIG + "data: {options_loader_source: thetadata}\n")
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    spec = runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))
    _, request = service._prepare(spec)
    assert request.protocol["dataset_paths"] == {
        "equities": EQUITIES,
        "options": OPTIONS,
    }
    assert (
        request.protocol["data"]["thetadata_options_dir"]
        == OPTIONS
        == request.config["data"]["thetadata_options_dir"]
    )

    swapped_config = {
        **request.config,
        "data": {
            **request.config["data"],
            "thetadata_options_dir": "data/options/QQQ/1min",
        },
    }
    calls = []
    with pytest.raises(ValueError, match="dataset paths"):
        writer.publish(
            replace(request, config=swapped_config), lambda stage: calls.append(stage)
        )
    assert calls == []
    assert writer.catalog.run_rows() == []

    swapped_protocol = {
        **request.protocol,
        "data": swapped_config["data"],
        "dataset_paths": {"equities": EQUITIES, "options": "data/options/QQQ/1min"},
    }
    manifest = writer.publish(
        replace(request, config=swapped_config, protocol=swapped_protocol), write_raw
    )
    assert manifest.status == "COMPLETED"
    assert manifest.reportability["status"] == "NOT_REPORTABLE"
    assert "provenance_path_mismatch" in manifest.reportability["reasons"]
    assert manifest.provenance["dataset_paths"]["options"] == "data/options/QQQ/1min"
    assert api("verification").verify_run(writer.catalog, manifest.run_id)["ok"]


def test_real_engine_reuses_source_warmup_and_effective_strategy(
    api, publisher, tmp_path, monkeypatch
):
    import pandas as pd

    runner = api("runner_service")
    verify = api("verification")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(
        "strategy: {trade_mode: equities, underlying: QQQ, timeframe: 5min, signal_system: demo}\n"
        "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
        "strategies:\n"
        "  - strategy: {label: Runnable}\n"
        "    exits: {profit_target_pct: 30}\n"
        "  - enabled: false\n"
        "    strategy: {label: Disabled}\n"
    )
    index = pd.date_range(
        "2025-01-02 09:30", periods=30, freq="5min", tz="America/New_York"
    )
    bars = pd.DataFrame(
        {"open": 400, "high": 401, "low": 399, "close": 400, "volume": 100}, index=index
    )
    calls = []

    class Provider:
        def ensure_data(self, *args):
            calls.append(args)

        def load_equity_data(self, *args):
            calls.append(args)
            return bars

    monkeypatch.setattr(runner, "create_provider", lambda _: Provider())
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    spec = runner.RunSpec(
        "alpaca",
        "2025-01-02",
        "2025-01-02",
        str(config),
        parameters={"exits.stop_loss_pct": 40},
        run_monte_carlo=True,
    )
    run = service.run(spec)
    assert calls == [("2025-01-02", "2025-01-02", 3), ("2024-10-02", "2025-01-02")]
    assert run.status == "COMPLETED"
    assert run.label == "Runnable"
    assert run.config["exits"]["profit_target_pct"] == 30
    assert run.config["exits"]["stop_loss_pct"] == 40
    assert "monte_carlo_requires_five_entries" in run.warnings
    assert {artifact.rel_path for artifact in run.artifacts} >= {
        "charts/equity_curve.png",
        "charts/drawdown.png",
        "charts/signals.png",
    }
    row = writer.catalog.get_run(run.run_id)
    prices = pd.read_csv(
        writer.catalog.relative_path(row["artifact_dir"]) / "price_data.csv"
    )
    assert prices.columns.tolist() == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert (prices["close"] == 400).all()
    assert verify.verify_run(writer.catalog, run.run_id)["ok"]


def test_runner_error_retains_catalog_reason(api, publisher, tmp_path, monkeypatch):
    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    config.write_text(
        "strategy: {trade_mode: options, signal_system: demo}\n"
        "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
        "options: {target_dte: 0}\n"
        "data: {options_loader_source: thetadata}\n"
    )
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    spec = runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))

    def fail(spec, effective, protocol, directory, hooks):
        assert protocol["options_loader_source"] == "thetadata"
        raise OSError("equity feed unavailable")

    monkeypatch.setattr(service, "_execute", fail)
    with pytest.raises(runner.RunnerError, match="equity feed unavailable") as exc:
        service.run(spec)
    row = writer.catalog.get_run(exc.value.run_id)
    assert row["status"] == "FAILED"
    assert row["failure_reason"] == "equity feed unavailable"


@pytest.mark.parametrize("change_config", [False, True])
def test_walk_forward_checks_frozen_effective_config_before_oos_engine(
    api,
    publisher,
    tmp_path,
    monkeypatch,
    write_raw,
    change_config,
):
    from src.experiments.walk_forward import run_walk_forward

    runner = api("runner_service")
    writer = publisher()
    config = tmp_path / "params.yaml"
    original = (
        "strategy: {trade_mode: equities, signal_system: demo}\n"
        "exits: {profit_target_pct: 17, stop_loss_pct: 12}\n"
    )
    config.write_text(original)
    spec = runner.RunSpec("databento", "2025-01-02", "2025-01-03", str(config))
    holdout = replace(spec, start="2025-01-06", end="2025-01-07")
    service = runner.BacktestRunnerService(catalog=writer.catalog, publisher=writer)
    calls = []

    def engine(spec, effective, protocol, stage, hooks):
        calls.append(spec.role)
        receipt = write_raw(stage)
        if spec.role == "oos_validation":
            for file in stage.glob("*.csv"):
                file.write_bytes(
                    file.read_bytes()
                    .replace(b"2025-01-02", b"2025-01-06")
                    .replace(b"2025-01-03", b"2025-01-07")
                )
            receipt = {**receipt, "actual_start": spec.start, "actual_end": spec.end}
        return receipt

    def run(spec, *, hooks=None):
        if change_config and spec.role == "oos_validation":
            config.write_text(
                original.replace("profit_target_pct: 17", "profit_target_pct: 90")
            )
        return service.run(spec, hooks=hooks)

    monkeypatch.setattr(service, "_execute", engine)
    result = run_walk_forward(
        writer.catalog, spec, holdout, [{"exits.stop_loss_pct": 20}], runner=run
    )
    validation = result["validation"]
    if change_config:
        assert calls == ["walk_forward_is"]
        assert validation["experiment"]["status"] == "FAILED"
        assert "frozen IS configuration" in validation["candidates"][0]["reason"]
    else:
        assert calls == ["walk_forward_is", "oos_validation"]
        assert validation["experiment"]["status"] == "COMPLETED"
        assert validation["dsr"]["dsr"] is None
        assert validation["dsr"]["psr"] is not None
        candidate = result["selection"]["experiment"]["selected_candidate_id"]
        run_id = validation["candidates"][0]["run_id"]
        assert any(
            row["relation_type"] == "oos_validates_selected_candidate"
            and row["parent_id"] == candidate
            for row in writer.catalog.relationship_rows("run", run_id)
        )
        assert api("verification").verify_run(writer.catalog, run_id)["ok"]


def bars_for(*days):
    return "".join(
        f"{day} 14:30:00+00:00,400,401,399,400.5,1000\n"
        f"{day} 14:35:00+00:00,400.5,402,400,401.5,900\n"
        for day in days
    )


HEADER = "timestamp,open,high,low,close,volume\n"


def test_coverage_hint_measures_real_sessions_from_the_monthly_layout(api, tmp_path):
    runner = api("runner_service")
    monthly = tmp_path / "5min" / "2025" / "QQQ_5min_202501.csv"
    monthly.parent.mkdir(parents=True)
    monthly.write_text(HEADER + bars_for("2025-01-02", "2025-01-03"), encoding="utf-8")

    full = runner._coverage_hint(tmp_path / "5min", "2025-01-02", "2025-01-03")
    assert full["local_months"] == ["202501"] and full["missing_months"] == []
    assert full["coverage_pct"] == 100.0 and full["missing_sessions"] == []
    assert "missing_sessions_truncated" not in full

    partial = runner._coverage_hint(tmp_path / "5min", "2025-01-02", "2025-01-06")
    assert partial["coverage_pct"] == 66.67 and partial["missing_sessions"] == [
        "2025-01-06"
    ]
    assert partial["missing_months"] == []

    absent = runner._coverage_hint(tmp_path / "5min", "2025-02-03", "2025-02-04")
    assert absent["coverage_pct"] == 0.0 and absent["missing_sessions"] == [
        "2025-02-03",
        "2025-02-04",
    ]
    assert absent["missing_months"] == ["202502"]


def test_coverage_hint_leaves_coverage_absent_when_it_cannot_be_derived(api, tmp_path):
    runner = api("runner_service")

    span = tmp_path / "tv" / "QQQ_5min_2025-01-02_to_2025-01-31.csv"
    span.parent.mkdir(parents=True)
    span.write_text(HEADER + bars_for("2025-01-02"), encoding="utf-8")
    hint = runner._coverage_hint(span, "2025-01-02", "2025-01-03")
    assert hint["local_months"] == ["202501"] and hint["local_files_present"] is True
    assert "coverage_pct" not in hint and "missing_sessions" not in hint

    empty = runner._coverage_hint(tmp_path / "absent", "2025-01-02", "2025-01-03")
    assert empty["local_files_present"] is False and "coverage_pct" not in empty

    monthly = tmp_path / "5min" / "2025" / "QQQ_5min_202501.csv"
    monthly.parent.mkdir(parents=True)
    for text in ("not,a,csv\n", "2025-01-02 14:30:00+00:00,400,401,399,400.5,1000\n"):
        monthly.write_text(text, encoding="utf-8")
        broken = runner._coverage_hint(tmp_path / "5min", "2025-01-02", "2025-01-03")
        assert "coverage_pct" not in broken and "missing_sessions" not in broken, text
    monthly.write_text(
        HEADER + bars_for("2025-01-02", "2025-01-03") + "\n\n", encoding="utf-8"
    )
    assert (
        runner._coverage_hint(tmp_path / "5min", "2025-01-02", "2025-01-03")[
            "coverage_pct"
        ]
        == 100.0
    )

    (tmp_path / "5min" / "2025" / "QQQ_5min_2025-01-02_to_2025-01-31.csv").write_text(
        HEADER, encoding="utf-8"
    )
    monthly.write_text(HEADER + bars_for("2025-01-02"), encoding="utf-8")
    mixed = runner._coverage_hint(tmp_path / "5min", "2025-01-02", "2025-01-03")
    assert "coverage_pct" not in mixed


def test_coverage_hint_caps_the_missing_session_list(api, tmp_path):
    runner = api("runner_service")
    monthly = tmp_path / "5min" / "2025" / "QQQ_5min_202501.csv"
    monthly.parent.mkdir(parents=True)
    monthly.write_text(HEADER, encoding="utf-8")
    hint = runner._coverage_hint(tmp_path / "5min", "2025-01-02", "2026-12-31")
    sessions = runner._sessions("2025-01-02", "2026-12-31")
    assert hint["coverage_pct"] == 0.0 and len(sessions) > 400
    assert (
        len(hint["missing_sessions"]) == 400
        and hint["missing_sessions_truncated"] is True
    )
    assert hint["missing_sessions"] == sorted(sessions)[:400]

    assert hint["local_months"] == ["202501"] and len(hint["missing_months"]) == 23
