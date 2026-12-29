from unittest.mock import Mock

import pytest

from main_runner import base_runner
from main_runner.run_backtest_theta import ThetaDataRunner


def test_legacy_theta_flags_reach_catalog_service(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("strategy: {label: baseline, trade_mode: options}\n")
    service = Mock()
    monkeypatch.setattr(base_runner, "BacktestRunnerService", lambda root: service)
    monkeypatch.setenv("QUANTENGINE_RESULTS_ROOT", str(tmp_path))

    ThetaDataRunner().run(["--config", str(config), "2026-01-02", "2026-01-05", "--mc"])

    spec = service.run.call_args.args[0]
    assert (spec.source, spec.start, spec.end) == (
        "databento",
        "2026-01-02",
        "2026-01-05",
    )
    assert spec.parameters == {"data.options_loader_source": "thetadata"}
    assert spec.run_monte_carlo is True


def test_invalid_sizing_does_not_construct_service(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(base_runner, "BacktestRunnerService", factory)
    with pytest.raises(SystemExit) as error:
        ThetaDataRunner().run(
            ["2026-01-02", "2026-01-05", "--sizing-tolerance", "oops"]
        )
    assert error.value.code == 1
    factory.assert_not_called()


def test_legacy_runner_publishes_each_enabled_trading_strategy(monkeypatch, tmp_path):
    config = tmp_path / "multi.yaml"
    config.write_text(
        "strategy: {label: base, trade_mode: options}\n"
        "strategies:\n"
        "  - strategy: {label: first}\n"
        "  - enabled: false\n"
        "    strategy: {label: disabled}\n"
        "  - strategy: {label: second}\n"
    )
    service = Mock()
    monkeypatch.setattr(base_runner, "BacktestRunnerService", lambda root: service)
    ThetaDataRunner().run(["2026-01-02", "--config", str(config), "2026-01-05"])

    assert [call.args[0].label for call in service.run.call_args_list] == [
        "first",
        "second",
    ]
