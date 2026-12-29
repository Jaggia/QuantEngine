import json
import logging

import pytest

logger = logging.getLogger(__name__)


def inputs(api, protocol, receipt, seed_git):
    return dict(
        run_id="test-run",
        protocol={
            **protocol,
            **{k: receipt[k] for k in ("actual_start", "actual_end")},
            "git": seed_git,
        },
        coverage=receipt["coverage"],
        provenance=api("provenance")
        .resolve_provenance(protocol["provenance_id"])
        .to_dict(),
        engine_invariants_passed=True,
    )


def test_metrics_from_csv_exact_values(
    api, tmp_path, write_raw, protocol, receipt, seed_git
):
    io = api("metrics_io")
    write_raw(tmp_path)
    doc = io.backtest_metrics_v1(tmp_path, **inputs(api, protocol, receipt, seed_git))
    stats = doc["metrics"]
    assert doc["reportability"] == {"status": "REPORTABLE", "reasons": []}
    assert stats["total_trades"] == 3
    assert stats["total_pnl"] == 14
    assert stats["profit_factor"] == 3
    assert stats["max_drawdown_pct"] == -7 / 110 * 100
    assert stats["psr"] == pytest.approx(0.7073810355675534, abs=1e-6)
    assert doc["trade_sharpe"]["returns"] == [0.1, -0.07, 0.11]
    assert doc["benchmark"]["return_pct"] == pytest.approx(1.0)
    assert doc["metrics"].get("dsr") is None
    io.write_metrics(tmp_path / "metrics.json", doc)
    assert json.loads((tmp_path / "metrics.json").read_bytes()) == doc
    report = io.render_report_md(doc, {"label": "fixture"})
    assert "REPORTABLE" in report and "fixture" in report and "14.00" in report
    assert (
        "| PSR |" in report
        and "| Total P&L |" in report
        and "| Profit factor |" in report
    )
    assert "| Psr |" not in report and "| Total pnl |" not in report


@pytest.mark.parametrize(
    ("filename", "before", "after", "reason"),
    [
        ("backtest.csv", ",10,10", ",nan,10", "invalid_trades"),
        ("backtest.csv", "-05:00", "", "invalid_trades"),
        (
            "equity_data.csv",
            "09:35:00-05:00,110",
            "09:25:00-05:00,110",
            "invalid_equity",
        ),
        (
            "price_data.csv",
            "09:35:00-05:00,404",
            "09:35:01-05:00,404",
            "missing_benchmark_alignment",
        ),
    ],
)
def test_invalid_artifacts_downgrade(
    api,
    tmp_path,
    write_raw,
    protocol,
    receipt,
    seed_git,
    filename,
    before,
    after,
    reason,
):
    write_raw(tmp_path)
    path = tmp_path / filename
    path.write_text(path.read_text().replace(before, after))
    doc = api("metrics_io").backtest_metrics_v1(
        tmp_path, **inputs(api, protocol, receipt, seed_git)
    )
    assert doc["reportability"]["status"] == "NOT_REPORTABLE"
    assert reason in doc["reportability"]["reasons"]


@pytest.mark.parametrize(
    "rate, reason",
    [(5.0, "excessive_stale_exits"), (1.0, "nonzero_stale_exits"), (0.0, None)],
)
def test_exits_on_stale_marks_affect_reportability(
    api, tmp_path, write_raw, protocol, receipt, seed_git, rate, reason
):
    write_raw(tmp_path)

    def reportability(**coverage):
        kwargs = inputs(api, protocol, receipt, seed_git)
        kwargs["coverage"] = {**kwargs["coverage"], **coverage}
        return api("metrics_io").backtest_metrics_v1(tmp_path, **kwargs)[
            "reportability"
        ]

    before, after = reportability(), reportability(stale_exit_rate=rate)
    assert set(after["reasons"]) - set(before["reasons"]) == ({reason} - {None})
    if rate == 5.0:
        assert after["status"] == "NOT_REPORTABLE"


def test_coverage_invariants_ledger_and_missing_benchmark(
    api, tmp_path, write_raw, protocol, receipt, seed_git
):
    write_raw(tmp_path)
    (tmp_path / "price_data.csv").unlink()
    kwargs = inputs(api, protocol, receipt, dict(seed_git, dirty=True))
    kwargs.update(
        engine_invariants_passed=False,
        ledger_restrictions=["coverage_reserved"],
        provenance={},
    )
    kwargs["coverage"].update(date_coverage_pct=90, cache_misses=1, fills=2)
    doc = api("metrics_io").backtest_metrics_v1(tmp_path, **kwargs)
    assert {
        "incomplete_artifact_set",
        "insufficient_date_coverage",
        "excessive_cache_misses",
        "unknown_provenance",
        "engine_invariants_failed",
        "dirty_protocol_metadata",
        "coverage_reserved",
    } <= set(doc["reportability"]["reasons"])
