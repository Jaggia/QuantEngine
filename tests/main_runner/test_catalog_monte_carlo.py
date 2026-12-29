import sys

from main_runner import run_monte_carlo
from src.results.catalog import ResultsCatalog


def test_postprocess_resolves_run_id_without_mutating_bundle(monkeypatch, tmp_path):
    bundle = tmp_path / "artifacts/2026-01-02/any-run"
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text("{}")
    (bundle / "config.yaml").write_text("strategy: {}")
    (bundle / "backtest.csv").write_text("pnl\n1\n2\n3\n4\n5\n")
    monkeypatch.setattr(
        ResultsCatalog,
        "get_run",
        lambda self, run_id: {"artifact_dir": "artifacts/2026-01-02/any-run"},
    )
    monkeypatch.setattr(
        sys, "argv", ["program", "any-run", "--results-root", str(tmp_path)]
    )

    def simulate(results_dir, config, **options):
        from pathlib import Path

        path = Path(results_dir)
        assert (path / "backtest.csv").is_file()
        (path / "monte_carlo").mkdir()
        (path / "monte_carlo/report.md").write_text("MC output")

    monkeypatch.setattr(run_monte_carlo, "run_monte_carlo", simulate)
    run_monte_carlo.main()
    assert not (bundle / "monte_carlo").exists()
    assert (
        tmp_path / "derived/any-run/monte_carlo/report.md"
    ).read_text() == "MC output"
