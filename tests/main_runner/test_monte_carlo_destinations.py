import sys

import pytest

from main_runner import run_monte_carlo


def _bundle(directory, *, manifest=False):
    directory.mkdir(parents=True)
    (directory / "config.yaml").write_text("strategy: {}\n")
    (directory / "backtest.csv").write_text("pnl\n1\n2\n3\n4\n5\n")
    if manifest:
        (directory / "manifest.json").write_text("{}")


@pytest.fixture
def fake_simulate(monkeypatch):
    calls = []

    def simulate(results_dir, config, **options):
        from pathlib import Path

        calls.append(Path(results_dir))
        (Path(results_dir) / "monte_carlo").mkdir()
        (Path(results_dir) / "monte_carlo/report.md").write_text("MC output")

    monkeypatch.setattr(run_monte_carlo, "run_monte_carlo", simulate)
    return calls


@pytest.mark.parametrize("parent", ["scratch", "live", "paper", "replay", "_archive"])
def test_manifest_less_directory_simulates_in_place(
    tmp_path, monkeypatch, fake_simulate, parent
):

    root = tmp_path / "results"
    source = root / parent / "run"
    _bundle(source)
    monkeypatch.setattr(
        sys, "argv", ["program", str(source), "--results-root", str(root)]
    )
    run_monte_carlo.main()
    assert fake_simulate == [source.resolve()]
    assert (source / "monte_carlo/report.md").read_text() == "MC output"


def test_cataloged_run_writes_exactly_under_derived(
    tmp_path, monkeypatch, fake_simulate
):
    bundle = tmp_path / "results" / "artifacts" / "2026-01-02" / "any-run"
    _bundle(bundle, manifest=True)
    monkeypatch.setattr(
        run_monte_carlo.ResultsCatalog,
        "get_run",
        lambda self, run_id: {"artifact_dir": "artifacts/2026-01-02/any-run"},
    )
    monkeypatch.setattr(
        sys, "argv", ["program", "any-run", "--results-root", str(tmp_path / "results")]
    )
    run_monte_carlo.main()
    derived = tmp_path / "results" / "derived" / "any-run"
    assert (derived / "monte_carlo/report.md").read_text() == "MC output"
    assert not (bundle / "monte_carlo").exists()

    written = [p for p in (tmp_path / "results").rglob("report.md")]
    assert written == [derived / "monte_carlo/report.md"]


def test_cataloged_run_whose_derived_destination_escapes_is_refused(
    tmp_path, monkeypatch, fake_simulate
):

    bundle = tmp_path / "results" / "artifacts" / "2026-01-02" / "any-run"
    _bundle(bundle, manifest=True)
    monkeypatch.setattr(
        run_monte_carlo.ResultsCatalog,
        "get_run",
        lambda self, run_id: {"artifact_dir": "artifacts/2026-01-02/any-run"},
    )

    monkeypatch.setattr(
        run_monte_carlo,
        "_source",
        lambda run, root: (
            bundle,
            tmp_path / "results" / "other" / "derived" / "any-run",
            root,
        ),
    )
    monkeypatch.setattr(
        sys, "argv", ["program", "any-run", "--results-root", str(tmp_path / "results")]
    )
    with pytest.raises(SystemExit):
        run_monte_carlo.cli()
    assert fake_simulate == [] and not (tmp_path / "results" / "other").exists()


def test_external_artifact_directory_as_sole_argument_writes_under_its_owning_root(
    tmp_path, monkeypatch, fake_simulate
):
    owning, default = tmp_path / "A", tmp_path / "B"
    bundle = owning / "artifacts" / "2026-01-02" / "ext-run"
    _bundle(bundle, manifest=True)
    monkeypatch.setattr(
        sys, "argv", ["program", str(bundle), "--results-root", str(default)]
    )
    run_monte_carlo.main()
    derived = owning / "derived" / "ext-run"
    assert (derived / "monte_carlo/report.md").read_text() == "MC output"
    assert not (bundle / "monte_carlo").exists()
    assert not (default / "derived").exists()
    assert [p for p in tmp_path.rglob("report.md")] == [
        derived / "monte_carlo/report.md"
    ]
