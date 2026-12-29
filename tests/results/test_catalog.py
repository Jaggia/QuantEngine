import json
import logging
import math
import shutil
import sqlite3
from unittest.mock import patch

import pytest

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("contents", [b"", b"definitely corrupt", None])
def test_existing_invalid_database_requires_explicit_rebuild(api, tmp_path, contents):
    module = api("catalog")
    path = tmp_path / "catalog.sqlite3"
    if contents is None:
        with sqlite3.connect(path) as connection:
            connection.execute("PRAGMA user_version=99")
            connection.execute("CREATE TABLE marker (id INTEGER)")
    else:
        path.write_bytes(contents)
    with pytest.raises(module.CatalogError, match="rebuild-catalog"):
        module.ResultsCatalog(tmp_path)
    assert module.ResultsCatalog.rebuild_catalog(tmp_path)["indexed_runs"] == 0
    assert module.ResultsCatalog(tmp_path).health()["foreign_keys"]


def test_double_rebuild_quarantines_tamper_and_excludes_roots(
    api, tmp_path, publisher, request_doc, write_raw
):
    writer = publisher()
    writer.run_id_factory = iter(["valid", "tampered"]).__next__
    writer.publish(request_doc, write_raw)
    writer.publish(request_doc, write_raw)
    catalog = writer.catalog
    for directory in ("_archive", "live", "paper", "replay"):
        shutil.copytree(tmp_path / "artifacts", tmp_path / directory)
    bad = tmp_path / "artifacts" / "2026-12-05" / "tampered" / "backtest.csv"
    bad.write_bytes(bad.read_bytes().replace(b",10,10", b",11,10"))
    catalog.register_running("stale")
    first = catalog.rebuild_from_artifacts()
    rows = catalog.run_rows()
    second = catalog.rebuild_from_artifacts()
    assert catalog.run_rows() == rows
    assert first["indexed_runs"] == second["indexed_runs"] == 1
    assert first["stale_aborted"] == 1
    assert "hash mismatch" in catalog.get_run("tampered")["failure_reason"]
    assert catalog.get_run("stale")["status"] == "ABORTED"
    assert catalog.health()["manifest_count"] == 1
    with pytest.raises(ValueError, match="relative path"):
        catalog.relative_path("../escape")
    with pytest.raises(FileExistsError, match="valid"):
        catalog.register_running("valid")
    with pytest.raises(ValueError, match="transition"):
        catalog.mark_failed("valid", "already done")


def test_candidate_registration_and_rebuild_preserve_dsr_inputs(
    api, publisher, request_doc, write_raw, tmp_path
):
    from dataclasses import replace

    writer = publisher()
    catalog = writer.catalog
    candidate = api("identity").candidate_id(
        request_doc.candidate_parameters, request_doc.candidate_fields
    )
    catalog.write_experiment(
        "trial",
        label="Trial",
        kind="grid_search",
        status="RUNNING",
        selection_metric="per_trade_raw_ddof1_v1",
        selection_window=["2025-01-02", "2025-01-03"],
    )
    catalog.write_candidate(
        "trial", candidate, request_doc.candidate_parameters, status="PENDING"
    )
    relation = api("manifest").Relationship(
        "selects", "experiment", "trial", "candidate", candidate
    )
    run = writer.publish(
        replace(
            request_doc,
            experiment_id="trial",
            relationships=(relation,),
            experiment={
                "label": "Trial",
                "kind": "grid_search",
                "status": "RUNNING",
                "selection_metric": "per_trade_raw_ddof1_v1",
                "selection_window": ["2025-01-02", "2025-01-03"],
            },
        ),
        write_raw,
    )
    row = catalog.candidate_rows("trial")[0]
    assert row["run_id"] == run.run_id and row["status"] == "VALID"
    assert row["trade_returns_json"] == "[0.1,-0.07,0.11]"
    assert row["raw_sharpe"] == pytest.approx(14 / math.sqrt(921))
    assert row["artifact_sha256"]
    assert any(
        r["relation_type"] == "selects"
        for r in catalog.relationship_rows("experiment", "trial")
    )
    catalog.db_path.unlink()
    assert (
        api("catalog").ResultsCatalog.rebuild_catalog(tmp_path)["indexed_experiments"]
        == 1
    )
    rebuilt = api("catalog").ResultsCatalog(tmp_path)
    assert rebuilt.candidate_rows("trial") == [row]


def test_foreign_key_rejects_missing_relationship_endpoint(api, tmp_path):
    catalog = api("catalog").ResultsCatalog(tmp_path)
    relation = api("manifest").Relationship(
        "repeats", "run", "missing", "run", "orphan"
    )
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        catalog.add_relationship(relation)
    assert catalog.relationship_rows("run", "missing") == []


def test_rebuild_repairs_missing_index_rows(publisher, request_doc, write_raw):
    writer = publisher()
    run = writer.publish(request_doc, write_raw)
    with sqlite3.connect(writer.catalog.db_path) as connection:
        connection.execute("DELETE FROM metrics WHERE run_id=?", (run.run_id,))
        connection.execute("DELETE FROM artifacts WHERE run_id=?", (run.run_id,))
    writer.catalog.rebuild_from_artifacts()
    assert writer.catalog.get_run(run.run_id)["metrics_json"]
    assert len(writer.catalog.artifact_rows(run.run_id)) == len(run.artifacts)


def _write_snapshot(root, experiment_id, doc):
    sidecar = root / "experiments" / experiment_id
    sidecar.mkdir(parents=True, exist_ok=True)
    (sidecar / "experiment.json").write_text(
        json.dumps(doc) if isinstance(doc, dict) else doc
    )


def test_rebuild_quarantines_bad_experiment_sidecars_and_continues(
    api, publisher, request_doc, write_raw, caplog
):
    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    catalog = writer.catalog
    root = catalog.root
    _write_snapshot(root, "badexp", "{not json")
    _write_snapshot(root, "futureexp", {"schema_version": 2})
    _write_snapshot(
        root,
        "wrongid",
        {
            "schema_version": 1,
            "revision": 1,
            "experiment": {"experiment_id": "other"},
            "candidates": {},
            "relationships": [],
        },
    )

    (root / "experiments" / "direxp").mkdir(parents=True)
    (root / "experiments" / "direxp" / "experiment.json").mkdir()

    catalog.db_path.unlink()
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1

    assert sorted(summary["quarantined_experiments"]) == sorted(
        f"experiments/{name}/experiment.json"
        for name in ("badexp", "direxp", "futureexp", "wrongid")
    )
    assert "experiments/badexp/experiment.json" in caplog.text
    rebuilt = api("catalog").ResultsCatalog(root)
    rows = rebuilt.run_rows()
    assert [row["run_id"] for row in rows] == [run.run_id]
    assert rows[0]["status"] == "COMPLETED"
    assert rebuilt.get_run(run.run_id)["metrics_json"]
    assert rebuilt.experiment_rows() == []

    assert (
        root / "experiments" / "badexp" / "experiment.json"
    ).read_text() == "{not json"
    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1
    assert len(again["quarantined_experiments"]) == 4
    assert rebuilt.run_rows() == rows


def test_bad_experiment_sidecar_does_not_block_valid_experiment_recovery(
    api, publisher, request_doc, write_raw, tmp_path
):
    from dataclasses import replace

    writer = publisher()
    catalog = writer.catalog
    candidate = api("identity").candidate_id(
        request_doc.candidate_parameters, request_doc.candidate_fields
    )
    catalog.write_experiment(
        "trial", label="Trial", kind="grid_search", status="RUNNING"
    )
    catalog.write_candidate(
        "trial", candidate, request_doc.candidate_parameters, status="PENDING"
    )
    relation = api("manifest").Relationship(
        "selects", "experiment", "trial", "candidate", candidate
    )
    writer.publish(
        replace(
            request_doc,
            experiment_id="trial",
            relationships=(relation,),
            experiment={"label": "Trial", "kind": "grid_search", "status": "RUNNING"},
        ),
        write_raw,
    )
    _write_snapshot(catalog.root, "junk", "{")
    catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(tmp_path)
    assert summary["indexed_experiments"] == 1
    assert api("catalog").ResultsCatalog(tmp_path).candidate_rows("trial")[0]["run_id"]


def test_symlinked_catalog_is_invalid_and_rebuildable(api, tmp_path):
    module = api("catalog")
    target_root = tmp_path / "target"
    target = module.ResultsCatalog(target_root).db_path
    link = tmp_path / "catalog.sqlite3"
    link.symlink_to(target)
    before = target.read_bytes()
    with pytest.raises(module.InvalidCatalogError, match="rebuild-catalog"):
        module.ResultsCatalog(tmp_path)
    assert link.is_symlink()
    summary = module.ResultsCatalog.rebuild_catalog(tmp_path)
    assert summary["indexed_runs"] == 0
    assert not link.is_symlink() and link.is_file()
    assert module.ResultsCatalog(tmp_path).health()["foreign_keys"]
    backups = list(tmp_path.glob(".invalid-catalog-*"))
    assert len(backups) == 1
    moved = backups[0] / "catalog.sqlite3"
    assert moved.is_symlink() and moved.resolve() == target.resolve()
    assert target.read_bytes() == before

    catalog = module.ResultsCatalog(tmp_path)
    catalog.db_path.unlink()
    link.symlink_to(tmp_path / "does-not-exist")
    with pytest.raises(module.InvalidCatalogError):
        module.ResultsCatalog(tmp_path)
    assert module.ResultsCatalog.rebuild_catalog(tmp_path)["indexed_runs"] == 0
    assert len(list(tmp_path.glob(".invalid-catalog-*"))) == 2
    assert not (tmp_path / "does-not-exist").exists()


def test_symlinked_destination_raises_file_exists_and_leaves_target(
    api, publisher, request_doc, write_raw, tmp_path
):
    writer = publisher()
    writer.run_id_factory = iter(["dup", "dup", "dup"]).__next__
    writer.publish(request_doc, write_raw)
    destination = tmp_path / "artifacts" / "2026-12-05" / "dup"
    moved = tmp_path / "elsewhere"
    destination.rename(moved)
    destination.symlink_to(moved)
    calls = []

    def forbidden(_):
        calls.append(1)
        return write_raw(_)

    with pytest.raises(FileExistsError):
        writer.publish(request_doc, forbidden)
    assert calls == []
    assert destination.is_symlink() and moved.is_dir()
    assert not list((tmp_path / "artifacts").glob("*/.*.tmp-*"))
    destination.unlink()
    destination.symlink_to(tmp_path / "missing-target")
    with pytest.raises(FileExistsError):
        writer.publish(request_doc, forbidden)
    assert calls == []
    assert destination.is_symlink() and not (tmp_path / "missing-target").exists()


def test_run_id_collision_with_failed_row_is_file_exists(
    api, publisher, request_doc, write_raw
):
    writer = publisher()
    writer.run_id_factory = iter(["again", "again"]).__next__
    with pytest.raises(RuntimeError):
        writer.publish(
            request_doc, lambda _: (_ for _ in ()).throw(RuntimeError("first attempt"))
        )
    row = writer.catalog.get_run("again")
    assert row["status"] == "FAILED"
    calls = []

    def forbidden(_):
        calls.append(1)
        return write_raw(_)

    with pytest.raises(FileExistsError):
        writer.publish(request_doc, forbidden)
    assert calls == []
    assert writer.catalog.get_run("again") == row
    assert not list((writer.catalog.root / "artifacts").glob("*/.*.tmp-*"))


def test_direct_sql_status_regression_is_rejected_by_trigger(api, tmp_path):
    catalog = api("catalog").ResultsCatalog(tmp_path)
    catalog.register_running("transition")
    with sqlite3.connect(catalog.db_path) as connection:
        connection.execute(
            "UPDATE runs SET status='COMPLETED' WHERE run_id='transition'"
        )
    with pytest.raises(sqlite3.IntegrityError, match="illegal run status transition"):
        with sqlite3.connect(catalog.db_path) as connection:
            connection.execute(
                "UPDATE runs SET status='RUNNING' WHERE run_id='transition'"
            )
    assert catalog.get_run("transition")["status"] == "COMPLETED"


def test_rebuild_of_duplicate_run_id_keeps_one_completed_run_and_files_a_receipt(
    api, publisher, request_doc, write_raw, tmp_path
):
    writer = publisher()
    writer.run_id_factory = iter(["shared"]).__next__
    first = writer.publish(request_doc, write_raw)
    assert first.run_id == "shared"

    shutil.copytree(
        tmp_path / "artifacts" / "2026-12-05" / "shared",
        tmp_path / "artifacts" / "2026-12-06" / "shared",
    )
    catalog = writer.catalog
    catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(tmp_path)
    rebuilt = api("catalog").ResultsCatalog(tmp_path)
    rows = rebuilt.run_rows()
    completed = [row for row in rows if row["run_id"] == "shared"]
    assert len(completed) == 1 and completed[0]["status"] == "COMPLETED"
    assert completed[0]["reportability"] == "REPORTABLE"
    assert summary["indexed_runs"] == 1
    assert len(summary["quarantined"]) == 1

    failed = [row for row in rows if row["status"] == "FAILED"]
    assert len(failed) == 1 and failed[0]["run_id"].startswith("quarantine-")
    assert "Duplicate run identity" in failed[0]["failure_reason"]


def test_stale_receipt_does_not_displace_a_valid_bundle_with_the_same_run_id(
    api, publisher, request_doc, write_raw, tmp_path
):
    writer = publisher()
    writer.run_id_factory = iter(["victim"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    assert run.run_id == "victim"

    receipt_dir = root / "artifacts" / ".quarantine" / "2026-12-05" / "victim"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "failure.json").write_text(
        json.dumps(
            {
                "relative": "artifacts/2026-12-05/victim",
                "failure_reason": "hash mismatch (stale)",
            }
        )
    )
    (receipt_dir / "bundle").mkdir()
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(tmp_path)
    rebuilt = api("catalog").ResultsCatalog(tmp_path)
    row = rebuilt.get_run("victim")
    assert row is not None and row["status"] == "COMPLETED"
    assert row["artifact_dir"] == "artifacts/2026-12-05/victim"
    failed = [item for item in rebuilt.run_rows() if item["status"] == "FAILED"]
    assert len(failed) == 1 and failed[0]["run_id"].startswith("quarantine-")
    assert "stale" in failed[0]["failure_reason"]

    again = rebuilt.rebuild_from_artifacts()
    assert (
        again["indexed_runs"] == summary["indexed_runs"] == 1
        and again["quarantined"] == []
    )
    assert rebuilt.get_run("victim")["status"] == "COMPLETED"
    assert len([item for item in rebuilt.run_rows() if item["status"] == "FAILED"]) == 1


def test_incomplete_experiment_sidecar_is_reported_not_fatal(
    api, publisher, request_doc, write_raw, caplog
):
    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    catalog = writer.catalog
    root = catalog.root

    _write_snapshot(
        root,
        "halfexp",
        {
            "schema_version": 1,
            "revision": 3,
            "experiment": {
                "experiment_id": "halfexp",
                "label": "Half",
                "kind": "grid_search",
                "status": "RUNNING",
            },
        },
    )
    catalog.db_path.unlink()
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1
    assert summary["quarantined_experiments"] == ["experiments/halfexp/experiment.json"]
    assert "experiments/halfexp/experiment.json" in caplog.text
    rebuilt = api("catalog").ResultsCatalog(root)
    row = rebuilt.get_run(run.run_id)
    assert row["status"] == "COMPLETED" and row["metrics_json"]
    assert rebuilt.experiment_rows() == []

    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1
    assert again["quarantined_experiments"] == ["experiments/halfexp/experiment.json"]
    assert rebuilt.get_run(run.run_id) == row


@pytest.mark.parametrize(
    "doc",
    [
        {
            "schema_version": 1,
            "revision": 1,
            "experiment": {"experiment_id": "bad"},
            "candidates": [],
            "relationships": [],
        },
        {
            "schema_version": 1,
            "revision": "1",
            "experiment": {"experiment_id": "bad"},
            "candidates": {},
            "relationships": [],
        },
        {
            "schema_version": 1,
            "revision": 1,
            "experiment": "bad",
            "candidates": {},
            "relationships": [],
        },
    ],
)
def test_malformed_snapshot_shapes_are_reported_at_load_time(
    api, publisher, request_doc, write_raw, doc
):
    writer = publisher()
    writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(root, "bad", doc)
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1
    assert summary["quarantined_experiments"] == ["experiments/bad/experiment.json"]


def test_restore_time_failure_is_isolated_per_snapshot(
    api, publisher, request_doc, write_raw, caplog
):
    module = api("catalog")
    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "exp",
        {
            "schema_version": 1,
            "revision": 1,
            "experiment": {
                "experiment_id": "exp",
                "label": "Exp",
                "kind": "grid_search",
                "status": "RUNNING",
            },
            "candidates": {},
            "relationships": [],
        },
    )
    writer.catalog.db_path.unlink()
    real = module.ResultsCatalog._restore_experiment_snapshot
    calls = []

    def flaky(self, db, snapshot, *, recover=False, prime=False, final_runs=None):
        if not prime:
            calls.append(snapshot["experiment"]["experiment_id"])
            raise sqlite3.OperationalError("injected restore failure")
        return real(
            self, db, snapshot, recover=recover, prime=prime, final_runs=final_runs
        )

    with (
        caplog.at_level(logging.WARNING),
        patch.object(module.ResultsCatalog, "_restore_experiment_snapshot", flaky),
    ):
        summary = module.ResultsCatalog.rebuild_catalog(root)
    assert calls == ["exp"]
    assert summary["indexed_runs"] == 1
    assert summary["quarantined_experiments"] == ["experiments/exp/experiment.json"]
    assert "could not be restored" in caplog.text
    rebuilt = module.ResultsCatalog(root)
    assert rebuilt.get_run(run.run_id)["status"] == "COMPLETED"


def test_relationship_failure_quarantines_the_bundle_and_replaces_the_completed_row(
    api, publisher, request_doc, write_raw, tmp_path
):
    writer = publisher()
    writer.run_id_factory = iter(["dangling"]).__next__
    writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    relative = "artifacts/2026-12-05/dangling"

    manifest_path = root / relative / "manifest.json"
    doc = json.loads(manifest_path.read_bytes())
    doc["relationships"].append(
        {
            "relation_type": "reproduces",
            "parent_type": "run",
            "parent_id": "dangling",
            "child_type": "run",
            "child_id": "never-indexed",
        }
    )
    manifest_path.write_text(json.dumps(doc))
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    rebuilt = api("catalog").ResultsCatalog(root)
    rows = rebuilt.run_rows()
    assert summary["indexed_runs"] == 0 and len(summary["quarantined"]) == 1

    assert [(row["run_id"], row["status"]) for row in rows] == [("dangling", "FAILED")]
    assert "Unresolved manifest relationship" in rows[0]["failure_reason"]
    assert rows[0]["artifact_dir"] is None
    health = rebuilt.health()
    assert (
        health["indexed_runs"],
        health["manifest_count"],
        health["missing_bundle_count"],
    ) == (0, 0, 0)
    quarantine = root / "artifacts/.quarantine/2026-12-05/dangling"
    assert (quarantine / "bundle/manifest.json").is_file()
    assert (
        json.loads((quarantine / "failure.json").read_bytes())["relative"] == relative
    )
    assert not (root / relative).exists()

    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 0 and again["quarantined"] == []
    assert rebuilt.run_rows() == rows
    assert rebuilt.health()["indexed_runs"] == 0


def test_rebuild_marks_an_indexed_run_whose_bundle_vanished_as_failed(
    api, publisher, request_doc, write_raw
):

    writer = publisher()
    writer.run_id_factory = iter(["vanished"]).__next__
    run = writer.publish(request_doc, write_raw)
    catalog = writer.catalog
    assert catalog.get_run(run.run_id)["status"] == "COMPLETED"
    shutil.rmtree(catalog.root / "artifacts/2026-12-05/vanished")
    summary = catalog.rebuild_from_artifacts()
    rows = catalog.run_rows()
    assert summary["indexed_runs"] == 0
    assert [(row["run_id"], row["status"]) for row in rows] == [("vanished", "FAILED")]
    assert rows[0]["failure_reason"] == "Indexed artifact bundle is missing"
    assert catalog.health()["indexed_runs"] == 0


def _sidecar(experiment_id, *, selected="ghost", candidates=None, relationships=None):
    return {
        "schema_version": 1,
        "revision": 2,
        "experiment": {
            "experiment_id": experiment_id,
            "label": experiment_id,
            "kind": "grid_search",
            "status": "COMPLETED",
            "selected_candidate_id": selected,
        },
        "candidates": candidates or {},
        "relationships": relationships or [],
    }


def _assert_valid_run_intact(api, root, run):
    rebuilt = api("catalog").ResultsCatalog(root)
    row = rebuilt.get_run(run.run_id)
    assert row is not None and row["status"] == "COMPLETED" and row["metrics_json"]
    assert (root / "artifacts/2026-12-05" / run.run_id / "manifest.json").is_file()
    assert not (root / "artifacts/.quarantine").exists()
    return rebuilt


def test_sidecar_selecting_an_undefined_candidate_is_reported_not_fatal(
    api, publisher, request_doc, write_raw, caplog
):

    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "adirty",
        _sidecar(
            "adirty",
            relationships=[
                {
                    "relation_type": "selected_by",
                    "parent_type": "candidate",
                    "parent_id": "ghost",
                    "child_type": "experiment",
                    "child_id": "adirty",
                    "parent_experiment_id": "adirty",
                },
                {
                    "relation_type": "validates",
                    "parent_type": "experiment",
                    "parent_id": "nowhere",
                    "child_type": "run",
                    "child_id": run.run_id,
                },
            ],
        ),
    )
    writer.catalog.db_path.unlink()
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined"] == []
    assert summary["quarantined_experiments"] == ["experiments/adirty/experiment.json"]
    rebuilt = _assert_valid_run_intact(api, root, run)
    assert rebuilt.experiment_rows() == []
    assert "experiments/adirty/experiment.json" in caplog.text
    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1 and again["quarantined"] == []
    assert again["quarantined_experiments"] == ["experiments/adirty/experiment.json"]


def test_sidecar_relationship_to_unindexed_evidence_never_blames_a_valid_bundle(
    api, publisher, request_doc, write_raw, caplog
):

    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "adirty",
        _sidecar(
            "adirty",
            selected="c1",
            candidates={"c1": {"params": {"strategy.stop": 2}, "status": "VALID"}},
            relationships=[
                {
                    "relation_type": "validates",
                    "parent_type": "experiment",
                    "parent_id": "nowhere",
                    "child_type": "run",
                    "child_id": run.run_id,
                }
            ],
        ),
    )
    writer.catalog.db_path.unlink()
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined"] == []
    assert summary["quarantined_experiments"] == ["experiments/adirty/experiment.json"]
    _assert_valid_run_intact(api, root, run)
    assert "experiment nowhere" in caplog.text


def test_a_bad_sidecar_does_not_smear_onto_a_clean_one(
    api, publisher, request_doc, write_raw
):

    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(root, "a-dirty", _sidecar("a-dirty"))
    _write_snapshot(
        root,
        "b-clean",
        {
            "schema_version": 1,
            "revision": 3,
            "experiment": {
                "experiment_id": "b-clean",
                "label": "Clean",
                "kind": "grid_search",
                "status": "COMPLETED",
                "selected_candidate_id": "c1",
            },
            "candidates": {
                "c1": {
                    "params": {"strategy.stop": 2},
                    "status": "VALID",
                    "run_id": run.run_id,
                    "selection_metric": "per_trade_raw_ddof1_v1",
                }
            },
            "relationships": [
                {
                    "relation_type": "candidate_belongs_to_experiment",
                    "parent_type": "experiment",
                    "parent_id": "b-clean",
                    "child_type": "candidate",
                    "child_id": "c1",
                    "child_experiment_id": "b-clean",
                },
                {
                    "relation_type": "run_executes_candidate",
                    "parent_type": "candidate",
                    "parent_id": "c1",
                    "child_type": "run",
                    "child_id": run.run_id,
                    "parent_experiment_id": "b-clean",
                },
            ],
        },
    )
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined"] == []
    assert summary["quarantined_experiments"] == ["experiments/a-dirty/experiment.json"]
    rebuilt = _assert_valid_run_intact(api, root, run)
    assert [row["experiment_id"] for row in rebuilt.experiment_rows()] == ["b-clean"]
    candidates = rebuilt.candidate_rows("b-clean")
    assert [row["candidate_id"] for row in candidates] == ["c1"] and candidates[0][
        "run_id"
    ] == run.run_id
    assert {
        row["relation_type"]
        for row in rebuilt.relationship_rows("experiment", "b-clean")
    } == {"candidate_belongs_to_experiment", "run_executes_candidate"}


def test_sidecar_candidate_with_empty_run_id_is_rejected_not_fatal(
    api, publisher, request_doc, write_raw, caplog
):
    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "bad",
        _sidecar(
            "bad",
            selected="c",
            candidates={
                "c": {"params": {"strategy.stop": 2}, "status": "VALID", "run_id": ""}
            },
        ),
    )
    writer.catalog.db_path.unlink()
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined"] == []
    assert summary["quarantined_experiments"] == ["experiments/bad/experiment.json"]
    rebuilt = _assert_valid_run_intact(api, root, run)
    assert "experiments/bad/experiment.json" in caplog.text
    assert rebuilt.health()["foreign_key_errors"] == 0

    assert [row["run_id"] for row in rebuilt.candidate_rows("bad")] in ([], [None])

    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1 and again["quarantined_experiments"] == [
        "experiments/bad/experiment.json"
    ]
    assert [row["run_id"] for row in rebuilt.candidate_rows("bad")] in ([], [None])


def test_sidecar_candidate_run_id_absent_still_drops_the_link(
    api, publisher, request_doc, write_raw
):

    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "clean",
        {
            "schema_version": 1,
            "revision": 1,
            "experiment": {
                "experiment_id": "clean",
                "label": "C",
                "kind": "grid_search",
                "status": "COMPLETED",
                "selected_candidate_id": "c1",
            },
            "candidates": {"c1": {"params": {"strategy.stop": 2}, "status": "VALID"}},
            "relationships": [],
        },
    )
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined_experiments"] == []
    rebuilt = api("catalog").ResultsCatalog(root)
    row = rebuilt.candidate_rows("clean")[0]
    assert (row["candidate_id"], row["run_id"]) == ("c1", None)
    _assert_valid_run_intact(api, root, run)


def test_sidecar_candidate_link_to_a_non_final_run_is_skipped_not_fatal(
    api, publisher, request_doc, write_raw
):

    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "unlinked",
        _sidecar(
            "unlinked",
            selected="c",
            candidates={
                "c": {
                    "params": {"strategy.stop": 2},
                    "status": "VALID",
                    "run_id": "never-indexed",
                }
            },
        ),
    )
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined_experiments"] == []
    rebuilt = _assert_valid_run_intact(api, root, run)
    assert [
        (row["candidate_id"], row["run_id"])
        for row in rebuilt.candidate_rows("unlinked")
    ] == [("c", None)]
    assert rebuilt.health()["foreign_key_errors"] == 0


def _relationship_only_sidecar(experiment_id, run_id):
    return _sidecar(
        experiment_id,
        selected="c",
        candidates={"c": {"params": {"strategy.stop": 2}, "status": "VALID"}},
        relationships=[
            {
                "relation_type": "validates",
                "parent_type": "experiment",
                "parent_id": "nowhere",
                "child_type": "run",
                "child_id": run_id,
            }
        ],
    )


def test_relationship_only_sidecar_leaves_no_experiment_or_candidate_rows(
    api, publisher, request_doc, write_raw, caplog
):
    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(root, "bad", _relationship_only_sidecar("bad", run.run_id))
    writer.catalog.db_path.unlink()
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined"] == []
    assert summary["quarantined_experiments"] == ["experiments/bad/experiment.json"]
    rebuilt = _assert_valid_run_intact(api, root, run)

    assert rebuilt.experiment_rows() == []
    assert rebuilt.candidate_rows("bad") == []
    assert rebuilt._read("SELECT * FROM candidates") == []
    assert rebuilt.health()["foreign_key_errors"] == 0

    assert rebuilt.relationship_rows("run", run.run_id) == []

    again = rebuilt.rebuild_from_artifacts()
    assert again["quarantined_experiments"] == ["experiments/bad/experiment.json"]
    assert rebuilt.experiment_rows() == []


def test_rejected_sidecar_rows_survive_only_when_a_valid_bundle_resupplies_them(
    api, publisher, request_doc, write_raw
):

    from dataclasses import replace

    writer = publisher()
    candidate = api("identity").candidate_id(
        request_doc.candidate_parameters, request_doc.candidate_fields
    )
    run = writer.publish(
        replace(
            request_doc,
            experiment_id="exp",
            experiment={
                "experiment_id": "exp",
                "label": "E",
                "kind": "grid_search",
                "status": "RUNNING",
            },
        ),
        write_raw,
    )
    root = writer.catalog.root
    _write_snapshot(
        root,
        "exp",
        {
            "schema_version": 1,
            "revision": 2,
            "experiment": {
                "experiment_id": "exp",
                "label": "E",
                "kind": "grid_search",
                "status": "COMPLETED",
                "selected_candidate_id": "ghost",
            },
            "candidates": {
                candidate: {
                    "params": {"strategy.stop": 2},
                    "status": "VALID",
                    "run_id": run.run_id,
                },
                "ghost": {"params": {"strategy.stop": 99}, "status": "VALID"},
            },
            "relationships": [
                {
                    "relation_type": "validates",
                    "parent_type": "experiment",
                    "parent_id": "nowhere",
                    "child_type": "run",
                    "child_id": run.run_id,
                }
            ],
        },
    )
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1
    assert summary["quarantined_experiments"] == ["experiments/exp/experiment.json"]
    rebuilt = api("catalog").ResultsCatalog(root)
    experiments = rebuilt.experiment_rows()
    assert [row["experiment_id"] for row in experiments] == ["exp"]
    assert experiments[0]["selected_candidate_id"] != "ghost"
    assert rebuilt.get_run(run.run_id)["status"] == "COMPLETED"
    rows = rebuilt.candidate_rows("exp")
    assert [row["candidate_id"] for row in rows] == [candidate]
    assert rows[0]["run_id"] == run.run_id

    assert {
        row["relation_type"] for row in rebuilt.relationship_rows("run", run.run_id)
    } == {"run_executes_candidate"}
    assert rebuilt.health()["foreign_key_errors"] == 0


def _edge_to_missing(run_id):
    return {
        "relation_type": "reproduces",
        "parent_type": "run",
        "parent_id": run_id,
        "child_type": "run",
        "child_id": "never-indexed",
    }


def _order_fixture(publisher, request_doc, write_raw, *, good_first):
    writer = publisher()
    g_id, b_id = ("aaa-g", "zzz-b") if good_first else ("zzz-g", "aaa-b")
    writer.run_id_factory = iter([g_id]).__next__
    writer.publish(request_doc, write_raw)
    writer.run_id_factory = iter([b_id]).__next__
    writer.publish(request_doc, write_raw)
    root = writer.catalog.root

    def edit(run_id, mutate):
        path = root / "artifacts/2026-12-05" / run_id / "manifest.json"
        doc = json.loads(path.read_bytes())
        mutate(doc)
        path.write_text(json.dumps(doc))

    edit(
        g_id,
        lambda d: d["relationships"].append(
            {
                "relation_type": "reproduces",
                "parent_type": "run",
                "parent_id": g_id,
                "child_type": "run",
                "child_id": b_id,
            }
        ),
    )
    edit(b_id, lambda d: d["relationships"].append(_edge_to_missing(b_id)))
    writer.catalog.db_path.unlink()
    return root, g_id, b_id


def _catalog_state(api, root):
    catalog = api("catalog").ResultsCatalog(root)
    runs = sorted((row["run_id"], row["status"]) for row in catalog.run_rows())
    edges = sorted(
        (row["relation_type"], row["parent_id"], row["child_id"])
        for row in catalog._read(
            "SELECT * FROM relationships WHERE parent_type='run' AND child_type='run'"
        )
    )
    return runs, edges


@pytest.mark.parametrize("good_first", [True, False], ids=["G-first", "bad-first"])
def test_surviving_lineage_is_identical_in_both_traversal_orders(
    api, publisher, request_doc, write_raw, good_first
):
    root, g_id, b_id = _order_fixture(
        publisher, request_doc, write_raw, good_first=good_first
    )
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    runs, edges = _catalog_state(api, root)

    assert dict(runs) == {g_id: "COMPLETED", b_id: "FAILED"}
    assert summary["indexed_runs"] == 1 and len(summary["quarantined"]) == 1

    assert edges == []
    assert (root / "artifacts/.quarantine/2026-12-05" / b_id / "failure.json").is_file()

    again = api("catalog").ResultsCatalog(root).rebuild_from_artifacts()
    assert _catalog_state(api, root) == (runs, edges)
    assert again["indexed_runs"] == 1 and again["quarantined"] == []


def test_edge_to_a_run_failed_by_a_bundle_pass_defect_is_skipped(
    api, publisher, request_doc, write_raw
):

    writer = publisher()
    writer.run_id_factory = iter(["aaa-bad"]).__next__
    writer.publish(request_doc, write_raw)
    writer.run_id_factory = iter(["zzz-good"]).__next__
    writer.publish(request_doc, write_raw)
    root = writer.catalog.root

    (root / "artifacts/2026-12-05/aaa-bad/backtest.csv").write_text("tampered\n")
    path = root / "artifacts/2026-12-05/zzz-good/manifest.json"
    doc = json.loads(path.read_bytes())
    doc["relationships"].append(
        {
            "relation_type": "reproduces",
            "parent_type": "run",
            "parent_id": "zzz-good",
            "child_type": "run",
            "child_id": "aaa-bad",
        }
    )
    path.write_text(json.dumps(doc))
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    runs, edges = _catalog_state(api, root)
    assert dict(runs) == {"zzz-good": "COMPLETED", "aaa-bad": "FAILED"}
    assert summary["indexed_runs"] == 1
    assert edges == []


def _dangling_selection_fixture(publisher, request_doc, write_raw, *, damaged_first):
    from dataclasses import replace

    writer = publisher()
    d_id, g_id = (
        ("aaa-damaged", "zzz-good") if damaged_first else ("zzz-damaged", "aaa-good")
    )
    damaged = replace(
        request_doc,
        experiment_id="exp-d",
        experiment={
            "experiment_id": "exp-d",
            "label": "D",
            "kind": "grid_search",
            "status": "COMPLETED",
            "selected_candidate_id": "some-other-candidate",
        },
    )

    writer.run_id_factory = iter([g_id]).__next__
    good = writer.publish(request_doc, write_raw)
    writer.run_id_factory = iter([d_id]).__next__
    with pytest.raises(Exception, match="rebuild-catalog"):
        writer.publish(damaged, write_raw)
    return writer, good, d_id


@pytest.mark.parametrize(
    "damaged_first", [True, False], ids=["damaged-first", "good-first"]
)
def test_bundle_with_dangling_selection_is_quarantined_not_fatal(
    api, publisher, request_doc, write_raw, damaged_first
):
    writer, good, d_id = _dangling_selection_fixture(
        publisher, request_doc, write_raw, damaged_first=damaged_first
    )
    root = writer.catalog.root

    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    rebuilt = api("catalog").ResultsCatalog(root)
    assert summary["indexed_runs"] == 1
    assert len(summary["quarantined"]) == 1
    assert rebuilt.get_run(good.run_id)["status"] == "COMPLETED"
    damaged = rebuilt.get_run(d_id)
    assert damaged["status"] == "FAILED" and damaged["artifact_dir"] is None
    assert (
        "selects undefined candidate some-other-candidate" in damaged["failure_reason"]
    )

    assert rebuilt.experiment_rows() == []
    assert rebuilt.health()["foreign_key_errors"] == 0
    receipt = root / "artifacts/.quarantine/2026-12-05" / d_id
    assert (receipt / "failure.json").is_file() and (
        receipt / "bundle/manifest.json"
    ).is_file()
    assert not (root / "artifacts/2026-12-05" / d_id).exists()

    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1 and again["quarantined"] == []
    assert rebuilt.get_run(d_id) == damaged


def test_selection_resolving_from_a_later_bundle_keeps_both_bundles(
    api, publisher, request_doc, write_raw
):

    from dataclasses import replace

    writer = publisher()
    candidate = api("identity").candidate_id(
        request_doc.candidate_parameters, request_doc.candidate_fields
    )
    selected = {
        "experiment_id": "exp",
        "label": "E",
        "kind": "grid_search",
        "status": "COMPLETED",
        "selected_candidate_id": candidate,
    }

    writer.run_id_factory = iter(["aaa-selector"]).__next__
    with pytest.raises(Exception, match="rebuild-catalog"):
        writer.publish(
            replace(
                request_doc,
                experiment_id="exp",
                experiment=selected,
                candidate_parameters={"strategy.stop": 1},
                candidate_fields=("strategy.stop",),
            ),
            write_raw,
        )
    writer.run_id_factory = iter(["zzz-candidate"]).__next__
    run = writer.publish(
        replace(request_doc, experiment_id="exp", experiment=selected), write_raw
    )
    root = writer.catalog.root
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    rebuilt = api("catalog").ResultsCatalog(root)
    assert summary["indexed_runs"] == 2 and summary["quarantined"] == []
    assert rebuilt.get_run(run.run_id)["status"] == "COMPLETED"
    experiment = rebuilt.experiment_rows()[0]
    assert (experiment["experiment_id"], experiment["selected_candidate_id"]) == (
        "exp",
        candidate,
    )
    assert rebuilt.candidate_rows("exp")[0]["candidate_id"] == candidate
    assert rebuilt.health()["foreign_key_errors"] == 0


def _edit_manifest(root, run_id, mutate, partition="2026-12-05"):
    path = root / "artifacts" / partition / run_id / "manifest.json"
    doc = json.loads(path.read_bytes())
    mutate(doc)
    path.write_text(json.dumps(doc))


def _evidence_state(api, root):
    catalog = api("catalog").ResultsCatalog(root)
    runs = sorted(
        (
            row["run_id"],
            row["status"],
            row["failure_reason"],
            row["experiment_id"],
            row["candidate_id"],
            (row["artifact_dir"] or "").rsplit("/", 1)[-1],
        )
        for row in catalog.run_rows()
    )
    experiments = [dict(row) for row in catalog.experiment_rows()]
    candidates = [
        dict(row)
        for row in catalog._read(
            "SELECT * FROM candidates ORDER BY experiment_id, candidate_id"
        )
    ]
    relationships = [
        dict(row)
        for row in catalog._read(
            "SELECT * FROM relationships ORDER BY relation_type, parent_type, parent_id, child_type, child_id"
        )
    ]
    return runs, experiments, candidates, relationships


def test_unscoped_candidate_relationship_fails_its_own_bundle_not_the_rebuild(
    api, publisher, request_doc, write_raw
):
    writer = publisher()
    writer.run_id_factory = iter(["zzz-good"]).__next__
    run = writer.publish(request_doc, write_raw)
    writer.run_id_factory = iter(["aaa-unscoped"]).__next__
    writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _edit_manifest(
        root,
        "aaa-unscoped",
        lambda d: d["relationships"].append(
            {
                "relation_type": "selects",
                "parent_type": "candidate",
                "parent_id": "c1",
                "child_type": "run",
                "child_id": "aaa-unscoped",
            }
        ),
    )
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and len(summary["quarantined"]) == 1
    rebuilt = api("catalog").ResultsCatalog(root)
    good = rebuilt.get_run(run.run_id)
    assert good["status"] == "COMPLETED" and good["metrics_json"]
    assert (root / "artifacts/2026-12-05" / run.run_id / "manifest.json").is_file()
    bad = rebuilt.get_run("aaa-unscoped")
    assert bad["status"] == "FAILED" and bad["artifact_dir"] is None
    assert "Unresolved manifest relationship" in bad["failure_reason"]
    assert "experiment scope" in bad["failure_reason"]
    receipt = root / "artifacts/.quarantine/2026-12-05/aaa-unscoped"
    assert (receipt / "failure.json").is_file() and (
        receipt / "bundle/manifest.json"
    ).is_file()
    assert not (root / "artifacts/2026-12-05/aaa-unscoped").exists()
    assert rebuilt.health()["foreign_key_errors"] == 0
    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1 and again["quarantined"] == []
    assert rebuilt.get_run("aaa-unscoped") == bad


def _shared_experiment_fixture(publisher, request_doc, write_raw, *, a_first):
    from dataclasses import replace

    writer = publisher()
    writer.run_id_factory = iter(["plain-run"]).__next__
    writer.publish(
        replace(
            request_doc,
            experiment_id="exp",
            experiment={
                "experiment_id": "exp",
                "label": "Plain",
                "kind": "grid_search",
                "status": "RUNNING",
            },
        ),
        write_raw,
    )
    writer.run_id_factory = iter(["sel-run"]).__next__

    with pytest.raises(Exception, match="rebuild-catalog"):
        writer.publish(
            replace(
                request_doc,
                candidate_parameters={"strategy.stop": 1},
                experiment_id="exp",
                experiment={
                    "experiment_id": "exp",
                    "label": "Selector",
                    "kind": "grid_search",
                    "status": "COMPLETED",
                    "selected_candidate_id": "missing",
                },
            ),
            write_raw,
        )
    root = writer.catalog.root

    moved = "plain-run" if a_first else "sel-run"
    (root / "artifacts/2026-12-06").mkdir()
    (root / "artifacts/2026-12-05" / moved).rename(
        root / "artifacts/2026-12-06" / moved
    )
    writer.catalog.db_path.unlink()
    return root


def _shared_experiment_state(api, root):
    catalog = api("catalog").ResultsCatalog(root)
    runs = sorted(
        (
            row["run_id"],
            row["status"],
            row["failure_reason"],
            row["experiment_id"],
            row["candidate_id"],
        )
        for row in catalog.run_rows()
    )
    experiments = [dict(row) for row in catalog.experiment_rows()]
    candidates = [
        dict(row)
        for row in catalog._read("SELECT * FROM candidates ORDER BY candidate_id")
    ]
    relationships = [
        dict(row)
        for row in catalog._read("SELECT * FROM relationships ORDER BY relation_type")
    ]
    return runs, experiments, candidates, relationships


def _assert_shared_experiment_outcome(
    api, publisher, request_doc, write_raw, *, a_first
):
    root = _shared_experiment_fixture(
        publisher, request_doc, write_raw, a_first=a_first
    )
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    rebuilt = api("catalog").ResultsCatalog(root)
    assert summary["indexed_runs"] == 1 and len(summary["quarantined"]) == 1
    selector = rebuilt.get_run("sel-run")
    assert selector["status"] == "FAILED" and selector["artifact_dir"] is None
    assert "selects undefined candidate missing" in selector["failure_reason"]
    plain = rebuilt.get_run("plain-run")
    assert plain["status"] == "COMPLETED" and plain["metrics_json"]

    experiment = rebuilt.experiment_rows()[0]
    assert (
        experiment["experiment_id"],
        experiment["status"],
        experiment["label"],
        experiment["selected_candidate_id"],
    ) == ("exp", "RUNNING", "Plain", None)
    candidate = api("identity").candidate_id(
        {"strategy.stop": 2}, request_doc.candidate_fields
    )
    assert [
        (row["candidate_id"], row["run_id"]) for row in rebuilt.candidate_rows("exp")
    ] == [(candidate, "plain-run")]
    assert rebuilt.health()["foreign_key_errors"] == 0
    receipt = (
        root
        / "artifacts/.quarantine"
        / ("2026-12-05" if a_first else "2026-12-06")
        / "sel-run"
    )
    assert (receipt / "failure.json").is_file() and (
        receipt / "bundle/manifest.json"
    ).is_file()
    state = _shared_experiment_state(api, root)
    again = rebuilt.rebuild_from_artifacts()
    assert again["indexed_runs"] == 1 and again["quarantined"] == []
    assert _shared_experiment_state(api, root) == state
    return state


@pytest.mark.parametrize("a_first", [True, False], ids=["A-first", "B-first"])
def test_shared_experiment_dropping_a_dangling_selector_is_order_independent(
    api, publisher, request_doc, write_raw, a_first
):
    _assert_shared_experiment_outcome(
        api, publisher, request_doc, write_raw, a_first=a_first
    )


def _publisher_under(publisher, api, tmp_path, name):
    writer = publisher()
    writer.catalog = api("catalog").ResultsCatalog(tmp_path / name)
    return lambda **_: writer


def test_shared_experiment_rebuild_is_identical_in_both_orders(
    api, publisher, request_doc, write_raw, tmp_path
):
    a_first = _assert_shared_experiment_outcome(
        api,
        _publisher_under(publisher, api, tmp_path, "a"),
        request_doc,
        write_raw,
        a_first=True,
    )
    b_first = _assert_shared_experiment_outcome(
        api,
        _publisher_under(publisher, api, tmp_path, "b"),
        request_doc,
        write_raw,
        a_first=False,
    )
    assert a_first == b_first


def _quarantined_endpoint_fixture(publisher, request_doc, write_raw):
    writer = publisher()
    writer.run_id_factory = iter(["aaa-good"]).__next__
    run = writer.publish(request_doc, write_raw)
    writer.run_id_factory = iter(["zzz-b"]).__next__
    writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _edit_manifest(
        root, "zzz-b", lambda d: d["relationships"].append(_edge_to_missing("zzz-b"))
    )
    _write_snapshot(
        root,
        "exp",
        {
            "schema_version": 1,
            "revision": 1,
            "experiment": {
                "experiment_id": "exp",
                "label": "E",
                "kind": "grid_search",
                "status": "COMPLETED",
            },
            "candidates": {
                "c1": {
                    "params": {"strategy.stop": 2},
                    "status": "VALID",
                    "run_id": "zzz-b",
                }
            },
            "relationships": [
                {
                    "relation_type": "candidate_belongs_to_experiment",
                    "parent_type": "experiment",
                    "parent_id": "exp",
                    "child_type": "candidate",
                    "child_id": "c1",
                    "child_experiment_id": "exp",
                },
                {
                    "relation_type": "validates",
                    "parent_type": "experiment",
                    "parent_id": "exp",
                    "child_type": "run",
                    "child_id": "zzz-b",
                },
            ],
        },
    )
    writer.catalog.db_path.unlink()
    return root, run


def test_sidecar_run_endpoints_follow_the_final_run_policy_on_every_rebuild(
    api, publisher, request_doc, write_raw
):
    root, run = _quarantined_endpoint_fixture(publisher, request_doc, write_raw)
    first = api("catalog").ResultsCatalog.rebuild_catalog(root)
    rebuilt = api("catalog").ResultsCatalog(root)
    assert first["indexed_runs"] == 1 and len(first["quarantined"]) == 1
    assert first["quarantined_experiments"] == []
    state = _evidence_state(api, root)
    runs, experiments, candidates, relationships = state
    assert dict((row[0], row[1]) for row in runs) == {
        run.run_id: "COMPLETED",
        "zzz-b": "FAILED",
    }
    assert [row["experiment_id"] for row in experiments] == ["exp"]

    assert [(row["candidate_id"], row["run_id"]) for row in candidates] == [
        ("c1", None)
    ]
    assert [
        (row["relation_type"], row["parent_id"], row["child_id"])
        for row in relationships
    ] == [("candidate_belongs_to_experiment", "exp", "c1")]
    assert (root / "artifacts/.quarantine/2026-12-05/zzz-b/failure.json").is_file()

    second = rebuilt.rebuild_from_artifacts()
    assert second["indexed_runs"] == 1 and second["quarantined"] == []
    assert second["quarantined_experiments"] == []
    assert _evidence_state(api, root) == state


def _dependent_sidecars_fixture(publisher, request_doc, write_raw, *, relating_first):
    writer = publisher()
    writer.run_id_factory = iter(["goodrun"]).__next__
    run = writer.publish(request_doc, write_raw)
    relating, failing = ("a-rel", "z-exp") if relating_first else ("z-rel", "a-exp")
    root = writer.catalog.root
    _write_snapshot(
        root,
        failing,
        _sidecar(
            failing,
            selected="c1",
            candidates={"c1": {"params": {"strategy.stop": 2}, "status": "VALID"}},
            relationships=[
                {
                    "relation_type": "validates",
                    "parent_type": "experiment",
                    "parent_id": "nowhere",
                    "child_type": "run",
                    "child_id": run.run_id,
                }
            ],
        ),
    )
    _write_snapshot(
        root,
        relating,
        _sidecar(
            relating,
            selected="ca",
            candidates={"ca": {"params": {"strategy.stop": 3}, "status": "VALID"}},
            relationships=[
                {
                    "relation_type": "derived_from",
                    "parent_type": "experiment",
                    "parent_id": failing,
                    "child_type": "experiment",
                    "child_id": relating,
                }
            ],
        ),
    )
    writer.catalog.db_path.unlink()
    return root, run, relating, failing


def _assert_dependent_sidecars_outcome(
    api, publisher, request_doc, write_raw, caplog, *, relating_first
):
    root, run, relating, failing = _dependent_sidecars_fixture(
        publisher, request_doc, write_raw, relating_first=relating_first
    )
    rejected = sorted(
        f"experiments/{name}/experiment.json" for name in (relating, failing)
    )
    with caplog.at_level(logging.WARNING):
        summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["indexed_runs"] == 1 and summary["quarantined"] == []
    assert sorted(summary["quarantined_experiments"]) == rejected
    rebuilt = _assert_valid_run_intact(api, root, run)

    assert rebuilt.experiment_rows() == []
    assert rebuilt._read("SELECT * FROM candidates") == []
    assert rebuilt._read("SELECT * FROM relationships") == []
    assert rebuilt.health()["foreign_key_errors"] == 0
    assert f"experiments/{relating}/experiment.json" in caplog.text
    state = _evidence_state(api, root)
    again = rebuilt.rebuild_from_artifacts()
    assert sorted(again["quarantined_experiments"]) == rejected
    assert _evidence_state(api, root) == state
    return state


@pytest.mark.parametrize("relating_first", [True, False], ids=["A-first", "B-first"])
def test_sidecar_acceptance_cannot_depend_on_recovery_order(
    api, publisher, request_doc, write_raw, caplog, relating_first
):
    _assert_dependent_sidecars_outcome(
        api, publisher, request_doc, write_raw, caplog, relating_first=relating_first
    )


def test_dependent_sidecar_rejection_is_identical_in_both_orders(
    api, publisher, request_doc, write_raw, caplog, tmp_path
):
    a_first = _assert_dependent_sidecars_outcome(
        api,
        _publisher_under(publisher, api, tmp_path, "a"),
        request_doc,
        write_raw,
        caplog,
        relating_first=True,
    )
    b_first = _assert_dependent_sidecars_outcome(
        api,
        _publisher_under(publisher, api, tmp_path, "b"),
        request_doc,
        write_raw,
        caplog,
        relating_first=False,
    )
    assert a_first == b_first


@pytest.mark.parametrize(
    "supplied_by_bundle", [True, False], ids=["bundle-supplied", "sidecar-only"]
)
def test_rejected_sidecar_experiment_row_is_restored_or_removed(
    api, publisher, request_doc, write_raw, supplied_by_bundle
):
    from dataclasses import replace

    writer = publisher()
    if supplied_by_bundle:
        writer.run_id_factory = iter(["zzz-plain"]).__next__
        writer.publish(
            replace(
                request_doc,
                experiment_id="exp",
                experiment={
                    "experiment_id": "exp",
                    "label": "Plain",
                    "kind": "grid_search",
                    "status": "RUNNING",
                },
            ),
            write_raw,
        )
    writer.run_id_factory = iter(["aaa-good"]).__next__
    run = writer.publish(request_doc, write_raw)
    root = writer.catalog.root
    _write_snapshot(
        root,
        "exp",
        _sidecar(
            "exp",
            selected=None,
            relationships=[
                {
                    "relation_type": "validates",
                    "parent_type": "experiment",
                    "parent_id": "nowhere",
                    "child_type": "run",
                    "child_id": run.run_id,
                }
            ],
        ),
    )
    writer.catalog.db_path.unlink()
    summary = api("catalog").ResultsCatalog.rebuild_catalog(root)
    assert summary["quarantined_experiments"] == ["experiments/exp/experiment.json"]
    rebuilt = _assert_valid_run_intact(api, root, run)
    experiments = rebuilt.experiment_rows()
    if supplied_by_bundle:
        assert [
            (
                row["experiment_id"],
                row["status"],
                row["label"],
                row["selected_candidate_id"],
            )
            for row in experiments
        ] == [("exp", "RUNNING", "Plain", None)]
    else:
        assert experiments == []
    assert rebuilt.health()["foreign_key_errors"] == 0
    again = rebuilt.rebuild_from_artifacts()
    assert again["quarantined_experiments"] == ["experiments/exp/experiment.json"]
    assert rebuilt.experiment_rows() == experiments
