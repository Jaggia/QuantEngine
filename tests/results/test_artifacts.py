import logging

import pytest

logger = logging.getLogger(__name__)


def test_atomic_publish_manifest_last_and_rerun(
    api, publisher, request_doc, write_raw, tmp_path, monkeypatch
):
    writer = publisher()
    model = api("artifacts")
    real_rename = model.os.rename

    def engine(bundle):
        assert bundle.name.startswith(".")
        assert not (bundle / "manifest.json").exists()
        assert writer.catalog.get_run("first")[
            "status"
        ] == "RUNNING" or bundle.name.startswith(".second.")
        return write_raw(bundle)

    def observe_rename(src, dst):
        assert (src / "manifest.json").stat().st_mtime_ns >= (
            src / "metrics.json"
        ).stat().st_mtime_ns
        assert not dst.exists()
        real_rename(src, dst)

    monkeypatch.setattr(model.os, "rename", observe_rename)
    writer.run_id_factory = iter(["first", "second", "first"]).__next__
    first = writer.publish(request_doc, engine)
    second = writer.publish(request_doc, engine)
    assert first.run_id != second.run_id
    assert first.candidate_id == second.candidate_id
    assert first.protocol_fingerprint == second.protocol_fingerprint
    with pytest.raises(FileExistsError):
        writer.publish(request_doc, engine)
    assert (tmp_path / "artifacts" / "2026-12-05" / "first" / "manifest.json").exists()


def test_engine_failure_and_post_publish_recovery(
    api, publisher, request_doc, write_raw, monkeypatch, caplog
):
    writer = publisher()
    writer.run_id_factory = iter(["engine-error", "orphan"]).__next__

    def fail_engine(bundle):
        write_raw(bundle)
        raise RuntimeError("engine failure")

    with pytest.raises(RuntimeError, match="engine failure"):
        writer.publish(request_doc, fail_engine)
    assert writer.catalog.get_run("engine-error")["status"] == "FAILED"
    assert not list((writer.catalog.root / "artifacts").glob("*/*.*/manifest.json"))

    def fail_finalize(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(writer.catalog, "index_run", fail_finalize)
    with pytest.raises(api("artifacts").CatalogIndexError, match="rebuild-catalog"):
        writer.publish(request_doc, write_raw)
    assert "orphan" in caplog.text
    assert writer.catalog.get_run("orphan")["status"] == "RUNNING"
    assert writer.catalog.rebuild_from_artifacts()["indexed_runs"] == 1
    assert writer.catalog.get_run("orphan")["status"] == "COMPLETED"


def test_concurrent_publish_and_recovery_exclusion(
    api, publisher, request_doc, write_raw
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    writer = publisher()
    barrier = Barrier(2, timeout=5)

    def engine(directory):
        with pytest.raises(api("catalog").CatalogError, match="active"):
            writer.catalog.rebuild_from_artifacts()
        barrier.wait()
        return write_raw(directory)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(
            lambda _: writer.publish(request_doc, engine), range(2)
        )
    assert first.run_id != second.run_id
    assert writer.catalog.health()["indexed_runs"] == 2


def test_invalid_request_never_calls_engine(publisher, request_doc):
    from dataclasses import replace

    writer = publisher()

    def forbidden(_):
        pytest.fail("Invalid run request reached the engine")

    with pytest.raises(ValueError, match="Requested start"):
        writer.publish(
            replace(
                request_doc,
                protocol={**request_doc.protocol, "requested_end": "2025-01-01"},
            ),
            forbidden,
        )
    assert writer.catalog.run_rows() == []


def test_not_reportable_run_is_completed_not_failed(
    api, publisher, request_doc, write_raw, tmp_path
):
    dirty = {
        "commit": "a" * 40,
        "tracked_diff_sha256": "b" * 64,
        "untracked_manifest_sha256": "c" * 64,
        "dirty": True,
    }
    writer = api("artifacts").AtomicRunPublisher(
        api("catalog").ResultsCatalog(tmp_path), git_state=lambda: dirty
    )
    writer.run_id_factory = iter(["dirty", "invariants"]).__next__
    manifest = writer.publish(request_doc, write_raw)
    assert manifest.reportability["status"] == "NOT_REPORTABLE"
    assert "dirty_protocol_metadata" in manifest.reportability["reasons"]
    assert manifest.status == "COMPLETED"
    assert manifest.failure_reason is None
    assert writer.catalog.get_run("dirty")["status"] == "COMPLETED"

    def failed_invariants(bundle):
        return {**write_raw(bundle), "engine_invariants_passed": False}

    broken = writer.publish(request_doc, failed_invariants)
    assert broken.reportability["status"] == "NOT_REPORTABLE"
    assert "engine_invariants_failed" in broken.reportability["reasons"]
    assert broken.status == "COMPLETED_WITH_FAILURES"
    assert broken.failure_reason

    query = api("query")
    assert [
        run["run_id"]
        for run in query.list_runs(writer.catalog, leaderboard_only=True)["runs"]
    ] == []
    statuses = {
        run["run_id"]: run["status"]
        for run in query.list_runs(writer.catalog, leaderboard_only=False)["runs"]
    }
    assert statuses == {"dirty": "COMPLETED", "invariants": "COMPLETED_WITH_FAILURES"}
    writer.catalog.rebuild_from_artifacts()
    assert writer.catalog.get_run("dirty")["status"] == "COMPLETED"
