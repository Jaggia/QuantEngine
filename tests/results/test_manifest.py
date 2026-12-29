import logging

import pytest

logger = logging.getLogger(__name__)


def test_manifest_roundtrip_and_artifact_paths(
    api, publisher, request_doc, write_raw, tmp_path
):
    model = api("manifest")
    manifest = publisher().publish(request_doc, write_raw)
    bundle = tmp_path / "artifacts" / "2026-12-05" / manifest.run_id
    assert model.RunManifest.from_json(manifest.to_json()) == manifest
    assert model.verify_artifacts(bundle, manifest) == []
    file = bundle / "backtest.csv"
    file.write_bytes(file.read_bytes().replace(b",10,10", b",12,10"))
    assert model.verify_artifacts(bundle, manifest) == ["backtest.csv: hash mismatch"]
    with pytest.raises(ValueError, match="schema version"):
        model.RunManifest.from_dict({**manifest.to_dict(), "schema_version": 99})
    with pytest.raises(ValueError, match="relative path"):
        model.Artifact("trade", "../backtest.csv", 20, "a" * 64)


def test_manifest_status_is_independent_of_reportability(
    api, publisher, request_doc, write_raw
):
    model = api("manifest")
    doc = publisher().publish(request_doc, write_raw).to_dict()
    doc["reportability"] = {
        "status": "NOT_REPORTABLE",
        "reasons": ["dirty_protocol_metadata"],
    }
    assert model.RunManifest.from_dict(doc).status == "COMPLETED"
    doc["status"] = "COMPLETED_WITH_FAILURES"
    assert model.RunManifest.from_dict(doc).status == "COMPLETED_WITH_FAILURES"
    doc["status"] = "COMPLETED"
    doc["reportability"] = {"status": "FAILED", "reasons": ["engine_invariants_failed"]}
    with pytest.raises(ValueError, match="status"):
        model.RunManifest.from_dict(doc)
    doc["reportability"] = {
        "status": "NOT_REPORTABLE",
        "reasons": ["engine_invariants_failed"],
    }
    with pytest.raises(ValueError, match="status"):
        model.RunManifest.from_dict(doc)


def test_failed_engine_invariants_cannot_be_a_clean_completed_run(
    api, publisher, request_doc, write_raw
):
    model = api("manifest")
    doc = publisher().publish(request_doc, write_raw).to_dict()
    assert model.RunManifest.from_dict(doc).engine_invariants_passed is True
    doc["engine_invariants_passed"] = False
    doc["status"] = "COMPLETED_WITH_FAILURES"
    assert model.RunManifest.from_dict(doc).status == "COMPLETED_WITH_FAILURES"
    doc["status"] = "COMPLETED"
    for reasons in ([], ["insufficient_date_coverage"]):
        doc["reportability"] = {"status": "NOT_REPORTABLE", "reasons": reasons}
        with pytest.raises(ValueError, match="engine invariants"):
            model.RunManifest.from_dict(doc)
    doc["reportability"] = {
        "status": "NOT_REPORTABLE",
        "reasons": ["engine_invariants_failed"],
    }
    with pytest.raises(ValueError, match="status"):
        model.RunManifest.from_dict(doc)
    for bogus in (0, None, "false"):
        doc["engine_invariants_passed"] = bogus
        doc["reportability"] = {"status": "NOT_REPORTABLE", "reasons": []}
        with pytest.raises(ValueError, match="boolean"):
            model.RunManifest.from_dict(doc)
