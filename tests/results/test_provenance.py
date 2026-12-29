import json
import logging

import pytest

logger = logging.getLogger(__name__)

V2 = "db_thetadata_v1"
EQUITIES = "data/DataBento/equities/QQQ/5min"
OPTIONS = "data/ThetaData/options/QQQ/1min"


def test_provenance_eligibility_and_runtime_downgrade(api):
    p = api("provenance")
    for identifier in (
        "db_thetadata_v1",
        "db_equities_v1",
        "alpaca_equities_v1",
        "tv_equities_v1",
    ):
        manifest = p.load_provenance_manifest(identifier)
        assert manifest.eligible
        assert len(manifest.manifest_sha256) == 64
    assert not p.resolve_provenance("db_thetadata_v1", date_coverage_pct=99).eligible
    assert not p.resolve_provenance("db_thetadata_v1", cache_miss_rate=5).eligible
    biased = p.resolve_provenance(
        "db_options_v1", date_coverage_pct=100, cache_miss_rate=0
    )
    assert not biased.eligible
    assert "synthetic restriction" in " ".join(biased.reasons)
    assert not p.resolve_provenance("db_equities_v1", source="tv").eligible


@pytest.mark.parametrize("identifier", ["missing", "../db_equities_v1"])
def test_unknown_provenance(api, identifier):
    with pytest.raises(ValueError, match="provenance"):
        api("provenance").load_provenance_manifest(identifier)


def test_future_provenance_version(api, tmp_path):
    (tmp_path / "future.json").write_text(
        json.dumps({"id": "future", "schema_version": 2})
    )
    with pytest.raises(ValueError, match="schema version"):
        api("provenance").load_provenance_manifest("future", manifests_dir=tmp_path)


def test_matching_dataset_paths_add_no_reason(api):
    resolved = api("provenance").resolve_provenance(
        V2,
        source="db",
        trade_mode="options",
        options_loader_source="thetadata",
        dataset_paths={"equities": EQUITIES, "options": OPTIONS},
    )
    assert resolved.eligible
    assert resolved.reasons == ()
    assert resolved.dataset_paths == {"equities": EQUITIES, "options": OPTIONS}
    assert resolved.to_dict()["dataset_paths"] == {
        "equities": EQUITIES,
        "options": OPTIONS,
    }


def test_restricted_options_dir_downgrades_eligible_manifest(api):
    resolved = api("provenance").resolve_provenance(
        V2,
        source="db",
        trade_mode="options",
        options_loader_source="thetadata",
        dataset_paths={"equities": EQUITIES, "options": "data/options/QQQ/1min"},
    )
    assert not resolved.eligible
    assert "provenance_path_mismatch" in resolved.reasons


def test_equities_dir_mismatch_is_a_reason(api):
    resolved = api("provenance").resolve_provenance(
        V2,
        dataset_paths={"equities": "data/Alpaca/equities/QQQ/5min", "options": OPTIONS},
    )
    assert "provenance_path_mismatch" in resolved.reasons


def test_nested_but_equivalent_relative_path_is_not_a_mismatch(api):
    resolved = api("provenance").resolve_provenance(
        V2,
        dataset_paths={
            "equities": EQUITIES,
            "options": "data/ThetaData/options/./QQQ/1min",
        },
    )
    assert resolved.eligible
    assert resolved.reasons == ()
    assert resolved.dataset_paths["options"] == "data/ThetaData/options/./QQQ/1min"


@pytest.mark.parametrize(
    "bad",
    [
        "/abs/data/ThetaData/options/QQQ/1min",
        "data/ThetaData/options/QQQ/../../QQQ/1min",
        "data/ThetaData/options/QQQ/../../../etc",
    ],
)
def test_absolute_or_escaping_runtime_path_is_a_mismatch_never_a_crash(api, bad):
    resolved = api("provenance").resolve_provenance(V2, dataset_paths={"options": bad})
    assert "provenance_path_mismatch" in resolved.reasons


def test_missing_or_extra_dataset_kinds_are_mismatches(api):
    p = api("provenance")

    assert (
        "provenance_path_mismatch"
        in p.resolve_provenance(V2, dataset_paths={"equities": EQUITIES}).reasons
    )

    assert (
        "provenance_path_mismatch"
        in p.resolve_provenance(
            V2,
            dataset_paths={
                "equities": EQUITIES,
                "options": OPTIONS,
                "quotes": "data/quotes",
            },
        ).reasons
    )

    assert p.resolve_provenance(V2).dataset_paths is None


def test_runtime_paths_can_only_downgrade(api):
    resolved = api("provenance").resolve_provenance(
        "db_options_v1",
        source="db",
        trade_mode="options",
        options_loader_source="thetadata",
        dataset_paths={"equities": EQUITIES, "options": OPTIONS},
    )
    assert not resolved.eligible
    assert "synthetic restriction" in " ".join(resolved.reasons)
    assert "provenance_path_mismatch" not in resolved.reasons


def test_restricted_manifest_declares_its_identity_limit(api):
    manifest = api("provenance").load_provenance_manifest("db_options_v1")
    v2 = api("provenance").load_provenance_manifest("db_thetadata_v1")
    assert {d["kind"]: d["path"] for d in manifest.document["datasets"]} == {
        d["kind"]: d["path"] for d in v2.document["datasets"]
    }
    note = manifest.document["note"]
    assert "db_thetadata_v1" in note and "generation" in note


def test_manifest_note_must_be_a_string(api, tmp_path):
    doc = json.loads(
        (api("provenance").DEFAULT_MANIFESTS_DIR / "db_thetadata_v1.json").read_text()
    )
    doc.update(id="noteprobe", note=["not", "a", "string"])
    (tmp_path / "noteprobe.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="note"):
        api("provenance").load_provenance_manifest("noteprobe", manifests_dir=tmp_path)
