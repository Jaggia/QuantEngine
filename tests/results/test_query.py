import logging
from dataclasses import replace

import pytest

logger = logging.getLogger(__name__)


def test_query_filters_details_and_compare(api, publisher, request_doc, write_raw):
    writer = publisher()
    first = writer.publish(request_doc, write_raw)
    second = writer.publish(replace(request_doc, label="repeat"), write_raw)
    third = writer.publish(
        replace(request_doc, protocol={**request_doc.protocol, "role": "oos"}),
        write_raw,
    )
    query = api("query")
    assert (
        query.list_runs(writer.catalog, search="repeat", min_pf=3)["runs"][0]["run_id"]
        == second.run_id
    )
    assert query.list_runs(writer.catalog, min_pf=4)["runs"] == []
    assert (
        query.list_runs(writer.catalog, candidate_params={"strategy.stop": 2})[
            "summary"
        ]["total_runs"]
        == 3
    )
    detail = query.get_run_detail(writer.catalog, first.run_id)
    assert detail["run"]["metrics"]["total_pnl"] == 14
    assert detail["coverage"]["entry_attempts"] == 3
    assert detail["config"]["strategy"]["name"] == "demo"
    assert query.compare_runs(writer.catalog, [first.run_id, second.run_id])[
        "compatible"
    ]
    comparison = query.compare_runs(writer.catalog, [first.run_id, third.run_id])
    assert not comparison["compatible"]
    assert comparison["metric_deltas"] == []
    with pytest.raises(KeyError):
        query.get_run_detail(writer.catalog, "unknown")


def test_not_reportable_is_excluded_and_pagination_keeps_summary(
    api, publisher, request_doc, write_raw
):
    writer = publisher()

    def poor_coverage(bundle):
        receipt = write_raw(bundle)
        return {**receipt, "coverage": {**receipt["coverage"], "date_coverage_pct": 50}}

    writer.publish(request_doc, write_raw)
    downgraded = writer.publish(request_doc, poor_coverage)
    writer.catalog.register_running("running")
    query = api("query")
    response = query.list_runs(writer.catalog, min_coverage=50, limit=1)
    assert len(response["runs"]) == 1
    assert response["summary"]["total_runs"] == 2
    assert response["summary"]["not_reportable"] == 1
    assert (
        query.list_runs(writer.catalog, leaderboard_only=True)["summary"]["total_runs"]
        == 1
    )
    assert (
        query.get_run_detail(writer.catalog, downgraded.run_id)["provenance"][
            "eligible"
        ]
        is False
    )


def test_experiment_selected_candidate_and_linked_oos_delta(
    api, publisher, request_doc, write_raw
):
    writer = publisher()
    catalog = writer.catalog
    selection = writer.publish(
        replace(
            request_doc,
            experiment_id="select",
            experiment={"kind": "grid_search", "status": "RUNNING"},
        ),
        write_raw,
    )
    catalog.write_experiment(
        "select",
        label="Selection",
        kind="grid_search",
        status="COMPLETED",
        selected_candidate_id=selection.candidate_id,
    )
    lineage = api("manifest").Relationship(
        "oos_validates_selected_candidate",
        "candidate",
        selection.candidate_id,
        "run",
        "oos-1",
        parent_experiment_id="select",
    )
    writer.run_id_factory = lambda: "oos-1"
    writer.publish(
        replace(
            request_doc,
            protocol={**request_doc.protocol, "role": "oos_validation"},
            relationships=(lineage,),
        ),
        write_raw,
    )
    query = api("query")
    assert (
        query.list_runs(catalog, selected=True)["runs"][0]["run_id"] == selection.run_id
    )
    experiment = query.get_experiment(catalog, "select")
    assert experiment["candidates"][0]["status"] == "SELECTED"
    assert experiment["lineage"]["is_to_oos_delta"]["pf_delta"] == 0.0
    assert experiment["dsr"]["dsr"] is None


@pytest.mark.parametrize("state", ["FAILED", "ABORTED", "RUNNING"])
def test_unsealed_experiment_dsr_reason_names_the_seal_gate(api, tmp_path, state):
    query = api("query")
    catalog = api("catalog").ResultsCatalog(tmp_path)
    catalog.write_experiment("exp", label="Exp", kind="grid_search", status=state)
    dsr = query.get_experiment(catalog, "exp")["dsr"]
    assert dsr["eligible"] is False
    assert dsr["dsr"] is None
    assert dsr["reason"] == "experiment_not_sealed"


def test_sealed_experiment_without_dsr_keeps_not_evaluated(api, tmp_path):
    query = api("query")
    catalog = api("catalog").ResultsCatalog(tmp_path)
    catalog.write_experiment(
        "exp", label="Exp", kind="grid_search", status="COMPLETED", sealed=1
    )
    assert (
        query.get_experiment(catalog, "exp")["dsr"]["reason"]
        == "experiment_not_evaluated"
    )


def test_stored_dsr_result_wins_over_seal_gate(api, tmp_path):
    query = api("query")
    catalog = api("catalog").ResultsCatalog(tmp_path)
    catalog.write_experiment(
        "exp",
        label="Exp",
        kind="grid_search",
        status="COMPLETED",
        sealed=1,
        dsr={"eligible": True, "dsr": 0.7, "reason": None},
    )
    dsr = query.get_experiment(catalog, "exp")["dsr"]
    assert dsr["eligible"] is True and dsr["dsr"] == 0.7 and dsr["reason"] is None

    catalog.write_experiment(
        "dead",
        label="Dead",
        kind="grid_search",
        status="FAILED",
        sealed=1,
        dsr={
            "eligible": False,
            "dsr": None,
            "reason": "invalid_candidate_in_distribution",
        },
    )
    assert (
        query.get_experiment(catalog, "dead")["dsr"]["reason"]
        == "invalid_candidate_in_distribution"
    )
