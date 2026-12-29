"""Select on IS, freeze the candidate, and execute one linked OOS validation."""

import logging
from dataclasses import replace

from src.analysis.metrics import DSR_ESTIMATOR_ID
from src.results.catalog import ResultsCatalog
from src.results.identity import strict_json
from src.results.manifest import Relationship, validate_date
from src.results.query import get_experiment
from src.results.runner_service import RunHooks, RunSpec

from .grid import run_grid
from .lifecycle import (
    Experiment,
    ExperimentKind,
    ExperimentState,
    _cancelled,
    _execute_candidate,
    _runner_for,
)

logger = logging.getLogger(__name__)

_DEGRADATION_METRICS = (
    "profit_factor",
    "total_pnl",
    "max_drawdown_pct",
    "total_trades",
    "psr",
)


def _degradation(baseline, validation):
    result = {}
    pairs = {
        key: (baseline["metrics"].get(key), validation["metrics"].get(key))
        for key in _DEGRADATION_METRICS
    }
    pairs["date_coverage_pct"] = tuple(
        row["selection_lineage"]["coverage"].get("date_coverage_pct")
        for row in (baseline, validation)
    )
    for key, (before, after) in pairs.items():
        result[key] = {
            "is": before,
            "oos": after,
            "delta": after - before
            if before is not None and after is not None
            else None,
        }
    return result


def run_walk_forward(
    catalog: ResultsCatalog,
    is_spec: RunSpec,
    oos_spec: RunSpec,
    candidates,
    *,
    runner=None,
    hooks: RunHooks | None = None,
    candidate_fields=None,
    label=None,
    selection_metric=DSR_ESTIMATOR_ID,
    identifier=None,
    oos_identifier=None,
) -> dict:
    """Return selection, validation and degradation. A missing IS winner skips OOS."""
    is_start, is_end, oos_start, oos_end = map(
        validate_date,
        (is_spec.start, is_spec.end, oos_spec.start, oos_spec.end),
    )
    if not is_start <= is_end < oos_start <= oos_end:
        raise ValueError("IS and OOS evaluation windows must be ordered and disjoint")
    if (is_spec.source, is_spec.config_path, is_spec.provenance_id) != (
        oos_spec.source,
        oos_spec.config_path,
        oos_spec.provenance_id,
    ) or (oos_spec.parameters and oos_spec.parameters != is_spec.parameters):
        raise ValueError(
            "OOS must use the IS source, base config, provenance and frozen parameters"
        )
    runner = _runner_for(catalog, runner)
    selected = run_grid(
        catalog,
        is_spec,
        candidates,
        runner=runner,
        hooks=hooks,
        candidate_fields=candidate_fields,
        label=label,
        selection_metric=selection_metric,
        identifier=identifier,
        kind=ExperimentKind.WALK_FORWARD_IS,
    )
    if selected["experiment"]["selected_candidate_id"] is None or _cancelled(hooks):
        return {"selection": selected, "validation": None, "degradation": None}
    validation, degradation = validate_selection(
        catalog,
        selected["experiment"]["experiment_id"],
        oos_spec,
        runner=runner,
        hooks=hooks,
        identifier=oos_identifier,
        strategy_label=is_spec.label,
    )
    return {"selection": selected, "validation": validation, "degradation": degradation}


def validate_selection(
    catalog,
    experiment_id,
    oos_spec,
    *,
    runner=None,
    hooks=None,
    identifier=None,
    strategy_label=None,
):
    oos_start, oos_end = map(validate_date, (oos_spec.start, oos_spec.end))
    parent = Experiment.open(catalog, experiment_id)
    selected = get_experiment(catalog, experiment_id)
    candidate = selected["experiment"]["selected_candidate_id"]
    if not selected["experiment"]["sealed"]:
        raise ValueError("OOS requires a sealed IS selection")
    if candidate is None or _cancelled(hooks):
        return None, None
    baseline = parent.candidates[candidate]
    baseline_run = (
        catalog.get_run(baseline["run_id"]) if baseline.get("run_id") else None
    )
    manifest = strict_json(baseline_run["manifest_json"]) if baseline_run else None
    if oos_end < oos_start or (
        manifest and oos_start <= manifest["protocol"]["requested_end"]
    ):
        raise ValueError("OOS must follow the IS evaluation window")
    if manifest and (
        oos_spec.source != manifest["protocol"]["source"]
        or (
            oos_spec.provenance_id is not None
            and oos_spec.provenance_id != manifest["protocol"]["provenance_id"]
        )
    ):
        raise ValueError("OOS must use the frozen IS source and provenance")
    config_sha = manifest["config_sha256"] if manifest else None
    runner = _runner_for(catalog, runner)
    validation = Experiment.create(
        catalog,
        kind=ExperimentKind.OOS_VALIDATION,
        candidate_fields=tuple(baseline["params"]),
        candidates=(baseline["params"],),
        label=oos_spec.label or "OOS validation",
        identifier=identifier,
        selection_metric="psr",
        selection_window=(oos_start, oos_end),
        lineage={
            "is_experiment_id": experiment_id,
            "selected_candidate_id": candidate,
            "is_config_sha256": config_sha,
        },
    )
    validation.add_relationship(
        Relationship(
            "oos_validates_selected_candidate",
            "candidate",
            candidate,
            "experiment",
            validation.experiment_id,
            parent_experiment_id=experiment_id,
        )
    )
    try:
        if _cancelled(hooks):
            detail = validation.terminate(
                ExperimentState.ABORTED, "OOS validation cancelled"
            )
            return detail, None
        spec = replace(oos_spec, role="oos_validation", label=strategy_label)
        outcome, failed = _execute_candidate(validation, spec, candidate, runner, hooks)
        validation.record(candidate, outcome, failure=failed)
        degradation = _degradation(baseline, validation.candidates[candidate])
        artifact = validation.write_artifact("degradation.json", degradation)
        detail = validation.seal(artifacts={"degradation": artifact})
    except (Exception, KeyboardInterrupt) as exc:
        state = (
            ExperimentState.ABORTED
            if _cancelled(hooks) or isinstance(exc, KeyboardInterrupt)
            else ExperimentState.FAILED
        )
        validation.terminate(state, str(exc) or type(exc).__name__)
        logger.error("OOS validation %s stopped: %s", validation.experiment_id, exc)
        raise
    return detail, degradation
