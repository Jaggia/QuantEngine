"""Execute a predeclared, deduplicated parameter grid."""

import logging
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import product

from src.analysis.metrics import DSR_ESTIMATOR_ID
from src.results.catalog import ResultsCatalog
from src.results.identity import canonical_json
from src.results.runner_service import RunHooks, RunSpec

from .lifecycle import (
    Experiment,
    ExperimentKind,
    ExperimentState,
    _cancelled,
    _execute_candidate,
)
from .lifecycle import _runner_for, _winner

logger = logging.getLogger(__name__)


def _grid_parameters(candidates):
    if isinstance(candidates, Mapping):
        fields = tuple(candidates)
        return [
            dict(zip(fields, values))
            for values in product(*(candidates[key] for key in fields))
        ]
    return list(candidates)


def _surface(fields, rows, fixed=None):
    """The parameter surface over ``fields`` (the grid's own axes); fixed parameters are reported apart.

    ``fixed`` holds the ``spec.parameters`` every candidate absorbed. They belong to candidate
    identity but are not axes, so they must not turn a 2-axis grid into a 1-D document.
    """
    cells = [
        {
            "candidate_id": identifier,
            "params": row["params"],
            "status": row["status"],
            "reason": row.get("reason"),
            "raw_sharpe": row.get("raw_sharpe"),
            "pf": row["metrics"].get("profit_factor"),
            "total_trades": row["metrics"].get("total_trades"),
        }
        for identifier, row in rows.items()
    ]
    if len(fields) != 2:
        surface = {"candidate_fields": list(fields), "cells": cells}
    else:
        x, y = fields
        values = {}
        for field in fields:
            items = [item["params"][field] for item in cells]
            unique = {canonical_json(item): item for item in items}
            values[field] = (
                sorted(unique.values())
                if all(type(item) in {int, float} for item in items)
                else [unique[key] for key in sorted(unique)]
            )
        surface = {
            "x_param": x,
            "y_param": y,
            "x_values": values[x],
            "y_values": values[y],
            "cells": [
                {**item, "x": item["params"][x], "y": item["params"][y]}
                for item in cells
            ],
        }
    if fixed:
        surface["fixed_params"] = dict(fixed)
    return surface


def run_grid(
    catalog: ResultsCatalog,
    spec: RunSpec,
    candidates: Iterable[Mapping] | Mapping,
    *,
    runner=None,
    hooks: RunHooks | None = None,
    candidate_fields=None,
    label=None,
    identifier=None,
    selection_metric=DSR_ESTIMATOR_ID,
    kind=ExperimentKind.GRID_SEARCH,
) -> dict:
    kind = ExperimentKind(kind)
    if kind not in {ExperimentKind.GRID_SEARCH, ExperimentKind.WALK_FORWARD_IS}:
        raise ValueError("Grid execution requires a grid or walk-forward IS experiment")
    params = _grid_parameters(candidates)
    if not params:
        raise ValueError("A parameter grid requires at least one candidate")

    axes = (
        tuple(candidate_fields)
        if candidate_fields is not None
        else tuple(sorted(params[0]))
    )
    fixed = dict(spec.parameters or {})
    absorbed = {key: fixed[key] for key in sorted(fixed) if key not in axes}
    fields = (*axes, *absorbed)
    params = [{**fixed, **item} for item in params]
    experiment = Experiment.create(
        catalog,
        kind=kind,
        candidate_fields=fields,
        candidates=params,
        label=label or spec.label,
        identifier=identifier,
        selection_metric=selection_metric,
        selection_window=(spec.start, spec.end),
    )
    spec = replace(
        spec,
        role="walk_forward_is"
        if kind == ExperimentKind.WALK_FORWARD_IS
        else "grid_search",
    )
    runner = _runner_for(catalog, runner)
    try:
        for candidate in experiment.candidates:
            if _cancelled(hooks):
                return experiment.terminate(ExperimentState.ABORTED, "Grid cancelled")
            outcome, failed = _execute_candidate(
                experiment, spec, candidate, runner, hooks
            )
            experiment.record(candidate, outcome, failure=failed)
        if _cancelled(hooks):
            return experiment.terminate(ExperimentState.ABORTED, "Grid cancelled")
        surface = _surface(axes, experiment.candidates, fixed=absorbed)
        artifact = experiment.write_artifact("parameter_surface.json", surface)
        return experiment.seal(
            selected_candidate_id=_winner(experiment),
            parameter_surface=surface,
            artifacts={"parameter_surface": artifact},
        )
    except (Exception, KeyboardInterrupt) as exc:
        state = (
            ExperimentState.ABORTED
            if _cancelled(hooks) or isinstance(exc, KeyboardInterrupt)
            else ExperimentState.FAILED
        )
        experiment.terminate(state, str(exc) or type(exc).__name__)
        logger.error("Grid experiment %s stopped: %s", experiment.experiment_id, exc)
        raise
