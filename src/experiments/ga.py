"""Record adaptive GA evaluations as a durable, uniquely decoded family."""

import logging
from collections.abc import Callable
from dataclasses import replace

from src.optimization.fitness import compute_fitness
from src.results.catalog import ResultsCatalog
from src.results.runner_service import RunHooks, RunSpec

from .lifecycle import (
    CandidateOutcome,
    Experiment,
    ExperimentKind,
    ExperimentState,
    _cancelled,
)
from .lifecycle import _execute_candidate, _runner_for, _winner

logger = logging.getLogger(__name__)

_GA_FIELDS = {
    "profit_target_pct": ("exits.profit_target_pct",),
    "stop_loss_pct": ("exits.stop_loss_pct",),
}
_DEFAULT_FIELDS = tuple(field for fields in _GA_FIELDS.values() for field in fields)


def dotted_ga_parameters(params):
    return {
        field: params[key] for key, fields in _GA_FIELDS.items() for field in fields
    }


_dotted_parameters = dotted_ga_parameters


def _legacy_search(experiment, evaluate, options):
    from src.optimization.ga_optimizer import run_ga as evolve

    class Evaluator:
        eval_count = 0
        cache_hits = 0

        def evaluate(self, params, apply_fn):
            self.eval_count += 1
            _, outcome, cached = evaluate(dotted_ga_parameters(params))
            self.cache_hits += int(cached)
            return outcome.metrics if outcome.reportable else {}

    _, logs, _ = evolve(
        Evaluator(),
        **{
            **(options or {}),
            "checkpoint_dir": str(experiment.catalog.root / "experiments"),
            "window_name": experiment.experiment_id,
        },
    )
    return logs


def run_ga(
    catalog: ResultsCatalog,
    spec: RunSpec,
    search: Callable | None = None,
    *,
    runner=None,
    decode: Callable | None = None,
    candidate_fields=None,
    fitness: Callable | None = None,
    hooks: RunHooks | None = None,
    label=None,
    identifier=None,
    optimizer_options=None,
) -> dict:
    if search is None and (decode is not None or fitness is not None):
        raise ValueError("Custom decode or fitness requires an injected search")
    if search is not None and optimizer_options is not None:
        raise ValueError("optimizer_options apply to the built-in optimizer")
    fixed = dict(spec.parameters or {})
    fields = (
        tuple(candidate_fields) if candidate_fields is not None else _DEFAULT_FIELDS
    )
    fields = (*fields, *(key for key in sorted(fixed) if key not in fields))
    experiment = Experiment.create(
        catalog,
        kind=ExperimentKind.GA_SEARCH,
        label=label or spec.label,
        identifier=identifier,
        candidate_fields=fields,
        selection_metric="ga_fitness",
        selection_window=(spec.start, spec.end),
    )
    runner = _runner_for(catalog, runner)
    spec = replace(spec, role="ga_search")
    evaluated = {}
    counts = {
        "total": 0,
        "duplicate_cache_hits": 0,
        "unique": 0,
        "failed": 0,
        "invalid": 0,
    }

    def evaluate(params):
        if _cancelled(hooks):
            raise InterruptedError("GA cancelled")
        candidate, fresh = experiment.register({**fixed, **params})
        counts["total"] += 1
        if not fresh:
            counts["duplicate_cache_hits"] += 1
            score, outcome = evaluated[candidate]
            return score, outcome, True
        counts["unique"] += 1
        outcome, failed = _execute_candidate(experiment, spec, candidate, runner, hooks)
        score = None
        if not failed and outcome.reportable and outcome.metrics:
            score = (
                fitness(outcome) if fitness else compute_fitness(dict(outcome.metrics))
            )
        experiment.record(candidate, outcome, score=score, failure=failed)
        status = experiment.candidates[candidate]["status"]
        if status == "FAILED":
            counts["failed"] += 1
        elif status == "INVALID":
            counts["invalid"] += 1
        score = float(score) if status == "VALID" else -1.0
        evaluated[candidate] = (
            score,
            outcome if status == "VALID" else CandidateOutcome(reportable=False),
        )
        return score, evaluated[candidate][1], False

    try:
        if search is None:
            logs = _legacy_search(experiment, evaluate, optimizer_options)
        else:
            decoder = decode or (lambda genome: genome)
            logs = search(lambda genome: evaluate(decoder(genome))[0])
        if _cancelled(hooks):
            raise InterruptedError("GA cancelled")
        if not counts["unique"]:
            raise ValueError("GA terminated without evaluating a candidate")
        artifacts = {
            "generation_log": experiment.write_artifact("generation_log.json", logs),
            "candidate_distribution": experiment.write_artifact(
                "candidate_distribution.json", experiment.candidates
            ),
        }
        return experiment.seal(
            selected_candidate_id=_winner(experiment),
            artifacts=artifacts,
            evaluation_counts=counts,
        )
    except (Exception, KeyboardInterrupt) as exc:
        state = (
            ExperimentState.ABORTED
            if _cancelled(hooks) or isinstance(exc, KeyboardInterrupt)
            else ExperimentState.FAILED
        )
        experiment.terminate(
            state, str(exc) or "GA interrupted", evaluation_counts=counts
        )
        logger.error("GA experiment %s stopped: %s", experiment.experiment_id, exc)
        raise
