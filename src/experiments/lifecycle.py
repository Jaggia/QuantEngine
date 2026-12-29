import logging
import math
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile

from src.analysis.dsr import DsrCandidate, evaluate_experiment_dsr
from src.analysis.metrics import DSR_ESTIMATOR_ID, _trade_sharpe_inputs
from src.results.catalog import ResultsCatalog
from src.results.identity import (
    candidate_config,
    candidate_id,
    canonical_json,
    experiment_id,
    sha256,
    strict_json,
)
from src.results.manifest import (
    Relationship,
    RunManifest,
    file_sha256,
    validate_id,
    validate_sha256,
)
from src.results.metrics_io import load_metrics, read_curve
from src.results.query import get_experiment
from src.results.runner_service import (
    PROTOCOL_VERSION,
    BacktestRunnerService,
    RunnerError,
)

logger = logging.getLogger(__name__)

_REPORTABLE = {"REPORTABLE", "REPORTABLE_WITH_WARNINGS"}
_RAW_ALIASES = {"raw_sharpe", DSR_ESTIMATOR_ID}
_TERMINAL_CANDIDATES = {"VALID", "INVALID", "FAILED"}


class ExperimentKind(StrEnum):
    STANDALONE = "standalone"
    GRID_SEARCH = "grid_search"
    GA_SEARCH = "ga_search"
    WALK_FORWARD_IS = "walk_forward_is"
    OOS_VALIDATION = "oos_validation"
    STRESS_TEST = "stress_test"
    REPRODUCIBILITY_CHECK = "reproducibility_check"


class ExperimentState(StrEnum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_FAILURES = "COMPLETED_WITH_FAILURES"
    FAILED = "FAILED"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class CandidateOutcome:
    """Persisted execution evidence. Injected runners can return this directly."""

    metrics: Mapping | None = None
    trade_returns: tuple[float, ...] | list[float] | None = None
    protocol_fingerprint: str | None = None
    estimator_version: str = DSR_ESTIMATOR_ID
    artifact_sha256: str | None = None
    reportable: bool = True
    run_id: str | None = None
    reason: str | None = None
    artifact_identity_conflict: bool = False
    coverage: Mapping | None = None

    @classmethod
    def from_run(cls, catalog: ResultsCatalog, run: RunManifest) -> "CandidateOutcome":
        row = catalog.get_run(run.run_id)
        if row is None or row["artifact_dir"] is None:
            raise ValueError(f"Runner did not index {run.run_id}")
        bundle = catalog.relative_path(row["artifact_dir"])
        metrics_bytes = bundle / "metrics.json"
        doc = load_metrics(metrics_bytes)
        digest = next(
            (item.sha256 for item in run.artifacts if item.rel_path == "backtest.csv"),
            None,
        )
        stats = dict(doc["metrics"])
        returns = doc["trade_sharpe"].get("returns")
        if (
            run.reportability["status"] in _REPORTABLE
            and returns
            and len(returns) >= 2
            and (spread := pstdev(returns)) > 0
        ):
            timezone = run.protocol["benchmark"]["timezone"]
            curve = read_curve(bundle / "equity_data.csv", "equity", timezone)
            days = max((curve.index[-1] - curve.index[0]).total_seconds() / 86400, 1)
            stats["trade_sharpe"] = round(
                fmean(returns) / spread * math.sqrt(len(returns) * 365 / days), 2
            )
        conflict = (
            file_sha256(metrics_bytes) != run.metrics_sha256
            or (digest is not None and file_sha256(bundle / "backtest.csv") != digest)
            or any(
                edge.relation_type == "reproducibility_conflict"
                for edge in run.relationships
            )
        )
        return cls(
            metrics=stats,
            trade_returns=doc["trade_sharpe"].get("returns"),
            protocol_fingerprint=run.protocol_fingerprint,
            estimator_version=doc["trade_sharpe"].get("estimator_id", DSR_ESTIMATOR_ID),
            artifact_sha256=digest,
            reportable=run.reportability["status"] in _REPORTABLE,
            run_id=run.run_id,
            reason=run.failure_reason,
            artifact_identity_conflict=conflict,
            coverage=run.coverage,
        )


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clean(value):
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _score(value):
    return (
        float(value) if type(value) in {int, float} and math.isfinite(value) else None
    )


class Experiment:
    """Revision-checked lifecycle handle with a queryable SQLite projection."""

    def __init__(self, catalog: ResultsCatalog, snapshot: dict):
        self.catalog = catalog
        self._snapshot = snapshot

    @classmethod
    def create(
        cls,
        catalog: ResultsCatalog,
        *,
        kind: ExperimentKind | str,
        candidate_fields=(),
        candidates=None,
        label=None,
        identifier=None,
        selection_metric=DSR_ESTIMATOR_ID,
        selection_window=(),
        lineage=None,
    ) -> "Experiment":
        """Create a RUNNING lifecycle and atomically persist its predeclared candidates."""
        kind = ExperimentKind(kind)
        identifier = validate_id(identifier or experiment_id())
        fields = tuple(candidate_fields)
        if len(set(fields)) != len(fields) or any(
            not isinstance(key, str) or not key for key in fields
        ):
            raise ValueError("Candidate fields must be unique nonempty strings")
        timestamp = _now()
        doc = {
            "schema_version": 1,
            "revision": 0,
            "candidates": {},
            "relationships": [],
            "adaptive": candidates is None,
            "experiment": {
                "experiment_id": identifier,
                "label": label or identifier,
                "kind": kind.value,
                "status": ExperimentState.RUNNING.value,
                "candidate_fields": list(fields),
                "selection_metric": DSR_ESTIMATOR_ID
                if selection_metric in _RAW_ALIASES
                else selection_metric,
                "selection_window": list(selection_window),
                "created_at": timestamp,
                "started_at": timestamp,
                "sealed": 0,
                "selection_lineage": dict(lineage or {}),
            },
        }
        for params in candidates or ():
            cls._add_candidate(doc, params)
        doc["experiment"]["expected_ids"] = sorted(doc["candidates"])
        experiment = cls(catalog, doc)
        experiment._save(doc)
        return experiment

    @classmethod
    def open(cls, catalog: ResultsCatalog, identifier: str) -> "Experiment":
        """Open a durable lifecycle snapshot. Missing snapshots raise FileNotFoundError."""
        return cls(catalog, catalog.load_experiment_snapshot(identifier))

    @property
    def experiment_id(self) -> str:
        return self._snapshot["experiment"]["experiment_id"]

    @property
    def state(self) -> ExperimentState:
        return ExperimentState(self._snapshot["experiment"]["status"])

    @property
    def candidates(self) -> dict:
        return deepcopy(self._snapshot["candidates"])

    @property
    def metadata(self) -> dict:
        return deepcopy(self._snapshot["experiment"])

    def _save(self, doc):
        data = doc["experiment"]
        statuses = [candidate["status"] for candidate in doc["candidates"].values()]
        data.update(
            expected_count=len(data["expected_ids"]),
            discovered_count=len(statuses),
            completed_count=sum(status in _TERMINAL_CANDIDATES for status in statuses),
            valid_count=statuses.count("VALID"),
            invalid_count=statuses.count("INVALID"),
            failed_count=statuses.count("FAILED"),
        )
        expected = self._snapshot["revision"]
        doc["revision"] = expected + 1
        self.catalog.persist_experiment_snapshot(
            doc, expected_revision=expected or None
        )
        self._snapshot = doc

    def _running(self):
        if self.state != ExperimentState.RUNNING:
            raise ValueError(f"Experiment {self.experiment_id} is {self.state}")
        return deepcopy(self._snapshot)

    @staticmethod
    def _add_candidate(doc, parameters):
        data = doc["experiment"]
        fields = data["candidate_fields"]
        if not isinstance(parameters, Mapping) or set(parameters) != set(fields):
            raise ValueError("Candidate parameters must match the declared fields")
        params = candidate_config(parameters, fields)
        identifier = candidate_id(params, fields)
        if identifier not in doc["candidates"]:
            doc["candidates"][identifier] = {
                "params": deepcopy(params),
                "status": "PENDING",
                "selection_metric": data["selection_metric"],
            }
            relation = Relationship(
                "candidate_belongs_to_experiment",
                "experiment",
                data["experiment_id"],
                "candidate",
                identifier,
                child_experiment_id=data["experiment_id"],
            )
            doc["relationships"].append(asdict(relation))
        return identifier

    def register(self, parameters: Mapping) -> tuple[str, bool]:
        """Return (candidate_id, first_registration) and persist first registration."""
        doc = self._running()
        identifier = candidate_id(parameters, doc["experiment"]["candidate_fields"])
        if identifier in doc["candidates"]:
            if dict(parameters) != doc["candidates"][identifier]["params"]:
                raise ValueError("Candidate identity conflict")
            return identifier, False
        if not doc["adaptive"]:
            raise ValueError("Candidate was not in the predeclared family")
        self._add_candidate(doc, parameters)
        self._save(doc)
        return identifier, True

    def add_relationship(self, relationship: Relationship) -> None:
        doc = deepcopy(self._snapshot)
        item = asdict(relationship)
        if item not in doc["relationships"]:
            doc["relationships"].append(item)
            self._save(doc)

    def record(
        self, identifier: str, outcome: CandidateOutcome, *, score=None, failure=False
    ) -> None:
        """Record a terminal candidate outcome, or flag a conflicting repeat."""
        doc = deepcopy(self._snapshot)
        row = doc["candidates"][identifier]
        if outcome.artifact_sha256 is not None:
            validate_sha256(outcome.artifact_sha256)
        returns = (
            _clean(list(outcome.trade_returns))
            if outcome.trade_returns is not None
            else None
        )
        valid_returns = returns is not None and all(
            _score(value) is not None for value in returns
        )
        raw = _trade_sharpe_inputs(returns).raw_sr if valid_returns else None
        stats = _clean(dict(outcome.metrics or {}))
        metric = row["selection_metric"]
        if score is None:
            score = raw if metric == DSR_ESTIMATOR_ID else stats.get(metric)
        score = _score(score)
        selection = {
            "score": score,
            "protocol_fingerprint": outcome.protocol_fingerprint,
            "reportable": outcome.reportable,
            "artifact_identity_conflict": outcome.artifact_identity_conflict,
            "coverage": _clean(dict(outcome.coverage or {})),
        }
        if row["status"] in _TERMINAL_CANDIDATES:
            prior = row["selection_lineage"]
            same_protocol = (
                prior["protocol_fingerprint"] == outcome.protocol_fingerprint
            )
            mismatch = (returns, outcome.artifact_sha256, stats) != (
                row.get("trade_returns"),
                row.get("artifact_sha256"),
                row.get("metrics"),
            )
            if same_protocol and (mismatch or outcome.artifact_identity_conflict):
                prior["artifact_identity_conflict"] = True
                data = doc["experiment"]
                if data.get("dsr"):
                    data["dsr"].update(
                        eligible=False, dsr=None, reason="artifact_identity_conflict"
                    )
                self._save(doc)
            return
        if self.state != ExperimentState.RUNNING:
            raise ValueError(f"Experiment {self.experiment_id} is {self.state}")
        validation = doc["experiment"]["kind"] == ExperimentKind.OOS_VALIDATION
        valid = outcome.reportable and (
            score is not None or (validation and bool(stats))
        )
        status = "FAILED" if failure else "VALID" if valid else "INVALID"
        row.update(
            status=status,
            reason=outcome.reason
            or ("undefined_selection_metric" if not valid else None),
            run_id=outcome.run_id,
            raw_sharpe=raw,
            trade_returns=returns,
            estimator_version=outcome.estimator_version,
            artifact_sha256=outcome.artifact_sha256,
            metrics=stats,
            selection_lineage=selection,
        )
        if outcome.run_id:
            relation = Relationship(
                "run_executes_candidate",
                "candidate",
                identifier,
                "run",
                outcome.run_id,
                parent_experiment_id=self.experiment_id,
            )
            doc["relationships"].append(asdict(relation))
        self._save(doc)

    def seal(
        self,
        *,
        selected_candidate_id=None,
        parameter_surface=None,
        artifacts=None,
        evaluation_counts=None,
        terminal_reason=None,
    ) -> dict:
        doc = self._running()
        data = doc["experiment"]
        rows = doc["candidates"]
        if any(row["status"] not in _TERMINAL_CANDIDATES for row in rows.values()):
            raise ValueError("Cannot seal an experiment with unexecuted candidates")
        if doc["adaptive"]:
            data["expected_ids"] = sorted(rows)
        if (
            selected_candidate_id is not None
            and rows[selected_candidate_id]["status"] != "VALID"
        ):
            raise ValueError("Selected candidate must be valid")
        fingerprints = {
            row["selection_lineage"]["protocol_fingerprint"]
            for row in rows.values()
            if row["selection_lineage"]["protocol_fingerprint"]
        }
        state = (
            ExperimentState.FAILED
            if not any(row["status"] == "VALID" for row in rows.values())
            else (
                ExperimentState.COMPLETED
                if all(row["status"] == "VALID" for row in rows.values())
                else ExperimentState.COMPLETED_WITH_FAILURES
            )
        )
        fingerprint = next(iter(fingerprints)) if len(fingerprints) == 1 else None
        data.update(
            protocol_fingerprint=fingerprint,
            status=state.value,
            sealed=1,
            completed_at=_now(),
            failure_reason=terminal_reason
            or (
                "No valid candidates"
                if state == ExperimentState.FAILED
                else "One or more candidates failed or had undefined selection metrics"
                if state == ExperimentState.COMPLETED_WITH_FAILURES
                else None
            ),
            selected_candidate_id=selected_candidate_id,
            parameter_surface=parameter_surface,
        )
        if artifacts is not None:
            data["selection_lineage"]["artifacts"] = artifacts
        if evaluation_counts is not None:
            data["selection_lineage"]["evaluation_counts"] = evaluation_counts
        if selected_candidate_id:
            relation = Relationship(
                "selected_by",
                "candidate",
                selected_candidate_id,
                "experiment",
                self.experiment_id,
                parent_experiment_id=self.experiment_id,
            )
            doc["relationships"].append(asdict(relation))
        data["dsr"] = _dsr(data, rows)
        self._save(doc)
        return self.detail()

    def terminate(
        self, state: ExperimentState | str, reason: str, *, evaluation_counts=None
    ) -> dict:
        state = ExperimentState(state)
        if state not in {ExperimentState.FAILED, ExperimentState.ABORTED} or not reason:
            raise ValueError("Termination requires FAILED or ABORTED and a reason")
        doc = self._running()
        doc["experiment"].update(
            status=state.value, completed_at=_now(), failure_reason=reason
        )
        if evaluation_counts is not None:
            doc["experiment"]["selection_lineage"]["evaluation_counts"] = (
                evaluation_counts
            )
        self._save(doc)
        return self.detail()

    def detail(self) -> dict:
        return get_experiment(self.catalog, self.experiment_id)

    def write_artifact(self, name: str, document) -> dict:
        stem, dot, suffix = name.rpartition(".")
        if not dot or suffix != "json":
            raise ValueError("Experiment artifact name must end in .json")
        validate_id(stem)
        if name == "experiment.json":
            raise ValueError("experiment.json is reserved for the lifecycle snapshot")
        relative = f"experiments/{self.experiment_id}/{name}"
        path = self.catalog.relative_path(relative)
        payload = canonical_json(_clean(document))
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=path.parent, prefix=".artifact-", delete=False
            ) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return {
            "rel_path": relative,
            "sha256": sha256(payload),
            "size_bytes": len(payload),
        }


def _dsr(data, rows):
    window = tuple(data["selection_window"])
    records = [
        DsrCandidate(
            identifier,
            row["trade_returns"],
            row["selection_lineage"]["protocol_fingerprint"] or "",
            window,
            row["estimator_version"],
            status="COMPLETED" if row["status"] == "VALID" else row["status"],
            reportable=row["selection_lineage"]["reportable"],
            artifact_identity_conflict=row["selection_lineage"][
                "artifact_identity_conflict"
            ],
            artifact_sha256=row["artifact_sha256"],
        )
        for identifier, row in rows.items()
    ]
    assessed = evaluate_experiment_dsr(
        experiment_id=data["experiment_id"],
        experiment_kind=data["kind"],
        sealed=bool(data["sealed"]),
        expected_candidate_ids=data["expected_ids"],
        candidates=records,
        protocol_fingerprint=data["protocol_fingerprint"] or "",
        selection_metric=data["selection_metric"],
        selection_window=window,
        selected_candidate_id=data["selected_candidate_id"] or "",
    ).to_dict()
    assessed["protocol_version"] = PROTOCOL_VERSION
    if (
        rows
        and data["kind"] in {"grid_search", "ga_search", "walk_forward_is"}
        and data["selection_metric"] != DSR_ESTIMATOR_ID
        and assessed["reason"] != "artifact_identity_conflict"
    ):
        assessed.update(
            dsr=None, eligible=False, reason="selection_metric_incompatible"
        )
    if (
        len(rows) >= 2
        and assessed["reason"] == "incomplete_candidate_manifest"
        and rows
        and all(row["status"] != "VALID" for row in rows.values())
    ):
        assessed["reason"] = "invalid_candidate_in_distribution"
    if data["kind"] == ExperimentKind.OOS_VALIDATION and len(rows) == 1:
        outcome = next(iter(rows.values()))
        assessed["psr"] = (
            outcome["metrics"].get("psr") if outcome["status"] == "VALID" else None
        )
    return assessed


def _run_candidate(experiment, spec, identifier, runner, hooks=None):
    params = experiment.candidates[identifier]["params"]
    candidate_spec = replace(
        spec,
        experiment_id=experiment.experiment_id,
        candidate_id=identifier,
        parameters=params,
    )
    invoke = runner.run if hasattr(runner, "run") else runner
    result = invoke(candidate_spec, hooks=hooks)
    if isinstance(result, RunManifest):
        if (
            result.candidate_id,
            result.experiment_id,
            result.role,
            result.protocol["requested_start"],
            result.protocol["requested_end"],
        ) != (identifier, experiment.experiment_id, spec.role, spec.start, spec.end):
            raise ValueError(
                "Runner returned a manifest for a different candidate, experiment, role, or window"
            )
        return CandidateOutcome.from_run(experiment.catalog, result)
    if not isinstance(result, CandidateOutcome):
        raise TypeError("Runner must return RunManifest or CandidateOutcome")
    return result


def _execute_candidate(experiment, spec, identifier, runner, hooks=None):
    try:
        return _run_candidate(experiment, spec, identifier, runner, hooks), False
    except Exception as exc:
        logger.error(
            "Candidate %s failed in %s: %s", identifier, experiment.experiment_id, exc
        )
        run_id = exc.run_id if isinstance(exc, RunnerError) else None
        row = experiment.catalog.get_run(run_id) if run_id else None
        if _cancelled(hooks) or (row and row["status"] == "ABORTED"):
            raise
        return CandidateOutcome(
            reportable=False,
            run_id=run_id if row else None,
            reason=str(exc) or type(exc).__name__,
        ), True


def _winner(experiment):
    ranked = [
        (row["selection_lineage"]["score"], identifier)
        for identifier, row in experiment.candidates.items()
        if row["status"] == "VALID"
    ]
    return min(ranked, key=lambda item: (-item[0], item[1]))[1] if ranked else None


def _runner_for(catalog, runner):
    return runner if runner is not None else BacktestRunnerService(catalog=catalog)


def _cancelled(hooks):
    return hooks is not None and hooks.is_cancelled()
