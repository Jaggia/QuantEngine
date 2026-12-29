"""Publish backtest artifacts atomically and index their immutable run manifest."""

import logging
import os
import platform
import shutil
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

import yaml

from .catalog import ResultsCatalog
from .identity import (
    GitState,
    canonical_json,
    candidate_config,
    candidate_id,
    get_git_state,
)
from .identity import protocol_fingerprint, run_id, sha256, strict_json
from .manifest import (
    MANIFEST_NAME,
    MANIFEST_SCHEMA_VERSION,
    Relationship,
    RunManifest,
    inventory_artifacts,
    validate_date,
    validate_id,
    validate_sha256,
)
from .metrics_io import (
    ESTIMATOR_VERSION,
    METRICS_SCHEMA_VERSION,
    backtest_metrics_v1,
    normalize_coverage,
)
from .metrics_io import render_report_md, write_metrics
from .provenance import (
    DEFAULT_MANIFESTS_DIR,
    _SOURCE_PATHS,
    dataset_paths_for_config,
    load_provenance_manifest,
    resolve_provenance,
)

logger = logging.getLogger(__name__)

_PROTOCOL_REQUIRED = {
    "underlying",
    "trade_mode",
    "timeframe",
    "requested_start",
    "requested_end",
    "source",
    "options_loader_source",
    "provenance_id",
    "role",
    "execution",
    "economics",
    "benchmark",
}
_ROLES = {
    "standalone",
    "baseline",
    "is",
    "oos",
    "selection_is",
    "grid_search",
    "ga_search",
    "walk_forward_is",
    "oos_validation",
    "stress",
    "stress_test",
    "reproducibility",
    "reproducibility_check",
    "candidate",
    "validation",
    "holdout",
    "grid_candidate",
    "ga_candidate",
}

_OOS_ROLES = {"oos", "oos_validation", "holdout"}

_SELECTION_ROLES = {
    "is",
    "selection_is",
    "grid_search",
    "ga_search",
    "walk_forward_is",
    "candidate",
    "grid_candidate",
    "ga_candidate",
}


class CatalogIndexError(RuntimeError):
    """Artifacts were published successfully and need catalog recovery."""

    def __init__(self, run_id: str, artifact_dir: str):
        self.run_id = run_id
        self.artifact_dir = artifact_dir
        super().__init__(
            f"Published run {run_id} in {artifact_dir} but catalog indexing failed. Run rebuild-catalog."
        )


@dataclass(frozen=True)
class RunRequest:
    protocol: Mapping
    config: Mapping
    label: str
    command: str
    arguments: Mapping = field(default_factory=dict)
    candidate_parameters: Mapping = field(default_factory=dict)
    candidate_fields: tuple[str, ...] = ()
    experiment_id: str | None = None
    experiment: Mapping | None = None
    relationships: tuple[Relationship, ...] = ()
    on_registered: Callable[[str], None] | None = None
    before_publish: Callable[[], None] | None = None
    run_relationships: Callable[[str], tuple[Relationship, ...]] | None = None
    detect_reproductions: bool = False


@dataclass(frozen=True)
class EngineReceipt:
    actual_start: str | None
    actual_end: str | None
    coverage: dict
    engine_invariants_passed: bool
    ledger_restrictions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    dataset_fingerprints: dict[str, str] | None = None

    @classmethod
    def parse(cls, value: "EngineReceipt | Mapping") -> "EngineReceipt":
        receipt = value if isinstance(value, cls) else cls(**value)
        if (receipt.actual_start is None) != (receipt.actual_end is None) or (
            receipt.actual_start is not None
            and validate_date(receipt.actual_start) > validate_date(receipt.actual_end)
        ):
            raise ValueError("Invalid actual evaluation period")
        if type(receipt.engine_invariants_passed) is not bool or not isinstance(
            receipt.coverage, dict
        ):
            raise ValueError("Invalid engine invariants or coverage")
        for values in (receipt.ledger_restrictions, receipt.warnings):
            if not isinstance(values, (tuple, list)) or not all(
                isinstance(reason, str) and reason for reason in values
            ):
                raise ValueError("Invalid engine reportability reasons")
        return receipt


def _utc(clock) -> datetime:
    timestamp = clock()
    if timestamp.utcoffset() is None:
        raise ValueError("Publisher clock must return a timezone-aware datetime")
    return timestamp.astimezone(timezone.utc)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _flush(bundle: Path) -> None:
    directories = []
    for parent, _, files in os.walk(bundle):
        directory = Path(parent)
        directories.append(directory)
        for name in files:
            with (directory / name).open("rb") as handle:
                os.fsync(handle.fileno())
    for directory in reversed(directories):
        _fsync_directory(directory)


def _bound_dataset_paths(config, protocol) -> dict[str, str] | None:
    """Return the dataset directories the engine will read from the effective ``data`` block.

    ``None`` when the request carries no recognizable data block, which leaves provenance
    binding exactly as it was for such requests.
    """
    data = config.get("data")
    if not isinstance(data, Mapping) or protocol.get("source") not in _SOURCE_PATHS:
        return None
    try:
        return dataset_paths_for_config(
            data, protocol["source"], protocol["trade_mode"]
        )
    except KeyError:
        return None


def _validate_request(request: RunRequest) -> dict:
    protocol = strict_json(canonical_json(dict(request.protocol)))
    missing = _PROTOCOL_REQUIRED - protocol.keys()
    if missing:
        raise ValueError(
            f"Missing required protocol fields: {', '.join(sorted(missing))}"
        )
    start, end = map(
        validate_date, (protocol["requested_start"], protocol["requested_end"])
    )
    if start > end:
        raise ValueError("Requested start follows requested end")
    expected_start = validate_date(protocol.get("expected_start", start))
    expected_end = validate_date(protocol.get("expected_end", end))
    if not start <= expected_start <= expected_end <= end:
        raise ValueError(
            "Expected market-session range must be inside the requested range"
        )
    if protocol["role"] not in _ROLES or protocol["trade_mode"] not in {
        "equities",
        "options",
    }:
        raise ValueError("Invalid run role or trade mode")
    for key in ("underlying", "timeframe", "source"):
        if not isinstance(protocol[key], str) or not protocol[key].strip():
            raise ValueError(f"Empty or invalid protocol {key}")
    required = {
        "execution": {"fill_model", "intrabar", "timing", "pending_entry", "staleness"},
        "economics": {
            "commission",
            "spread",
            "slippage",
            "multiplier",
            "pricing",
            "sizing",
            "return_denominator",
        },
        "benchmark": {"instrument", "entry", "alignment", "timezone"},
    }
    for key, fields in required.items():
        if not isinstance(protocol[key], dict) or not fields <= protocol[key].keys():
            raise ValueError(f"Incomplete protocol {key}")
    benchmark = protocol["benchmark"]
    ZoneInfo(benchmark["timezone"])
    sessions = benchmark.get("expected_sessions", [])
    if (
        not isinstance(sessions, list)
        or sorted(set(sessions)) != sessions
        or any(not start <= validate_date(session) <= end for session in sessions)
    ):
        raise ValueError(
            "Expected benchmark sessions must be unique, sorted requested dates"
        )
    if (
        not isinstance(request.label, str)
        or not isinstance(request.command, str)
        or not request.command
        or not isinstance(request.config, Mapping)
        or not request.config
    ):
        raise ValueError("Invalid label, entry point, or effective config")
    if request.experiment_id is not None:
        validate_id(request.experiment_id)
    if (
        request.experiment is not None
        and request.experiment.get("experiment_id", request.experiment_id)
        != request.experiment_id
    ):
        raise ValueError("Experiment metadata ID disagrees with the request")
    if request.experiment is not None and request.experiment_id is None:
        raise ValueError("Experiment metadata requires an experiment ID")
    if not all(isinstance(item, Relationship) for item in request.relationships):
        raise ValueError("Expected typed run relationships")

    declared_paths = protocol.get("dataset_paths")
    if declared_paths is not None and declared_paths != _bound_dataset_paths(
        request.config, protocol
    ):
        raise ValueError("Protocol dataset paths disagree with the effective config")
    return protocol


def _result_identity(manifest, metrics):

    files = {
        item.rel_path: item.sha256
        for item in manifest.artifacts
        if item.rel_path not in {"report.md", "metrics.json"}
    }
    return files, canonical_json(
        {key: value for key, value in metrics.items() if key != "run_id"}
    )


def _reproduction_relationships(catalog, manifest, metrics):
    identity = _result_identity(manifest, metrics)
    matches = catalog.reproduction_rows(
        manifest.candidate_id, manifest.protocol_fingerprint
    )
    relationships = []
    for row in matches:
        prior = RunManifest.from_json(row["manifest_json"])
        relation = (
            "reproduces"
            if identity == _result_identity(prior, strict_json(row["metrics_json"]))
            else "reproducibility_conflict"
        )
        relationships.append(
            Relationship(relation, "run", prior.run_id, "run", manifest.run_id)
        )
    return tuple(relationships)


class AtomicRunPublisher:
    """Run an injected engine using a temporary directory on the results filesystem."""

    def __init__(
        self,
        catalog: ResultsCatalog,
        *,
        clock: Callable[[], datetime] | None = None,
        git_state: Callable[[], GitState | Mapping] = get_git_state,
        run_id_factory: Callable[[], str] = run_id,
        manifests_dir: Path | None = None,
        validate_config: Callable[[dict], None] | None = None,
    ):
        self.catalog = catalog
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.git_state = git_state
        self.run_id_factory = run_id_factory
        self.manifests_dir = manifests_dir
        self.validate_config = validate_config

    def publish(
        self, request: RunRequest, engine: Callable[[Path], EngineReceipt | Mapping]
    ) -> RunManifest:
        """Validate, execute, publish, and index a run. The engine owns raw and optional artifacts."""
        protocol = _validate_request(request)
        config = strict_json(canonical_json(dict(request.config)))
        if self.validate_config is not None:
            self.validate_config(config)
        yaml_snapshot = yaml.safe_dump(config, sort_keys=True)
        arguments = strict_json(canonical_json(dict(request.arguments)))
        params = strict_json(
            canonical_json(
                candidate_config(request.candidate_parameters, request.candidate_fields)
            )
        )
        candidate = candidate_id(params, request.candidate_fields)
        experiment = (
            None
            if request.experiment is None
            else strict_json(
                canonical_json(
                    {**request.experiment, "experiment_id": request.experiment_id}
                )
            )
        )
        provenance_id = protocol["provenance_id"]
        declared_manifest = (
            load_provenance_manifest(provenance_id, manifests_dir=self.manifests_dir)
            if provenance_id is not None
            else None
        )
        git = self.git_state()
        git = asdict(git) if is_dataclass(git) else dict(git)
        if (
            not isinstance(git.get("commit"), str)
            or not git["commit"]
            or type(git.get("dirty")) is not bool
        ):
            raise ValueError("Invalid Git commit or dirty indicator")
        for key in ("tracked_diff_sha256", "untracked_manifest_sha256"):
            validate_sha256(git.get(key))
        protocol.update(
            git=git,
            manifest_schema_version=MANIFEST_SCHEMA_VERSION,
            metric_schema_version=METRICS_SCHEMA_VERSION,
            metric_estimator_version=ESTIMATOR_VERSION,
        )
        started = _utc(self.clock)
        identifier = validate_id(self.run_id_factory())
        relative = f"artifacts/{started.date().isoformat()}/{identifier}"
        with self.catalog.publication_lock():
            try:
                destination = self.catalog.relative_path(relative)
            except ValueError as exc:
                raise FileExistsError(
                    f"Run artifact directory already exists: {relative}"
                ) from exc
            if destination.exists():
                raise FileExistsError(
                    f"Run artifact directory already exists: {relative}"
                )
            self.catalog.register_running(
                identifier,
                label=request.label,
                protocol=protocol,
                started_at=started.isoformat(),
                candidate_parameters=params,
                experiment_id=request.experiment_id,
                candidate_id=candidate,
            )
            staging = None
            published = False
            try:
                if request.on_registered is not None:
                    request.on_registered(identifier)
                partition = destination.parent
                partition.mkdir(parents=True, exist_ok=True)
                _fsync_directory(partition.parent)
                _fsync_directory(self.catalog.root)
                staging = Path(mkdtemp(prefix=f".{identifier}.tmp-", dir=partition))
                receipt = EngineReceipt.parse(engine(staging))
                for name in ("config.yaml", "metrics.json", "report.md", MANIFEST_NAME):
                    path = staging / name
                    if path.exists() or path.is_symlink():
                        raise ValueError(
                            f"Engine wrote publisher-owned artifact: {name}"
                        )
                protocol.update(
                    actual_start=receipt.actual_start, actual_end=receipt.actual_end
                )
                coverage = normalize_coverage(receipt.coverage)

                dataset_paths = _bound_dataset_paths(config, protocol)

                def resolve():
                    return resolve_provenance(
                        declared_manifest,
                        source=protocol["source"],
                        trade_mode=protocol["trade_mode"],
                        options_loader_source=protocol["options_loader_source"],
                        date_coverage_pct=coverage["date_coverage_pct"],
                        cache_miss_rate=coverage["cache_miss_rate"],
                        actual_start=receipt.actual_start,
                        actual_end=receipt.actual_end,
                        manifest_sha256=protocol.get("expected_provenance_sha256"),
                        dataset_fingerprints=receipt.dataset_fingerprints,
                        dataset_paths=dataset_paths,
                    ).to_dict()

                provenance = resolve() if declared_manifest else {}
                protocol["provenance_manifest_sha256"] = provenance.get(
                    "manifest_sha256"
                )
                doc = backtest_metrics_v1(
                    staging,
                    run_id=identifier,
                    protocol=protocol,
                    coverage=coverage,
                    provenance=provenance,
                    engine_invariants_passed=receipt.engine_invariants_passed,
                    ledger_restrictions=receipt.ledger_restrictions,
                    warnings=receipt.warnings,
                )
                if (
                    declared_manifest
                    and doc["coverage"]["date_coverage_pct"]
                    != coverage["date_coverage_pct"]
                ):
                    coverage = doc["coverage"]
                    provenance = resolve()
                    doc = backtest_metrics_v1(
                        staging,
                        run_id=identifier,
                        protocol=protocol,
                        coverage=coverage,
                        provenance=provenance,
                        engine_invariants_passed=receipt.engine_invariants_passed,
                        ledger_restrictions=receipt.ledger_restrictions,
                        warnings=receipt.warnings,
                    )
                reportability = doc["reportability"]

                failed_engine = (
                    not receipt.engine_invariants_passed
                    or reportability["status"] == "FAILED"
                )
                (staging / "config.yaml").write_text(yaml_snapshot, encoding="utf-8")
                write_metrics(staging / "metrics.json", doc)
                (staging / "report.md").write_text(
                    render_report_md(
                        doc,
                        {
                            "label": request.label,
                            "protocol": protocol,
                            "config": config,
                        },
                    ),
                    encoding="utf-8",
                )
                artifacts = inventory_artifacts(staging)
                manifest = RunManifest(
                    run_id=identifier,
                    started_at=started.isoformat(),
                    completed_at=_utc(self.clock).isoformat(),
                    status="COMPLETED_WITH_FAILURES" if failed_engine else "COMPLETED",
                    reportability=reportability,
                    label=request.label,
                    experiment_id=request.experiment_id,
                    candidate_id=candidate,
                    candidate_parameters=params,
                    candidate_fields=tuple(request.candidate_fields),
                    protocol_fingerprint=protocol_fingerprint(protocol),
                    protocol=protocol,
                    relationships=tuple(request.relationships)
                    + (
                        request.run_relationships(identifier)
                        if request.run_relationships
                        else ()
                    ),
                    command=request.command,
                    arguments=arguments,
                    config=config,
                    config_sha256=sha256(canonical_json(config)),
                    provenance=provenance,
                    metric_schema_version=METRICS_SCHEMA_VERSION,
                    metric_estimator_version=ESTIMATOR_VERSION,
                    coverage=doc["coverage"],
                    engine_invariants_passed=receipt.engine_invariants_passed,
                    ledger_restrictions=tuple(receipt.ledger_restrictions),
                    warnings=tuple(receipt.warnings),
                    artifacts=artifacts,
                    metrics_sha256=next(
                        a.sha256 for a in artifacts if a.rel_path == "metrics.json"
                    ),
                    runtime={
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                    },
                    failure_reason=", ".join(reportability["reasons"])
                    if failed_engine
                    else None,
                    experiment=experiment,
                )
                lock = (
                    self.catalog.reproduction_lock()
                    if request.detect_reproductions
                    else nullcontext()
                )
                with lock:
                    if request.detect_reproductions:
                        manifest = replace(
                            manifest,
                            relationships=manifest.relationships
                            + _reproduction_relationships(
                                self.catalog,
                                manifest,
                                doc,
                            ),
                        )
                    with (staging / MANIFEST_NAME).open("xb") as handle:
                        handle.write(manifest.to_json())
                    _flush(staging)
                    if destination.exists() or destination.is_symlink():
                        raise FileExistsError(
                            f"Run artifact directory already exists: {relative}"
                        )
                    if request.before_publish is not None:
                        request.before_publish()
                    os.rename(staging, destination)
                    published = True
                    _fsync_directory(partition)
                    self.catalog.index_run(manifest, relative)
            except (Exception, KeyboardInterrupt) as exc:
                if published:
                    logger.exception(
                        "Published run %s requires catalog recovery", identifier
                    )
                    raise CatalogIndexError(identifier, relative) from exc
                logger.error("Run %s stopped before publication: %s", identifier, exc)
                try:
                    self.catalog.mark_failed(
                        identifier,
                        str(exc) or type(exc).__name__,
                        status=(
                            "ABORTED"
                            if isinstance(exc, KeyboardInterrupt)
                            else "FAILED"
                        ),
                    )
                finally:
                    if staging is not None:
                        shutil.rmtree(staging)
                raise
        return manifest
