"""Transactional SQLite index for immutable backtest bundles."""

import logging
import os
import re
import shutil
import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp, NamedTemporaryFile

import fcntl

from .identity import candidate_config, canonical_json, sha256, strict_json
from .manifest import (
    COMPLETED_STATUSES,
    MANIFEST_NAME,
    Relationship,
    RunManifest,
    anchored_path,
    validate_date,
    validate_id,
    validate_relative_path,
    verify_artifacts,
)
from .metrics_io import load_metrics

logger = logging.getLogger(__name__)

CATALOG_SCHEMA_VERSION = 1
CATALOG_NAME = "catalog.sqlite3"
BUSY_TIMEOUT_MS = 5000
RUN_STATUSES = ("RUNNING", *COMPLETED_STATUSES, "FAILED", "ABORTED")
_TERMINAL_CANDIDATES = ("VALID", "INVALID", "FAILED")
_ABORTED_REASON = "Interrupted publication"
_MISSING_BUNDLE_REASON = "Indexed artifact bundle is missing"

_SCHEMA = (
    """CREATE TABLE catalog_metadata (
        id INTEGER PRIMARY KEY CHECK(id=1), schema_version INTEGER NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE experiments (
        experiment_id TEXT PRIMARY KEY, label TEXT NOT NULL, kind TEXT NOT NULL,
        protocol_fingerprint TEXT, status TEXT NOT NULL, expected_count INTEGER NOT NULL DEFAULT 0,
        discovered_count INTEGER NOT NULL DEFAULT 0, completed_count INTEGER NOT NULL DEFAULT 0,
        valid_count INTEGER NOT NULL DEFAULT 0, invalid_count INTEGER NOT NULL DEFAULT 0,
        failed_count INTEGER NOT NULL DEFAULT 0, selected_candidate_id TEXT,
        created_at TEXT, started_at TEXT, completed_at TEXT, failure_reason TEXT,
        candidate_fields_json TEXT NOT NULL DEFAULT '[]', selection_metric TEXT,
        selection_window_json TEXT NOT NULL DEFAULT '[]', selection_lineage_json TEXT NOT NULL DEFAULT '{}',
        sealed INTEGER NOT NULL DEFAULT 0 CHECK(sealed IN (0,1)),
        expected_ids_json TEXT NOT NULL DEFAULT '[]', dsr_json TEXT, parameter_surface_json TEXT,
        FOREIGN KEY(experiment_id, selected_candidate_id)
            REFERENCES candidates(experiment_id, candidate_id) DEFERRABLE INITIALLY DEFERRED)""",
    """CREATE TABLE candidates (
        experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
        candidate_id TEXT NOT NULL, params_json TEXT NOT NULL, status TEXT NOT NULL,
        reason TEXT, run_id TEXT REFERENCES runs(run_id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED,
        raw_sharpe REAL, trade_returns_json TEXT, selection_metric TEXT, selection_lineage_json TEXT NOT NULL DEFAULT '{}',
        estimator_version TEXT, artifact_sha256 TEXT, metrics_json TEXT,
        PRIMARY KEY(experiment_id, candidate_id))""",
    """CREATE TABLE runs (
        run_id TEXT PRIMARY KEY, label TEXT NOT NULL DEFAULT '', role TEXT NOT NULL DEFAULT 'standalone',
        status TEXT NOT NULL CHECK(status IN ('RUNNING','COMPLETED','COMPLETED_WITH_FAILURES','FAILED','ABORTED')),
        reportability TEXT, reportability_reasons_json TEXT NOT NULL DEFAULT '[]',
        experiment_id TEXT REFERENCES experiments(experiment_id), candidate_id TEXT,
        protocol_fingerprint TEXT, source TEXT NOT NULL DEFAULT '',
        provenance_manifest_id TEXT, provenance_manifest_sha256 TEXT,
        requested_start TEXT, requested_end TEXT, actual_start TEXT, actual_end TEXT,
        git_commit TEXT, tracked_diff_sha256 TEXT, untracked_manifest_sha256 TEXT,
        started_at TEXT, completed_at TEXT, failure_reason TEXT,
        artifact_dir TEXT UNIQUE, manifest_sha256 TEXT, manifest_json TEXT,
        coverage_json TEXT NOT NULL DEFAULT '{}', candidate_params_json TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY(experiment_id, candidate_id) REFERENCES candidates(experiment_id, candidate_id))""",
    """CREATE TRIGGER legal_run_transition BEFORE UPDATE OF status ON runs
        WHEN NEW.status <> OLD.status AND (OLD.status <> 'RUNNING' OR NEW.status = 'RUNNING')
        BEGIN SELECT RAISE(ABORT, 'illegal run status transition'); END""",
    """CREATE TABLE metrics (
        run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
        estimator_version TEXT NOT NULL, doc_json TEXT NOT NULL, total_trades INTEGER,
        total_pnl REAL, profit_factor REAL, psr REAL, max_drawdown_pct REAL,
        win_rate REAL, raw_sharpe REAL, date_coverage_pct REAL)""",
    """CREATE TABLE artifacts (
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        kind TEXT NOT NULL, rel_path TEXT NOT NULL UNIQUE, size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
        sha256 TEXT NOT NULL, PRIMARY KEY(run_id, rel_path))""",
    """CREATE TABLE relationships (
        relation_type TEXT NOT NULL, parent_type TEXT NOT NULL, parent_id TEXT NOT NULL, parent_scope TEXT NOT NULL,
        child_type TEXT NOT NULL, child_id TEXT NOT NULL, child_scope TEXT NOT NULL,
        parent_run_id TEXT GENERATED ALWAYS AS (CASE WHEN parent_type='run' THEN parent_id END) VIRTUAL
            REFERENCES runs(run_id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
        child_run_id TEXT GENERATED ALWAYS AS (CASE WHEN child_type='run' THEN child_id END) VIRTUAL
            REFERENCES runs(run_id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
        parent_experiment_id TEXT GENERATED ALWAYS AS (CASE WHEN parent_type='experiment' THEN parent_id END) VIRTUAL
            REFERENCES experiments(experiment_id) DEFERRABLE INITIALLY DEFERRED,
        child_experiment_id TEXT GENERATED ALWAYS AS (CASE WHEN child_type='experiment' THEN child_id END) VIRTUAL
            REFERENCES experiments(experiment_id) DEFERRABLE INITIALLY DEFERRED,
        parent_candidate_id TEXT GENERATED ALWAYS AS (CASE WHEN parent_type='candidate' THEN parent_id END) VIRTUAL,
        child_candidate_id TEXT GENERATED ALWAYS AS (CASE WHEN child_type='candidate' THEN child_id END) VIRTUAL,
        FOREIGN KEY(parent_scope, parent_candidate_id) REFERENCES candidates(experiment_id, candidate_id)
            DEFERRABLE INITIALLY DEFERRED,
        FOREIGN KEY(child_scope, child_candidate_id) REFERENCES candidates(experiment_id, candidate_id)
            DEFERRABLE INITIALLY DEFERRED,
        CHECK(parent_type IN ('run','experiment','candidate')), CHECK(child_type IN ('run','experiment','candidate')),
        PRIMARY KEY(relation_type, parent_type, parent_id, parent_scope, child_type, child_id, child_scope))""",
    "CREATE INDEX runs_status ON runs(status, reportability)",
    "CREATE INDEX runs_experiment ON runs(experiment_id, candidate_id)",
    "CREATE INDEX relationships_child ON relationships(child_type, child_id, child_scope)",
)
_REQUIRED_TABLES = {
    "catalog_metadata",
    "runs",
    "metrics",
    "artifacts",
    "experiments",
    "candidates",
    "relationships",
}
_METRICS_COLUMNS = (
    "total_trades",
    "total_pnl",
    "profit_factor",
    "psr",
    "max_drawdown_pct",
    "win_rate",
    "raw_sharpe",
)
_EXPERIMENT_COLUMNS = {
    "label",
    "kind",
    "protocol_fingerprint",
    "status",
    "expected_count",
    "discovered_count",
    "completed_count",
    "valid_count",
    "invalid_count",
    "failed_count",
    "selected_candidate_id",
    "created_at",
    "started_at",
    "completed_at",
    "failure_reason",
    "candidate_fields_json",
    "selection_metric",
    "selection_window_json",
    "selection_lineage_json",
    "sealed",
    "expected_ids_json",
    "dsr_json",
    "parameter_surface_json",
}

_EXPERIMENT_COLUMN_DEFAULTS = {
    "expected_count": 0,
    "discovered_count": 0,
    "completed_count": 0,
    "valid_count": 0,
    "invalid_count": 0,
    "failed_count": 0,
    "candidate_fields_json": "[]",
    "selection_window_json": "[]",
    "selection_lineage_json": "{}",
    "sealed": 0,
    "expected_ids_json": "[]",
}

_RUN_DEFAULTS = {
    "label": "",
    "role": "standalone",
    "source": "",
    "reportability_reasons_json": "[]",
    "coverage_json": "{}",
    "candidate_params_json": "{}",
}
_CANDIDATE_COLUMNS = (
    "experiment_id",
    "candidate_id",
    "params_json",
    "status",
    "reason",
    "run_id",
    "raw_sharpe",
    "trade_returns_json",
    "selection_metric",
    "selection_lineage_json",
    "estimator_version",
    "artifact_sha256",
    "metrics_json",
)


class CatalogError(RuntimeError):
    """Catalog storage or integrity error."""


class InvalidCatalogError(CatalogError):
    """An existing database requires an explicit rebuild."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value) -> str:
    return canonical_json(value).decode("ascii")


def _bind(columns):
    return ", ".join(f"{name}=?" for name in columns)


def _declared_experiment_columns(doc):
    """The ``experiments`` columns ``doc`` names, bound as SQLite stores them (no fill-ins)."""
    values = {}
    for key, value in doc.items():
        if key == "experiment_id":
            continue
        if key + "_json" in _EXPERIMENT_COLUMNS:
            key, value = key + "_json", None if value is None else _json(value)
        if key not in _EXPERIMENT_COLUMNS:
            raise ValueError(f"Unknown experiment field: {key}")
        values[key] = value
    return values


def _experiment_values(experiment_id, doc):
    """The ``experiments`` columns ``doc`` declares, with label/kind/status filled in as the
    ``experiments`` DDL requires (what ``_write_experiment`` binds)."""
    validate_id(experiment_id)
    values = _declared_experiment_columns(doc)
    values.setdefault("label", experiment_id)
    values.setdefault("kind", "unclassified")
    values.setdefault("status", "RUNNING")
    return values


def _experiment_row(experiment_id, declarations, overlay):
    base = {}
    for _, values in sorted(declarations, key=lambda item: item[0]):
        for column, value in values.items():
            base.setdefault(column, value)
    base.update(overlay or {})
    base.setdefault("label", experiment_id)
    base.setdefault("kind", "unclassified")
    base.setdefault("status", "RUNNING")
    return {
        column: base.get(column, _EXPERIMENT_COLUMN_DEFAULTS.get(column))
        for column in _EXPERIMENT_COLUMNS
    }


def _declared_candidate_row(manifest, document):
    stats = document["metrics"]
    sharpe = document.get("trade_sharpe", {})
    trades = next(
        (item.sha256 for item in manifest.artifacts if item.rel_path == "backtest.csv"),
        None,
    )
    valid = manifest.reportability["status"] in {
        "REPORTABLE",
        "REPORTABLE_WITH_WARNINGS",
    }
    return dict(
        params_json=_json(manifest.candidate_parameters),
        status="VALID" if valid else "INVALID",
        reason=manifest.failure_reason,
        run_id=manifest.run_id,
        raw_sharpe=stats.get("raw_sharpe"),
        trade_returns_json=_json(sharpe.get("returns")),
        estimator_version=sharpe.get("estimator_id"),
        artifact_sha256=trades,
        metrics_json=_json(stats),
        selection_metric=None,
        selection_lineage_json="{}",
    )


def _run_row(**values):
    """A complete ``runs`` row: the named values over the DDL defaults, every other column NULL."""
    row: dict = dict.fromkeys(
        (
            "run_id",
            "label",
            "role",
            "status",
            "reportability",
            "reportability_reasons_json",
            "experiment_id",
            "candidate_id",
            "protocol_fingerprint",
            "source",
            "provenance_manifest_id",
            "provenance_manifest_sha256",
            "requested_start",
            "requested_end",
            "actual_start",
            "actual_end",
            "git_commit",
            "tracked_diff_sha256",
            "untracked_manifest_sha256",
            "started_at",
            "completed_at",
            "failure_reason",
            "artifact_dir",
            "manifest_sha256",
            "manifest_json",
            "coverage_json",
            "candidate_params_json",
        ),
        None,
    )
    row.update(_RUN_DEFAULTS)
    row.update(values)
    return row


def _endpoints(row):
    """``(kind, id, scope)`` for both endpoints of a relationships row tuple."""
    _, parent_type, parent_id, parent_scope, child_type, child_id, child_scope = row
    return (parent_type, parent_id, parent_scope), (child_type, child_id, child_scope)


class _EveryRun:
    """``final_runs`` sentinel: every run endpoint counts as final, so a snapshot materializes its
    FULL declaration (no link dropped, no edge skipped). The planner applies the final-run policy
    itself, against the final model."""

    __slots__ = ()

    def __contains__(self, run_id):
        return True


@dataclass
class _BundlePlan:
    """One verified bundle and everything it declares, as stored rows."""

    manifest: RunManifest
    document: dict
    digest: str
    relative: str
    run_row: dict | None = None
    metrics: tuple | None = None
    artifacts: list | None = None
    experiment_values: dict | None = None
    candidate: tuple | None = None
    relationships: list | None = None
    rejected: str | None = None
    digest_conflict: bool = False

    @property
    def experiment_id(self):
        return self.manifest.experiment_id


@dataclass
class _SidecarPlan:
    """One loadable lifecycle snapshot and everything it declares (materialized on a scratch)."""

    relative: str
    experiment_id: str
    experiment_values: dict
    candidates: dict
    relationships: list
    rejected: str | None = None


@dataclass
class _Model:
    """The surviving sources and everything they supply, at one step of the fixed point."""

    surviving: list
    accepted: list
    runs: dict
    experiments: dict
    candidates: dict
    known_experiments: set
    known_candidates: set
    stale_aborted: int
    existing: dict = field(default_factory=dict)

    def __post_init__(self):

        self._final_runs = frozenset(
            bundle.manifest.run_id for bundle in self.surviving
        )

    @property
    def final_runs(self):
        return self._final_runs


@dataclass
class RebuildPlan:
    existing: dict
    bundles: dict = field(default_factory=dict)
    unverified: list = field(default_factory=list)
    sidecars: list = field(default_factory=list)
    invalid_sidecars: list = field(default_factory=list)
    receipts: list = field(default_factory=list)
    known_experiments: set = field(default_factory=set)
    known_candidates: set = field(default_factory=set)
    declared_params: dict = field(default_factory=dict)
    model: _Model | None = None
    experiments: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)
    runs: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    relationships: set = field(default_factory=set)
    stale_aborted: int = 0

    @property
    def quarantine(self):
        """``(relative, reason)`` for every bundle to move, in the order the moves happen."""
        rejected = sorted(
            (bundle for bundle in self.bundles.values() if bundle.rejected is not None),
            key=lambda bundle: bundle.manifest.run_id,
        )
        return list(self.unverified) + [
            (bundle.relative, bundle.rejected) for bundle in rejected
        ]

    @property
    def rejected_sidecars(self):
        return [sidecar for sidecar in self.sidecars if sidecar.rejected is not None]

    def check(self):
        """Raise ``CatalogError`` unless every reference in the model resolves inside the model."""
        problems = []
        for experiment_id, row in self.experiments.items():
            selected = row.get("selected_candidate_id")
            if (
                selected is not None
                and (experiment_id, selected) not in self.candidates
            ):
                problems.append(
                    f"experiments.{experiment_id} selects undefined candidate {selected}"
                )
        for (experiment_id, candidate_id), row in self.candidates.items():
            if experiment_id not in self.experiments:
                problems.append(
                    f"candidates.({experiment_id}, {candidate_id}) has no experiment {experiment_id}"
                )
            if row.get("run_id") is not None and row["run_id"] not in self.runs:
                problems.append(
                    f"candidates.({experiment_id}, {candidate_id}) links missing run {row['run_id']}"
                )
        for run_id, row in self.runs.items():
            if (
                row.get("experiment_id") is not None
                and (row["experiment_id"], row.get("candidate_id"))
                not in self.candidates
            ):
                problems.append(
                    f"runs.{run_id} references missing candidate ({row['experiment_id']}, {row.get('candidate_id')})"
                )
        for run_id in self.metrics:
            if run_id not in self.runs:
                problems.append(f"metrics for missing run {run_id}")
        for row in self.artifacts:
            if row[0] not in self.runs:
                problems.append(f"artifacts for missing run {row[0]}")
        for row in self.relationships:
            for kind, identifier, scope in _endpoints(row):
                if kind == "run" and identifier not in self.runs:
                    problems.append(f"{row[0]}: missing run {identifier}")
                elif kind == "experiment" and identifier not in self.experiments:
                    problems.append(f"{row[0]}: missing experiment {identifier}")
                elif kind == "candidate" and (scope, identifier) not in self.candidates:
                    problems.append(f"{row[0]}: missing candidate {identifier}")

        directories = {}
        for run_id, row in self.runs.items():
            directory = row.get("artifact_dir")
            if directory is not None and run_id in self.metrics:
                if directory in directories:
                    problems.append(
                        f"runs {directories[directory]} and {run_id} share artifact_dir {directory}"
                    )
                directories[directory] = run_id
        owners = {}
        for row in self.artifacts:
            if row[2] in owners:
                problems.append(
                    f"artifacts {row[2]} claimed by {owners[row[2]]} and {row[0]}"
                )
            owners[row[2]] = row[0]
        if problems:
            raise CatalogError("Rebuild plan is not closed: " + "; ".join(problems[:6]))


class ResultsCatalog:
    """Open or initialize the catalog under results_root/catalog.sqlite3."""

    def __init__(self, results_root: Path | str):
        self.root = Path(results_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / CATALOG_NAME
        if not self._safe_db_path().exists():
            with self.publication_lock(exclusive=True):
                self._initialize()
        with self.publication_lock():
            self._validate()

    def _safe_db_path(self):
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                path = anchored_path(self.root, CATALOG_NAME + suffix)
            except ValueError as exc:
                raise InvalidCatalogError(
                    f"Invalid catalog file {CATALOG_NAME + suffix}: {exc}; run rebuild-catalog"
                ) from exc
            if path.exists() and not path.is_file():
                raise InvalidCatalogError(
                    f"Invalid catalog file {path.name}; run rebuild-catalog"
                )
        return self.db_path

    @contextmanager
    def publication_lock(self, *, exclusive: bool = False):
        """Hold a shared publication lock or a nonblocking exclusive recovery lock."""
        path = self.root / ".catalog.lock"
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
        ) as handle:
            try:
                fcntl.flock(
                    handle,
                    fcntl.LOCK_EX | fcntl.LOCK_NB
                    if exclusive
                    else fcntl.LOCK_SH | fcntl.LOCK_NB,
                )
            except BlockingIOError as exc:
                raise CatalogError(
                    "Another catalog recovery or publication is active"
                ) from exc
            yield

    @contextmanager
    def reproduction_lock(self):
        """Serialize result digest comparison and indexing across publishers."""
        with os.fdopen(
            os.open(
                self.root / ".reproduction.lock",
                os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW,
                0o600,
            )
        ) as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def reproduction_rows(self, candidate_id: str, fingerprint: str) -> list[dict]:
        return self._read(
            """SELECT r.manifest_json, m.doc_json AS metrics_json
               FROM runs r JOIN metrics m USING (run_id)
               WHERE candidate_id=? AND protocol_fingerprint=? AND status IN (?,?)
               ORDER BY completed_at, run_id""",
            (candidate_id, fingerprint, *COMPLETED_STATUSES),
        )

    def _connect(self, *, create: bool = False) -> sqlite3.Connection:
        path = self._safe_db_path()
        connection = sqlite3.connect(
            path.as_uri() + ("?mode=rwc" if create else "?mode=rw"),
            uri=True,
            timeout=BUSY_TIMEOUT_MS / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    @contextmanager
    def _transaction(self, *, recovering=False):
        lock = nullcontext() if recovering else self.publication_lock()
        with lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _initialize(self):
        if self.db_path.exists():
            return
        try:
            with closing(self._connect(create=True)) as db:
                db.execute("BEGIN IMMEDIATE")
                for sql in _SCHEMA:
                    db.execute(sql)
                db.execute(f"PRAGMA user_version={CATALOG_SCHEMA_VERSION}")
                now = _now()
                db.execute(
                    "INSERT INTO catalog_metadata VALUES (1, ?, ?, ?)",
                    (CATALOG_SCHEMA_VERSION, now, now),
                )
                db.commit()
                try:
                    mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                except sqlite3.OperationalError as exc:
                    logger.warning("WAL unavailable for %s: %s", self.db_path, exc)
                    mode = db.execute("PRAGMA journal_mode").fetchone()[0]
                if mode.lower() != "wal":
                    logger.info("Catalog uses SQLite journal mode %s", mode)
        except sqlite3.DatabaseError as exc:
            raise CatalogError(
                f"Could not initialize {self.db_path}; run rebuild-catalog"
            ) from exc

    def _validate(self):
        try:
            if not self.db_path.stat().st_size:
                raise ValueError("empty database")
            with closing(self._connect()) as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version != CATALOG_SCHEMA_VERSION:
                    raise ValueError(f"unsupported schema version {version}")
                tables = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                if not _REQUIRED_TABLES <= tables:
                    raise ValueError("incomplete catalog schema")
                metadata = db.execute(
                    "SELECT schema_version FROM catalog_metadata WHERE id=1"
                ).fetchone()
                if (
                    not metadata
                    or metadata[0] != version
                    or db.execute("PRAGMA quick_check").fetchone()[0] != "ok"
                ):
                    raise ValueError("damaged database or catalog metadata")
                if db.execute("PRAGMA foreign_key_check").fetchone():
                    raise ValueError("invalid catalog relationships")
        except (OSError, sqlite3.DatabaseError, ValueError) as exc:
            raise InvalidCatalogError(
                f"Invalid catalog {self.db_path}: {exc}; run rebuild-catalog"
            ) from exc

    def relative_path(self, relative: str) -> Path:
        return anchored_path(self.root, relative)

    def register_running(
        self,
        run_id: str,
        *,
        label: str = "",
        protocol: dict | None = None,
        started_at: str | None = None,
        candidate_parameters: dict | None = None,
        experiment_id: str | None = None,
        candidate_id: str | None = None,
    ) -> None:
        validate_id(run_id)
        protocol = protocol or {}
        with self._transaction() as db:
            if (
                experiment_id
                and not db.execute(
                    "SELECT 1 FROM candidates WHERE experiment_id=? AND candidate_id=?",
                    (experiment_id, candidate_id),
                ).fetchone()
            ):
                experiment_id = None
            try:
                db.execute(
                    """INSERT INTO runs(run_id,label,role,status,source,requested_start,requested_end,
                       provenance_manifest_id,started_at,candidate_params_json,experiment_id,candidate_id)
                       VALUES (?,?,?,'RUNNING',?,?,?,?,?,?,?,?)""",
                    (
                        run_id,
                        label,
                        protocol.get("role", "standalone"),
                        protocol.get("source", ""),
                        protocol.get("requested_start"),
                        protocol.get("requested_end"),
                        protocol.get("provenance_id"),
                        started_at or _now(),
                        _json(candidate_parameters or {}),
                        experiment_id,
                        candidate_id,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise FileExistsError(f"Run ID already registered: {run_id}") from exc

    def mark_failed(
        self,
        run_id: str,
        reason: str,
        *,
        status: str = "FAILED",
        completed_at: str | None = None,
    ) -> None:
        if status not in {"FAILED", "ABORTED"}:
            raise ValueError(f"Invalid terminal status: {status}")
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE runs SET status=?, reportability='FAILED', reportability_reasons_json=?,
                   failure_reason=?, completed_at=? WHERE run_id=? AND status='RUNNING'""",
                (status, _json([reason]), reason, completed_at or _now(), run_id),
            ).rowcount
            if not changed:
                raise ValueError(f"Illegal run transition for {run_id} to {status}")

    def write_experiment(
        self, experiment_id: str, *, label: str, kind: str, status: str, **metadata
    ) -> None:
        with self._transaction() as db:
            self._write_experiment(
                db, experiment_id, dict(metadata, label=label, kind=kind, status=status)
            )

    def _write_experiment(self, db, experiment_id, doc, *, recover=False):
        """Insert the declared columns; on conflict update them (``recover``: leave the row alone)."""
        values = _experiment_values(experiment_id, doc)
        columns = list(values)
        placeholders = ", ".join("?" for _ in range(1 + len(columns)))
        updates = "DO NOTHING" if recover else "DO UPDATE SET " + _bind(columns)
        bindings = (experiment_id, *values.values())
        if not recover:
            bindings += tuple(values.values())
        db.execute(
            f"""INSERT INTO experiments (experiment_id, {", ".join(columns)})
                       VALUES ({placeholders}) ON CONFLICT(experiment_id) {updates}""",
            bindings,
        )

    @staticmethod
    def _write_experiment_row(db, experiment_id, row):
        """Overwrite ``experiments`` with a complete modeled row — every column."""
        columns = list(row)
        db.execute(
            f"INSERT INTO experiments (experiment_id, {', '.join(columns)}) VALUES ({', '.join('?' for _ in range(1 + len(columns)))})"
            f" ON CONFLICT(experiment_id) DO UPDATE SET {_bind(columns)}",
            (experiment_id, *row.values(), *row.values()),
        )

    def write_candidate(
        self,
        experiment_id: str,
        candidate_id: str,
        params: dict,
        *,
        status: str,
        reason: str | None = None,
        run_id: str | None = None,
        raw_sharpe: float | None = None,
        trade_returns: Iterable[float] | None = None,
        selection_metric: str | None = None,
        selection_lineage: dict | None = None,
        estimator_version: str | None = None,
        artifact_sha256: str | None = None,
        metrics: dict | None = None,
    ) -> None:
        with self._transaction() as db:
            self._write_candidate(
                db,
                experiment_id,
                candidate_id,
                params,
                status=status,
                reason=reason,
                run_id=run_id,
                raw_sharpe=raw_sharpe,
                trade_returns=trade_returns,
                selection_metric=selection_metric,
                selection_lineage=selection_lineage,
                estimator_version=estimator_version,
                artifact_sha256=artifact_sha256,
                metrics=metrics,
            )

    @staticmethod
    def _write_candidate(
        db,
        experiment_id,
        candidate_id,
        params,
        *,
        status,
        reason=None,
        run_id=None,
        raw_sharpe=None,
        trade_returns=None,
        selection_metric=None,
        selection_lineage=None,
        estimator_version=None,
        artifact_sha256=None,
        metrics=None,
    ):
        validate_id(experiment_id)
        validate_id(candidate_id)
        encoded_params = _json(params)
        original = db.execute(
            "SELECT params_json FROM candidates WHERE experiment_id=? AND candidate_id=?",
            (experiment_id, candidate_id),
        ).fetchone()
        if original is not None:
            conflict = ResultsCatalog._candidate_conflict(
                {original["params_json"]}, candidate_id, encoded_params
            )
            if conflict:
                raise ValueError(conflict)
        db.execute(
            """INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(experiment_id, candidate_id) DO UPDATE SET status=excluded.status,
               reason=excluded.reason,run_id=excluded.run_id,raw_sharpe=excluded.raw_sharpe,
               trade_returns_json=excluded.trade_returns_json,selection_metric=excluded.selection_metric,
               selection_lineage_json=excluded.selection_lineage_json,estimator_version=excluded.estimator_version,
               artifact_sha256=excluded.artifact_sha256,metrics_json=excluded.metrics_json""",
            (
                experiment_id,
                candidate_id,
                encoded_params,
                status,
                reason,
                run_id,
                raw_sharpe,
                _json(list(trade_returns)) if trade_returns is not None else None,
                selection_metric,
                _json(selection_lineage or {}),
                estimator_version,
                artifact_sha256,
                _json(metrics) if metrics is not None else None,
            ),
        )

    def add_relationship(
        self, relationship: Relationship, *, experiment_id: str | None = None
    ) -> None:
        with self._transaction() as db:
            self._add_relationship(db, relationship, experiment_id)

    @classmethod
    def _relationship_row(cls, relation, experiment_id):
        parent_scope = (
            (relation.parent_experiment_id or experiment_id)
            if relation.parent_type == "candidate"
            else ""
        )
        child_scope = (
            (relation.child_experiment_id or experiment_id)
            if relation.child_type == "candidate"
            else ""
        )
        if parent_scope is None or child_scope is None:
            raise ValueError(
                "Candidate relationship endpoints require an experiment scope"
            )
        return (
            relation.relation_type,
            relation.parent_type,
            relation.parent_id,
            parent_scope,
            relation.child_type,
            relation.child_id,
            child_scope,
        )

    @classmethod
    def _add_relationship(cls, db, relation, experiment_id):
        db.execute(
            "INSERT OR IGNORE INTO relationships VALUES (?,?,?,?,?,?,?)",
            cls._relationship_row(relation, experiment_id),
        )

    def load_experiment_snapshot(self, experiment_id: str) -> dict:
        """Read the authoritative lifecycle snapshot, raising if it is missing or malformed.

        The *complete* shape is validated here, not just the identity headers: any structural
        defect that slips past this check would otherwise raise mid-restore. Rejecting it here
        routes it to ``invalid_sidecars`` instead (the planner's probe re-raises nothing).
        """
        validate_id(experiment_id)
        path = self.relative_path(f"experiments/{experiment_id}/experiment.json")
        doc = strict_json(path.read_bytes())
        if (
            not isinstance(doc, dict)
            or doc.get("schema_version") != 1
            or (
                not isinstance(doc.get("experiment"), dict)
                or doc["experiment"].get("experiment_id") != experiment_id
            )
        ):
            raise ValueError(f"Invalid experiment snapshot: {experiment_id}")
        if type(doc.get("revision")) is not int:
            raise ValueError(f"Invalid experiment snapshot revision: {experiment_id}")
        candidates = doc.get("candidates")
        if not isinstance(candidates, dict):
            raise ValueError(f"Invalid experiment snapshot candidates: {experiment_id}")
        for candidate_id, row in candidates.items():
            if not isinstance(row, dict) or "params" not in row:
                raise ValueError(
                    f"Invalid candidate in experiment snapshot {experiment_id}: {candidate_id}"
                )
        if not isinstance(doc.get("relationships"), list):
            raise ValueError(
                f"Invalid experiment snapshot relationships: {experiment_id}"
            )
        return doc

    def persist_experiment_snapshot(
        self, snapshot: dict, *, expected_revision: int | None
    ) -> None:
        """Commit the full lifecycle snapshot and refresh its SQLite projection.

        The sidecar is replaced before committing SQLite. Rebuild replays the
        sidecar if an interruption separates those two operations.
        """
        experiment_id = validate_id(snapshot["experiment"]["experiment_id"])
        parent = self.relative_path(f"experiments/{experiment_id}")
        path = parent / "experiment.json"
        with self._transaction() as db:
            exists = path.exists()
            revision = (
                self.load_experiment_snapshot(experiment_id)["revision"]
                if exists
                else None
            )
            if revision != expected_revision or (
                revision is None
                and db.execute(
                    "SELECT 1 FROM experiments WHERE experiment_id=?", (experiment_id,)
                ).fetchone()
            ):
                raise ValueError(
                    f"Experiment already exists or changed concurrently: {experiment_id}"
                )
            if (
                snapshot["schema_version"] != 1
                or snapshot["revision"] != (revision or 0) + 1
            ):
                raise ValueError("Invalid lifecycle snapshot revision")
            self._restore_experiment_snapshot(db, snapshot)
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError(
                    f"Experiment snapshot references missing evidence: {experiment_id}"
                )
            parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with NamedTemporaryFile(
                    dir=parent, prefix=".experiment-", delete=False
                ) as handle:
                    temporary = Path(handle.name)
                    handle.write(canonical_json(snapshot))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
                for directory in (parent, parent.parent, self.root):
                    handle = os.open(
                        directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                    )
                    try:
                        os.fsync(handle)
                    finally:
                        os.close(handle)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def _experiment_sidecars(self):
        root = self.relative_path("experiments")
        for path in sorted(root.glob("*/experiment.json")):
            yield path.relative_to(self.root).as_posix()

    def _experiment_snapshots(self):
        snapshots, invalid = [], []
        for relative in self._experiment_sidecars():
            try:
                snapshots.append(
                    self.load_experiment_snapshot(Path(relative).parent.name)
                )
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                logger.warning(
                    "Ignoring malformed experiment snapshot %s: %s", relative, exc
                )
                invalid.append(relative)
        return snapshots, invalid

    def _restore_experiment_snapshot(
        self, db, snapshot, *, recover=False, final_runs=None
    ):
        experiment = snapshot["experiment"]
        identifier = experiment["experiment_id"]
        self._write_experiment(db, identifier, experiment, recover=recover)
        written = []
        for candidate_id, row in snapshot["candidates"].items():
            details = dict(row)
            params = details.pop("params")
            run_id = details.pop("run_id", None)
            if run_id is not None and recover:
                validate_id(run_id)
                if not self._final_run(db, run_id, final_runs):
                    run_id = None
            self._write_candidate(
                db, identifier, candidate_id, params, run_id=run_id, **details
            )
            written.append((identifier, candidate_id))
        added = []
        skipped = []
        for item in snapshot["relationships"]:
            relation = Relationship(**item)
            if recover and any(
                kind == "run" and not self._final_run(db, rid, final_runs)
                for kind, rid in (
                    (relation.parent_type, relation.parent_id),
                    (relation.child_type, relation.child_id),
                )
            ):
                skipped.append((relation, identifier))
                continue
            self._add_relationship(db, relation, identifier)
            added.append((relation, identifier))
        return written, added, skipped

    @staticmethod
    def _final_run(db, run_id, final_runs=None):
        if final_runs is not None:
            return run_id in final_runs
        return db.execute(
            "SELECT 1 FROM runs WHERE run_id=? AND status IN (?,?)",
            (run_id, *COMPLETED_STATUSES),
        ).fetchone()

    def _read(self, statement, params=()) -> list[dict]:
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(statement, params)]

    def run_rows(self) -> list[dict]:
        return self._read(
            """SELECT r.*, m.doc_json AS metrics_json FROM runs r LEFT JOIN metrics m USING (run_id)
               ORDER BY r.started_at DESC, r.run_id"""
        )

    def summary_rows(self, minimums: dict | None = None) -> list[dict]:
        """Read searchable columns without loading the per-trade returns in metrics JSON."""
        allowed = (*_METRICS_COLUMNS, "date_coverage_pct")
        minimums = minimums or {}
        if not minimums.keys() <= set(allowed):
            raise ValueError("Invalid summary metric filter")
        clause = " AND ".join(f"m.{key}>=?" for key in minimums) or "1"
        metrics = ", ".join(f"m.{key} AS metric_{key}" for key in allowed)
        return self._read(
            f"""SELECT r.*, {metrics} FROM runs r LEFT JOIN metrics m USING (run_id)
                WHERE {clause} ORDER BY r.started_at DESC, r.run_id""",
            tuple(minimums.values()),
        )

    def get_run(self, run_id: str) -> dict | None:
        rows = self._read(
            "SELECT r.*, m.doc_json AS metrics_json FROM runs r LEFT JOIN metrics m USING (run_id) WHERE r.run_id=?",
            (run_id,),
        )
        return rows[0] if rows else None

    def metric_summary_row(self, run_id: str) -> dict | None:
        """Read the searchable metric columns for a verified run."""
        columns = ", ".join(
            ("estimator_version", *_METRICS_COLUMNS, "date_coverage_pct")
        )
        rows = self._read(f"SELECT {columns} FROM metrics WHERE run_id=?", (run_id,))
        return rows[0] if rows else None

    def artifact_rows(self, run_id: str) -> list[dict]:
        return self._read(
            "SELECT kind,rel_path,size_bytes,sha256 FROM artifacts WHERE run_id=? ORDER BY rel_path",
            (run_id,),
        )

    def experiment_rows(self) -> list[dict]:
        return self._read(
            "SELECT * FROM experiments ORDER BY created_at DESC, experiment_id"
        )

    def candidate_rows(self, experiment_id: str) -> list[dict]:
        return self._read(
            "SELECT * FROM candidates WHERE experiment_id=? ORDER BY candidate_id",
            (experiment_id,),
        )

    def relationship_rows(self, endpoint_type: str, endpoint_id: str) -> list[dict]:
        return self._read(
            """SELECT relation_type,parent_type,parent_id,parent_scope,child_type,child_id,child_scope
               FROM relationships WHERE (parent_type=? AND parent_id=?) OR (child_type=? AND child_id=?)
               OR parent_scope=? OR child_scope=?
               ORDER BY relation_type,parent_type,parent_id,parent_scope,child_type,child_id,child_scope""",
            (
                endpoint_type,
                endpoint_id,
                endpoint_type,
                endpoint_id,
                endpoint_id if endpoint_type == "experiment" else None,
                endpoint_id if endpoint_type == "experiment" else None,
            ),
        )

    def _partitions(self):
        base = self.relative_path("artifacts")
        if not base.exists():
            return
        for partition in sorted(base.iterdir()):
            if (
                re.fullmatch(r"\d{4}-\d{2}-\d{2}", partition.name)
                and partition.is_dir()
                and not partition.is_symlink()
            ):
                try:
                    validate_date(partition.name)
                except ValueError:
                    continue
                yield partition

    def _bundles(self):
        for partition in self._partitions():
            for bundle in sorted(partition.iterdir()):
                if not bundle.name.startswith(".") and (
                    bundle.is_dir() or bundle.is_symlink()
                ):
                    yield bundle.relative_to(self.root).as_posix()

    def health(self) -> dict:
        bundles = {
            rel
            for rel in self._bundles()
            if not (self.root / rel).is_symlink()
            and (self.root / rel / MANIFEST_NAME).is_file()
        }
        with closing(self._connect()) as db:
            indexed = {
                row[0]
                for row in db.execute(
                    "SELECT artifact_dir FROM runs WHERE status IN (?,?)",
                    COMPLETED_STATUSES,
                )
            }
            running = db.execute(
                "SELECT count(*) FROM runs WHERE status='RUNNING'"
            ).fetchone()[0]
            wal = db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
            foreign_keys = bool(db.execute("PRAGMA foreign_keys").fetchone()[0])
            foreign_key_errors = len(db.execute("PRAGMA foreign_key_check").fetchall())
        try:
            with self.publication_lock(exclusive=True):
                stale_running = running
        except CatalogError:
            stale_running = 0
        return dict(
            db_path=CATALOG_NAME,
            schema_version=CATALOG_SCHEMA_VERSION,
            wal_mode=wal,
            foreign_keys=foreign_keys,
            indexed_runs=len(indexed),
            manifest_count=len(bundles),
            orphan_count=len(bundles - indexed),
            stale_running_count=stale_running,
            missing_bundle_count=len(indexed - bundles),
            foreign_key_errors=foreign_key_errors,
        )

    def _quarantine(self, relative, reason):
        source = self.root / relative
        partition, name = source.parent.name, source.name
        base = self.relative_path(f"artifacts/.quarantine/{partition}/{name}")
        if base.exists() or base.is_symlink():
            base = base.with_name(f"{name}-{sha256(reason.encode())[:16]}")
        attempt = 0
        while base.exists() or base.is_symlink():
            attempt += 1
            base = base.with_name(f"{name}-{sha256(reason.encode())[:16]}-{attempt}")
        base.mkdir(parents=True)
        receipt = {"relative": relative, "failure_reason": reason}
        (base / "failure.json").write_bytes(canonical_json(receipt))
        source.rename(base / "bundle")
        logger.warning("Quarantined %s: %s", relative, reason)
        return base.relative_to(self.root).as_posix()

    def _recovery_receipts(self):
        """Every ``failure.json`` that still sits beside its ``bundle``: ``(receipt, bundle dir)``,
        the dir relative to the root."""
        root = self.relative_path("artifacts/.quarantine")
        for path in sorted(root.glob("*/*/failure.json")):
            have_bundle = path.with_name("bundle")
            if have_bundle.exists() or have_bundle.is_symlink():
                receipt = strict_json(
                    self.relative_path(
                        path.relative_to(self.root).as_posix()
                    ).read_bytes()
                )
                yield receipt, have_bundle.relative_to(self.root).as_posix()

    @staticmethod
    def _receipt_name(relative, reserved, existing):
        """The run_id a quarantine receipt is filed under (``_record_quarantine``'s naming rule).

        A receipt is informative evidence, never an authority: it must not take the name of a
        run the rebuild is indexing from a valid bundle, nor of a different artifact, so a
        colliding receipt is filed under the synthetic ``quarantine-<sha256>`` name instead —
        and the synthetic is checked for availability against EVERY planned/known id too: a
        valid run may legitimately be called ``quarantine-<sha>`` (a receipt landing
        on such a run would overwrite its row). On collision the hash input is extended with a
        counter suffix until the name is free; the extension is deterministic, so a replayed
        receipt re-files under the same id.
        """
        taken = False
        name = Path(relative).name
        try:
            validate_id(name)
        except ValueError:
            taken = True
        if not taken:
            row = existing.get(name)
            taken = name in reserved or (
                row and row["artifact_dir"] not in {None, relative}
            )
        if not taken:
            return name
        counter = 0
        while True:
            synthetic = (
                "quarantine-" + sha256(f"{relative}\n{counter}".encode())[:32]
                if counter
                else "quarantine-" + sha256(relative.encode())[:32]
            )
            row = existing.get(synthetic)
            if synthetic not in reserved and not (
                row and row["artifact_dir"] not in {None, relative}
            ):
                return synthetic
            counter += 1

    @staticmethod
    def _receipt_row(name, reason):
        """The terminal FAILED row a quarantine receipt files."""
        return _run_row(
            run_id=name,
            status="FAILED",
            reportability="FAILED",
            reportability_reasons_json=_json([reason]),
            failure_reason=reason,
        )

    def _plan_rebuild(self) -> RebuildPlan:
        plan = RebuildPlan(
            existing={row["run_id"]: row for row in self._read("SELECT * FROM runs")}
        )
        self._plan_bundles(plan)
        self._plan_sidecars(plan)
        plan.receipts = list(self._recovery_receipts())
        for _, bundle_dir in plan.receipts:
            self._declare_known(plan, bundle_dir)
        self._resolve_identity_conflicts(plan)
        self._judge(plan)
        self._materialize(plan)
        return plan

    def _declare_known(self, plan, relative):
        """Harvest a bundle's manifest declarations into the plan's ``known`` sets and its
        candidate params into ``plan.declared_params``.

        ``known`` answers one question for the relationship policy — did anything in the tree,
        its quarantine or a snapshot EVER declare this endpoint? — and must give the same answer
        on every rebuild: a bundle that was in the tree on rebuild #1 sits in quarantine on #2,
        so both are harvested. ``declared_params`` answers the same question for the candidate
        identity conflict rule (``_candidate_conflict``): a manifest's candidate parameters are
        hash-verified bytes, so they are evidence whichever source declared them and whatever
        later rejected that source for OTHER reasons — as the identity-covered unit
        (``_identity_params``), so an extra un-hashed parameter on a bundle that failed
        verification never "conflicts" the healthy bundles declaring the same identity. A
        manifest that cannot be read declares nothing.
        """
        try:
            manifest = RunManifest.from_json(
                anchored_path(self.relative_path(relative), MANIFEST_NAME).read_bytes()
            )
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return
        if manifest.experiment_id:
            plan.known_experiments.add(manifest.experiment_id)
            plan.known_candidates.add((manifest.experiment_id, manifest.candidate_id))
            plan.declared_params.setdefault(
                (manifest.experiment_id, manifest.candidate_id), set()
            ).add(
                self._identity_params(
                    manifest.candidate_parameters, manifest.candidate_fields
                )
            )

    def _plan_bundles(self, plan):
        for relative in self._bundles():
            try:
                manifest, document, digest = self._bundle(relative)
            except (OSError, ValueError) as exc:
                plan.unverified.append((relative, str(exc)))
                self._declare_known(plan, relative)
                continue
            self._declare_known(plan, relative)
            if manifest.run_id in plan.bundles:
                planned = plan.bundles[manifest.run_id]
                recorded = plan.existing.get(manifest.run_id)

                def rank(copy_digest, copy_relative):
                    return (
                        self._is_recorded_digest(recorded, copy_digest),
                        bool(recorded and recorded["artifact_dir"] == copy_relative),
                    )

                if rank(digest, relative) > rank(planned.digest, planned.relative):
                    plan.unverified.append((planned.relative, "Duplicate run identity"))
                    del plan.bundles[manifest.run_id]
                else:
                    plan.unverified.append((relative, "Duplicate run identity"))
                    continue
            bundle = _BundlePlan(manifest, document, digest, relative)
            try:
                (
                    bundle.run_row,
                    bundle.metrics,
                    bundle.artifacts,
                    bundle.experiment_values,
                    bundle.candidate,
                ) = self._declare_bundle(manifest, document, digest, relative)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                sqlite3.Error,
            ) as exc:
                bundle.rejected = str(exc)
            else:
                try:
                    bundle.relationships = [
                        self._relationship_row(relation, scope)
                        for relation, scope in self._manifest_relationships(manifest)
                    ]
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    bundle.rejected = f"Unresolved manifest relationship: {exc}"
            plan.bundles[manifest.run_id] = bundle

    @staticmethod
    def _is_recorded_digest(recorded, digest):
        """Whether ``digest`` is the manifest digest a recorded COMPLETED row carries for its
        run — the identity a copy must match to be the intact twin."""
        return bool(
            recorded
            and recorded["status"] in COMPLETED_STATUSES
            and recorded["manifest_sha256"] == digest
        )

    @staticmethod
    def _declare_bundle(manifest, document, digest, artifact_dir):
        protocol = manifest.protocol
        stats = document["metrics"]
        run_row = dict(
            run_id=manifest.run_id,
            label=manifest.label,
            role=manifest.role,
            status=manifest.status,
            reportability=manifest.reportability["status"],
            reportability_reasons_json=_json(manifest.reportability["reasons"]),
            experiment_id=manifest.experiment_id,
            candidate_id=manifest.candidate_id,
            protocol_fingerprint=manifest.protocol_fingerprint,
            source=manifest.source,
            provenance_manifest_id=protocol["provenance_id"],
            provenance_manifest_sha256=protocol.get("provenance_manifest_sha256"),
            requested_start=protocol["requested_start"],
            requested_end=protocol["requested_end"],
            actual_start=protocol["actual_start"],
            actual_end=protocol["actual_end"],
            git_commit=protocol["git"].get("commit"),
            tracked_diff_sha256=protocol["git"].get("tracked_diff_sha256"),
            untracked_manifest_sha256=protocol["git"].get("untracked_manifest_sha256"),
            started_at=manifest.started_at,
            completed_at=manifest.completed_at,
            failure_reason=manifest.failure_reason,
            artifact_dir=artifact_dir,
            manifest_sha256=digest,
            manifest_json=_json(manifest.to_dict()),
            candidate_params_json=_json(manifest.candidate_parameters),
            coverage_json=_json(manifest.coverage),
        )
        run_row = _run_row(**run_row)
        metrics = (
            manifest.run_id,
            manifest.metric_estimator_version,
            _json(document),
            *(stats.get(key) for key in _METRICS_COLUMNS),
            manifest.coverage.get("date_coverage_pct"),
        )
        artifacts = [
            (
                manifest.run_id,
                artifact.kind,
                f"{artifact_dir}/{artifact.rel_path}",
                artifact.size_bytes,
                artifact.sha256,
            )
            for artifact in manifest.artifacts
        ]
        experiment_values = candidate = None
        if manifest.experiment_id:
            experiment = dict(manifest.experiment or {})
            experiment.setdefault("candidate_fields", manifest.candidate_fields)
            experiment_values = _declared_experiment_columns(experiment)
            candidate = (
                manifest.candidate_id,
                _declared_candidate_row(manifest, document),
            )
        return run_row, metrics, artifacts, experiment_values, candidate

    def _scratch(self) -> sqlite3.Connection:
        db = sqlite3.connect(":memory:", isolation_level=None)
        db.row_factory = sqlite3.Row
        for sql in _SCHEMA:
            db.execute(sql)
        return db

    def _rehearse(self, plan):
        while True:
            assert plan.model is not None, "the planner always ends with a model"
            owners = self._row_owners(plan)
            with closing(self._scratch()) as db:
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("SAVEPOINT rehearsal")
                failure = culprit = None
                for owner_key, sql, params in self._plan_statements(plan, owners):
                    try:
                        db.execute(sql, params)
                    except Exception as exc:
                        culprit = self._offender(plan, db, owner_key, sql, exc)
                        failure = (owner_key, exc)
                        break
                db.execute("ROLLBACK TO rehearsal")
                db.execute("RELEASE rehearsal")
            if failure is None:
                return
            owner_key, exc = failure
            reason = str(exc)
            owner = culprit if culprit is not None else owners.get(owner_key)
            if owner is None:
                raise CatalogError(f"Rebuild plan cannot be stored: {reason}")
            owner.rejected = reason
            logger.warning(
                "Rejecting %s: %s", getattr(owner, "relative", owner), reason
            )
            self._judge(plan)
            self._materialize(plan)

    def _offender(self, plan, db, owner_key, sql, exc):
        if owner_key[0] != "experiment":
            return None
        experiment_id = owner_key[1]
        suppliers = plan.model.experiments.get(experiment_id, [])
        if len(suppliers) < 2:
            return None
        overlay = next(
            (item for item in suppliers if isinstance(item, _SidecarPlan)), None
        )
        for supplier in suppliers:
            bundles = [
                item
                for item in suppliers
                if isinstance(item, _BundlePlan) and item is not supplier
            ]
            declared = [
                (item.manifest.run_id, item.experiment_values) for item in bundles
            ]
            surviving_overlay = (
                overlay if overlay is not None and overlay is not supplier else None
            )
            row = _experiment_row(
                experiment_id,
                declared,
                surviving_overlay.experiment_values if surviving_overlay else None,
            )
            try:
                db.execute(sql, (experiment_id, *row.values(), *row.values()))
            except Exception:
                continue
            return supplier
        return None

    @staticmethod
    def _row_owners(plan):
        owners = {}
        for bundle in plan.bundles.values():
            if bundle.rejected is None:
                owners[("run", bundle.manifest.run_id)] = bundle
        for kind, table in (
            ("experiment", plan.model.experiments),
            ("candidate", plan.model.candidates),
        ):
            for key, suppliers in table.items():
                owner = next(
                    (item for item in suppliers if isinstance(item, _BundlePlan)),
                    next(
                        (item for item in suppliers if isinstance(item, _SidecarPlan)),
                        None,
                    ),
                )
                if owner is not None:
                    owners[(kind, *(key if isinstance(key, tuple) else (key,)))] = owner
        return owners

    def _plan_statements(self, plan, owners=None):
        if owners is None:
            owners = self._row_owners(plan)
        for experiment_id, row in plan.experiments.items():
            columns = list(row)
            yield (
                ("experiment", experiment_id),
                f"INSERT INTO experiments (experiment_id, {', '.join(columns)}) VALUES ({', '.join('?' for _ in range(1 + len(columns)))})"
                f" ON CONFLICT(experiment_id) DO UPDATE SET {_bind(columns)}",
                (experiment_id, *row.values(), *row.values()),
            )
        candidate_sql = f"INSERT INTO candidates ({', '.join(_CANDIDATE_COLUMNS)}) VALUES ({', '.join('?' for _ in _CANDIDATE_COLUMNS)})"
        for key in sorted(plan.candidates):
            row = plan.candidates[key]
            yield (
                ("candidate", *key),
                candidate_sql,
                tuple(row[column] for column in _CANDIDATE_COLUMNS),
            )
        run_columns = list(next(iter(plan.runs.values()))) if plan.runs else []
        run_sql = (
            f"INSERT INTO runs ({', '.join(run_columns)}) VALUES ({', '.join('?' for _ in run_columns)})"
            if run_columns
            else None
        )

        for run_id in sorted(plan.runs, key=lambda rid: ("run", rid) in owners):
            if run_sql:
                yield (
                    ("run", run_id),
                    run_sql,
                    tuple(plan.runs[run_id][column] for column in run_columns),
                )
        for run_id, binding in plan.metrics.items():
            yield (
                ("run", run_id),
                (
                    "INSERT INTO metrics (run_id,estimator_version,doc_json,total_trades,total_pnl,profit_factor,psr,"
                    "max_drawdown_pct,win_rate,raw_sharpe,date_coverage_pct) VALUES (?,?,?,?,?,?,?,?,?,?,?)"
                ),
                binding,
            )
        for row in plan.artifacts:
            yield ("run", row[0]), "INSERT INTO artifacts VALUES (?,?,?,?,?)", row
        for row in sorted(plan.relationships):
            yield (
                ("relationship", *row),
                "INSERT OR IGNORE INTO relationships VALUES (?,?,?,?,?,?,?)",
                row,
            )

    def _apply_plan(self, db, plan):
        for table in ("relationships", "runs", "candidates", "experiments"):
            db.execute(f"DELETE FROM {table}")
        for _, sql, params in self._plan_statements(plan):
            db.execute(sql, params)
        violations = db.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise CatalogError(
                f"Rebuild plan violated foreign keys while writing: {violations[:3]}"
            )

    def _plan_sidecars(self, plan):
        snapshots, plan.invalid_sidecars = self._experiment_snapshots()
        with closing(self._scratch()) as db:
            for snapshot in snapshots:
                identifier = snapshot["experiment"]["experiment_id"]
                plan.known_experiments.add(identifier)
                plan.known_candidates.update(
                    (identifier, candidate_id)
                    for candidate_id in snapshot["candidates"]
                )
                sidecar = _SidecarPlan(
                    relative=f"experiments/{identifier}/experiment.json",
                    experiment_id=identifier,
                    experiment_values={},
                    candidates={},
                    relationships=[],
                )
                try:
                    (
                        sidecar.experiment_values,
                        sidecar.candidates,
                        sidecar.relationships,
                    ) = self._probe_snapshot(db, snapshot)
                except Exception as exc:
                    sidecar.rejected = str(exc)
                    logger.warning(
                        "Ignoring experiment snapshot that could not be restored %s: %s",
                        sidecar.relative,
                        exc,
                    )
                plan.sidecars.append(sidecar)

    def _probe_snapshot(self, db, snapshot):
        """Restore ``snapshot`` on the scratch inside a savepoint and read back what it wrote."""
        identifier = snapshot["experiment"]["experiment_id"]
        db.execute("SAVEPOINT probe")
        try:
            _, added, _ = self._restore_experiment_snapshot(
                db, snapshot, recover=True, final_runs=_EveryRun()
            )
            return (
                _experiment_values(identifier, snapshot["experiment"]),
                {
                    row["candidate_id"]: dict(row)
                    for row in db.execute("SELECT * FROM candidates")
                },
                list(added),
            )
        finally:
            db.execute("ROLLBACK TO probe")
            db.execute("RELEASE probe")

    _CANDIDATE_CONFLICT = "Candidate identity conflict: "

    @staticmethod
    def _identity_params(parameters, candidate_fields):
        return _json(
            parameters
            if candidate_fields is None
            else candidate_config(parameters, candidate_fields)
        )

    @staticmethod
    def _sidecar_identity_params(experiment_values, params):
        declared = experiment_values.get("candidate_fields_json")
        return ResultsCatalog._identity_params(
            params, strict_json(declared) if declared else None
        )

    @classmethod
    def _candidate_conflict(cls, declared_params, candidate_id, params_json):
        """The ONE comparison: whether a declaration of ``params_json`` (an ``_identity_params``
        value) for ``candidate_id`` conflicts with the verified declarations already made for
        that identity. Returns the rejection reason or None. ``declared_params`` is the set of
        identity params every verified manifest declaring the identity carries (surviving,
        quarantined or indexed); empty when none did."""
        if declared_params and declared_params != {params_json}:
            return f"{cls._CANDIDATE_CONFLICT}{candidate_id}"
        return None

    @staticmethod
    def _resolve_identity_conflicts(plan):
        """Apply the ONE conflict rule over the whole tree, before the fixed point: a conflict is
        a property of the declarations, not of which sources survive. Every bundle — including
        one already rejected for another reason, and one sitting in quarantine — contributes its
        verified params to ``plan.declared_params``; each surviving bundle and each sidecar is
        then judged against that complete set.

        Run identities are immutable: a bundle whose run_id already carries a COMPLETED row with
        a DIFFERENT manifest digest is never allowed to supersede it. That judgment is made in
        ``_bundle_defect`` (only when the copy is otherwise sound), so it participates in the same
        fixed point as every other rejection; ``_digest_conflict_runs`` then keeps the recorded
        row. Only a FAILED/ABORTED receipt row of the same run yields to a restored bundle."""
        for bundle in sorted(
            plan.bundles.values(), key=lambda item: item.manifest.run_id
        ):
            if bundle.candidate is None:
                continue
            candidate_id, row = bundle.candidate
            key = (bundle.experiment_id, candidate_id)
            if bundle.rejected is None:
                bundle.rejected = ResultsCatalog._candidate_conflict(
                    plan.declared_params.get(key),
                    candidate_id,
                    ResultsCatalog._identity_params(
                        bundle.manifest.candidate_parameters,
                        bundle.manifest.candidate_fields,
                    ),
                )
        for sidecar in plan.sidecars:
            if sidecar.rejected is not None:
                continue
            for candidate_id, row in sorted(sidecar.candidates.items()):
                key = (sidecar.experiment_id, candidate_id)
                reason = ResultsCatalog._candidate_conflict(
                    plan.declared_params.get(key),
                    candidate_id,
                    ResultsCatalog._sidecar_identity_params(
                        sidecar.experiment_values, strict_json(row["params_json"])
                    ),
                )
                if reason:
                    sidecar.rejected = reason
                    logger.warning(
                        "Ignoring experiment snapshot %s: %s", sidecar.relative, reason
                    )
                    break

    def _judge(self, plan):
        """The fixed point: every surviving source must resolve against the final model.

        Each pass judges every surviving bundle and accepted sidecar against the SAME model
        (the suppliers that survive this pass) and rejects the defective ones together. A
        rejection only withdraws evidence, so it can only cause further rejections — the loop
        terminates, and because no pass ever un-rejects, the outcome cannot depend on the order
        sources are examined in.
        """
        while True:
            model = self._model(plan)
            rejections = [
                (bundle, reason)
                for bundle in model.surviving
                if (reason := self._bundle_defect(bundle, model))
            ]
            rejections += [
                (sidecar, reason)
                for sidecar in model.accepted
                if (reason := self._sidecar_defect(sidecar, model))
            ]
            if not rejections:
                plan.model = model
                return
            for source, reason in rejections:
                source.rejected = reason
                if isinstance(source, _SidecarPlan):
                    logger.warning(
                        "Ignoring experiment snapshot %s: %s", source.relative, reason
                    )

    def _model(self, plan) -> _Model:
        """The surviving sources, everything they supply, and the final runs table they imply."""
        surviving = sorted(
            (bundle for bundle in plan.bundles.values() if bundle.rejected is None),
            key=lambda bundle: bundle.manifest.run_id,
        )
        accepted = [sidecar for sidecar in plan.sidecars if sidecar.rejected is None]
        runs, stale_aborted = self._runs_table(plan, surviving)
        experiments, candidates = {}, {}
        for bundle in surviving:
            if bundle.experiment_values is not None:
                experiments.setdefault(bundle.experiment_id, []).append(bundle)
            if bundle.candidate is not None:
                candidates.setdefault(
                    (bundle.experiment_id, bundle.candidate[0]), []
                ).append(bundle)
        for sidecar in accepted:
            experiments.setdefault(sidecar.experiment_id, []).append(sidecar)
            for candidate_id in sidecar.candidates:
                candidates.setdefault((sidecar.experiment_id, candidate_id), []).append(
                    sidecar
                )
        return _Model(
            surviving,
            accepted,
            runs,
            experiments,
            candidates,
            plan.known_experiments,
            plan.known_candidates,
            stale_aborted,
            plan.existing,
        )

    def _digest_conflict_runs(self, plan, rows):
        """run_ids whose COMPLETED row must be kept although no surviving bundle supplies it:
        the tree holds a copy of that run under a DIFFERENT manifest digest and that copy is
        otherwise sound — it would have been INDEXED, silently replacing the recorded identity,
        had it not been quarantined for the conflict. A copy rejected for any OTHER defect takes
        the ordinary receipt route (the recorded row is not preserved for a defective bundle).

        Evidence is the same on rebuild #1 (this rebuild's quarantine) and on replay (a receipt
        already on disk): the receipt's manifest is read and its digest compared."""
        preserved = set()
        for bundle in plan.bundles.values():
            if bundle.digest_conflict:
                preserved.add(bundle.manifest.run_id)
        for receipt, bundle_dir in plan.receipts:
            run_id = Path(receipt.get("relative", bundle_dir)).name
            existing = plan.existing.get(run_id)
            if (
                run_id in rows
                or run_id in preserved
                or existing is None
                or existing["status"] not in COMPLETED_STATUSES
                or existing["manifest_sha256"] is None
            ):
                continue
            if "Manifest digest conflicts" not in receipt.get("failure_reason", ""):
                continue
            try:
                payload = anchored_path(
                    self.relative_path(bundle_dir), MANIFEST_NAME
                ).read_bytes()
                if (
                    RunManifest.from_json(payload).run_id == run_id
                    and sha256(payload) != existing["manifest_sha256"]
                ):
                    preserved.add(run_id)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
        return preserved

    def _runs_table(self, plan, surviving):
        rows = {bundle.manifest.run_id: dict(bundle.run_row) for bundle in surviving}
        preserved = self._digest_conflict_runs(plan, rows)
        for run_id in preserved:
            rows[run_id] = dict(plan.existing[run_id])

        entries = {}
        for receipt in [receipt for receipt, _ in plan.receipts] + [
            {"relative": relative, "failure_reason": reason}
            for relative, reason in plan.quarantine
        ]:
            entries.setdefault(receipt["relative"], receipt)
        for relative in sorted(entries):
            receipt = entries[relative]
            name = self._receipt_name(receipt["relative"], rows.keys(), plan.existing)
            existing = plan.existing.get(name)
            if existing is not None and existing["status"] in {"FAILED", "ABORTED"}:
                rows[name] = dict(existing)
            else:
                rows[name] = self._receipt_row(name, receipt["failure_reason"])
        stale = 0
        for run_id, existing in plan.existing.items():
            if run_id in rows:
                continue
            if existing["status"] == "RUNNING":
                stale += 1
                rows[run_id] = dict(
                    existing,
                    status="ABORTED",
                    reportability="FAILED",
                    reportability_reasons_json=_json([_ABORTED_REASON]),
                    failure_reason=_ABORTED_REASON,
                    completed_at=_now(),
                )
            elif existing["status"] in COMPLETED_STATUSES and (
                existing["artifact_dir"] is None
                or not (
                    self.relative_path(existing["artifact_dir"]) / MANIFEST_NAME
                ).is_file()
            ):
                rows[run_id] = self._receipt_row(run_id, _MISSING_BUNDLE_REASON)
            else:
                rows[run_id] = dict(existing)
        return rows, stale

    @staticmethod
    def _endpoint_state(kind, identifier, scope, model, *, bundle):
        if kind == "run":
            if identifier in model.final_runs:
                return "written"
            return "skipped" if not bundle or identifier in model.runs else "unresolved"
        if kind == "experiment":
            if identifier in model.experiments:
                return "written"
            return (
                "skipped"
                if bundle and identifier in model.known_experiments
                else "unresolved"
            )
        if (scope, identifier) in model.candidates:
            return "written"
        return (
            "skipped"
            if bundle and (scope, identifier) in model.known_candidates
            else "unresolved"
        )

    def _bundle_defect(self, bundle, model):
        """Why ``bundle`` cannot be indexed, or None: its selection names no final candidate, a
        relationship endpoint is unresolved, or — judged LAST, so it only fires for an otherwise
        sound copy — its manifest digest differs from the COMPLETED row already recorded for its
        run id (a divergent copy never supersedes a recorded identity; a twin that DOES
        carry the recorded digest was preferred over it at duplicate resolution)."""
        selected = (bundle.manifest.experiment or {}).get("selected_candidate_id")
        if (
            selected is not None
            and (bundle.experiment_id, selected) not in model.candidates
        ):
            return f"Experiment {bundle.experiment_id} selects undefined candidate {selected}"
        unresolved = []
        for row in bundle.relationships:
            for kind, identifier, scope in _endpoints(row):
                if (
                    self._endpoint_state(kind, identifier, scope, model, bundle=True)
                    == "unresolved"
                ):
                    unresolved.append(f"{row[0]}: {kind} {identifier}")
        if unresolved:
            return f"Unresolved manifest relationship: {'; '.join(unresolved)}"
        existing = model.existing.get(bundle.manifest.run_id)
        if (
            existing is not None
            and existing["status"] in COMPLETED_STATUSES
            and existing["manifest_sha256"] not in {None, bundle.digest}
        ):
            bundle.digest_conflict = True
            return (
                f"Manifest digest conflicts with the recorded run {bundle.manifest.run_id}: "
                f"indexed {existing['manifest_sha256'][:16]}, bundle {bundle.digest[:16]}"
            )
        return None

    def _sidecar_defect(self, sidecar, model):
        """Why ``sidecar`` cannot be accepted, or None: judged against the FINAL evidence — its
        selection and every non-run relationship endpoint must resolve to a surviving source."""
        unresolved = []
        selected = sidecar.experiment_values.get("selected_candidate_id")
        if (
            selected is not None
            and (sidecar.experiment_id, selected) not in model.candidates
        ):
            unresolved.append(f"selected candidate {selected}")
        for relation, scope in sidecar.relationships:
            for relation_row in (self._relationship_row(relation, scope),):
                for kind, identifier, candidate_scope in _endpoints(relation_row):
                    if (
                        self._endpoint_state(
                            kind, identifier, candidate_scope, model, bundle=False
                        )
                        == "unresolved"
                    ):
                        unresolved.append(
                            f"{relation.relation_type}: {kind} {identifier}"
                        )
        if unresolved:
            return f"references missing evidence: {'; '.join(unresolved)}"
        return None

    def _materialize(self, plan):
        """The exact final rows: experiments, candidates, relationships (supplier precedence),
        the runs table with dangling links cleared, and the per-bundle payloads.

        Idempotent over the model: the collections are rebuilt from ``plan.model`` on every call,
        so re-settling the model (a rehearsal rejection) never leaves a withdrawn supplier's row
        behind. ``plan.runs`` is the model's own table, replaced wholesale.
        """
        model = plan.model
        plan.runs = model.runs
        plan.stale_aborted = model.stale_aborted
        plan.experiments, plan.candidates = {}, {}
        plan.metrics, plan.artifacts, plan.relationships = {}, [], set()
        for experiment_id, suppliers in model.experiments.items():
            declarations = [
                (item.manifest.run_id, item.experiment_values)
                for item in suppliers
                if isinstance(item, _BundlePlan)
            ]
            overlay = next(
                (
                    item.experiment_values
                    for item in suppliers
                    if isinstance(item, _SidecarPlan)
                ),
                None,
            )
            plan.experiments[experiment_id] = _experiment_row(
                experiment_id, declarations, overlay
            )
        for key, suppliers in model.candidates.items():
            experiment_id, candidate_id = key
            bundle = next(
                (item for item in suppliers if isinstance(item, _BundlePlan)), None
            )
            sidecar = next(
                (item for item in suppliers if isinstance(item, _SidecarPlan)), None
            )
            row = (
                dict(
                    bundle.candidate[1],
                    experiment_id=experiment_id,
                    candidate_id=candidate_id,
                )
                if bundle
                else None
            )
            if sidecar is not None:
                declared = dict(sidecar.candidates[candidate_id])

                if (
                    declared.get("run_id") is not None
                    and declared["run_id"] not in model.final_runs
                ):
                    declared["run_id"] = None

                if row is None or declared.get("status") in _TERMINAL_CANDIDATES:
                    row = declared
                else:
                    row.update(
                        selection_metric=declared.get("selection_metric"),
                        selection_lineage_json=declared.get("selection_lineage_json"),
                    )
            plan.candidates[key] = row
        for bundle in model.surviving:
            plan.metrics[bundle.manifest.run_id] = bundle.metrics
            plan.artifacts.extend(bundle.artifacts)
        for run_id, row in plan.runs.items():
            if (
                row["experiment_id"] is not None
                and (row["experiment_id"], row["candidate_id"]) not in plan.candidates
            ):
                row["experiment_id"] = row["candidate_id"] = None
            if row["status"] in COMPLETED_STATUSES and run_id not in model.final_runs:
                kept = self._read("SELECT * FROM metrics WHERE run_id=?", (run_id,))
                if kept:
                    plan.metrics[run_id] = tuple(kept[0].values())
                plan.artifacts.extend(
                    (
                        item["run_id"],
                        item["kind"],
                        item["rel_path"],
                        item["size_bytes"],
                        item["sha256"],
                    )
                    for item in self._read(
                        "SELECT * FROM artifacts WHERE run_id=?", (run_id,)
                    )
                )
        plan.relationships = set()
        for bundle in model.surviving:
            for row in bundle.relationships:
                if all(
                    self._endpoint_state(kind, identifier, scope, model, bundle=True)
                    == "written"
                    for kind, identifier, scope in _endpoints(row)
                ):
                    plan.relationships.add(row)
        for sidecar in model.accepted:
            for relation, scope in sidecar.relationships:
                row = self._relationship_row(relation, scope)
                if all(
                    self._endpoint_state(
                        kind, identifier, candidate_scope, model, bundle=False
                    )
                    == "written"
                    for kind, identifier, candidate_scope in _endpoints(row)
                ):
                    plan.relationships.add(row)

    def _apply_quarantine(self, plan):
        return [
            self._quarantine(relative, reason) for relative, reason in plan.quarantine
        ]

    def rebuild_from_artifacts(self) -> dict:
        """Reconcile valid bundles, quarantine failures, and abort abandoned work."""
        with self.publication_lock(exclusive=True):
            return self._rebuild()

    def _rebuild(self) -> dict:
        plan = self._plan_rebuild()
        plan.check()
        self._rehearse(plan)
        model = plan.model
        assert model is not None, "the planner always ends with a model"
        plan.check()
        quarantined = self._apply_quarantine(plan)
        with self._transaction(recovering=True) as db:
            self._apply_plan(db, plan)
        for partition in self._partitions():
            for path in partition.glob(".*.tmp-*"):
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
        logger.info(
            "Rebuilt catalog from %d runs and %d experiments; %d bundles quarantined, %d snapshots rejected",
            len(model.surviving),
            len(plan.experiments),
            len(quarantined),
            len(plan.rejected_sidecars),
        )
        return dict(
            indexed_runs=len(model.surviving),
            indexed_experiments=len(plan.experiments),
            quarantined=quarantined,
            quarantined_experiments=plan.invalid_sidecars
            + [sidecar.relative for sidecar in plan.rejected_sidecars],
            stale_aborted=plan.stale_aborted,
        )

    @classmethod
    def rebuild_catalog(cls, results_root: Path | str) -> dict:
        """Explicitly recover a healthy or invalid catalog, preserving an invalid DB backup."""
        try:
            return cls(results_root).rebuild_from_artifacts()
        except InvalidCatalogError:
            catalog = cls.__new__(cls)
            catalog.root = Path(results_root).resolve()
            catalog.db_path = catalog.root / CATALOG_NAME
            with catalog.publication_lock(exclusive=True):
                try:
                    catalog._validate()
                except InvalidCatalogError:
                    backup = Path(mkdtemp(prefix=".invalid-catalog-", dir=catalog.root))
                    for suffix in ("-shm", "-wal", "-journal", ""):
                        path = catalog.root / (CATALOG_NAME + suffix)

                        if path.exists() or path.is_symlink():
                            path.rename(backup / path.name)
                    logger.warning("Invalid catalog preserved in %s", backup)
                    catalog._initialize()
                return catalog._rebuild()

    def index_run(self, manifest: RunManifest, artifact_dir: str) -> None:
        """Verify the published bundle and finalize a RUNNING row in one transaction."""
        published, metrics, digest = self._bundle(artifact_dir)
        if published != manifest:
            raise ValueError("Published manifest disagrees with the run being indexed")
        with self._transaction() as db:
            self._index_bundle(db, published, metrics, digest, artifact_dir)
            self._index_relationships(db, published)
            db.execute("UPDATE catalog_metadata SET updated_at=? WHERE id=1", (_now(),))

    def _live_model(self, db, manifest, candidate) -> _Model:
        experiments = {
            row[0]: [] for row in db.execute("SELECT experiment_id FROM experiments")
        }
        candidates = {
            (row[0], row[1]): []
            for row in db.execute("SELECT experiment_id, candidate_id FROM candidates")
        }
        if manifest.experiment_id:
            experiments.setdefault(manifest.experiment_id, [])
            if candidate is not None:
                candidates.setdefault((manifest.experiment_id, candidate[0]), [])
        return _Model(
            [],
            [],
            {},
            experiments,
            candidates,
            set(experiments),
            set(candidates),
            0,
            {},
        )

    def _lifecycle_snapshot(self, db, manifest, candidate) -> _SidecarPlan | None:
        experiment_id, run_id = manifest.experiment_id, manifest.run_id
        try:
            snapshot = self.load_experiment_snapshot(experiment_id)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.warning(
                "Ignoring unreadable experiment snapshot %s while indexing %s: %s",
                experiment_id,
                run_id,
                exc,
            )
            return None
        sidecar = _SidecarPlan(
            relative=f"experiments/{experiment_id}/experiment.json",
            experiment_id=experiment_id,
            experiment_values={},
            candidates={},
            relationships=[],
        )
        with closing(self._scratch()) as scratch:
            try:
                sidecar.experiment_values, sidecar.candidates, sidecar.relationships = (
                    self._probe_snapshot(scratch, snapshot)
                )
            except Exception as exc:
                logger.warning(
                    "Ignoring experiment snapshot that could not be restored %s: %s",
                    sidecar.relative,
                    exc,
                )
                return None
        own = (
            self._identity_params(
                manifest.candidate_parameters, manifest.candidate_fields
            )
            if candidate
            else None
        )
        reason = None
        for candidate_id, row in sorted(sidecar.candidates.items()):
            evidence = self._indexed_evidence(db, experiment_id, candidate_id)
            if candidate is not None and candidate[0] == candidate_id:
                evidence.add(own)
            reason = self._candidate_conflict(
                evidence or None,
                candidate_id,
                self._sidecar_identity_params(
                    sidecar.experiment_values, strict_json(row["params_json"])
                ),
            )
            if reason:
                break
        reason = reason or self._sidecar_defect(
            sidecar, self._live_model(db, manifest, candidate)
        )
        if reason:
            logger.warning(
                "Ignoring experiment snapshot %s while indexing %s: %s",
                sidecar.relative,
                run_id,
                reason,
            )
            return None
        return sidecar

    def _declare_indexed_experiment(self, db, manifest, values, lifecycle):
        experiment_id = manifest.experiment_id
        declarations = [(manifest.run_id, values)]
        for run_id, manifest_json in db.execute(
            "SELECT run_id, manifest_json FROM runs WHERE experiment_id=? AND status IN (?,?) AND run_id<>?",
            (experiment_id, *COMPLETED_STATUSES, manifest.run_id),
        ):
            prior = RunManifest.from_json(manifest_json)
            experiment = dict(prior.experiment or {})
            experiment.setdefault("candidate_fields", prior.candidate_fields)
            declarations.append((run_id, _declared_experiment_columns(experiment)))
        self._write_experiment_row(
            db,
            experiment_id,
            _experiment_row(
                experiment_id,
                declarations,
                lifecycle.experiment_values if lifecycle else None,
            ),
        )

    def _indexed_evidence(self, db, experiment_id, candidate_id):
        evidence = set()
        for (manifest_json,) in db.execute(
            "SELECT manifest_json FROM runs WHERE experiment_id=? AND candidate_id=? AND status IN (?,?)",
            (experiment_id, candidate_id, *COMPLETED_STATUSES),
        ):
            prior = RunManifest.from_json(manifest_json)
            evidence.add(
                self._identity_params(
                    prior.candidate_parameters, prior.candidate_fields
                )
            )
        return evidence

    def _declare_indexed_candidate(self, db, manifest, candidate, lifecycle):
        candidate_id, declared = candidate
        identity = self._identity_params(
            manifest.candidate_parameters, manifest.candidate_fields
        )
        if lifecycle is not None:
            recorded = lifecycle.candidates.get(candidate_id)
            if recorded:
                if (
                    recorded.get("status") in _TERMINAL_CANDIDATES
                    and self._sidecar_identity_params(
                        lifecycle.experiment_values,
                        strict_json(recorded["params_json"]),
                    )
                    == identity
                ):
                    return
        conflict = self._candidate_conflict(
            self._indexed_evidence(db, manifest.experiment_id, candidate_id) or None,
            candidate_id,
            identity,
        )
        if conflict:
            raise ValueError(conflict)
        db.execute(
            """INSERT INTO candidates(experiment_id,candidate_id,params_json,status,reason,run_id,
                   raw_sharpe,trade_returns_json,estimator_version,artifact_sha256,metrics_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(experiment_id,candidate_id) DO UPDATE SET
                   params_json=excluded.params_json,
                   status=CASE WHEN candidates.run_id IS NULL AND candidates.status IN ('PENDING','RUNNING') THEN excluded.status
                               WHEN candidates.run_id IS NULL THEN candidates.status
                               ELSE excluded.status END,
                   reason=CASE WHEN candidates.run_id IS NULL THEN COALESCE(candidates.reason,excluded.reason)
                               ELSE excluded.reason END,
                   run_id=excluded.run_id,raw_sharpe=excluded.raw_sharpe,
                   trade_returns_json=excluded.trade_returns_json,estimator_version=excluded.estimator_version,
                   artifact_sha256=excluded.artifact_sha256,metrics_json=excluded.metrics_json
               WHERE candidates.run_id IS NULL OR candidates.run_id > excluded.run_id""",
            (
                manifest.experiment_id,
                candidate_id,
                declared["params_json"],
                declared["status"],
                declared["reason"],
                declared["run_id"],
                declared["raw_sharpe"],
                declared["trade_returns_json"],
                declared["estimator_version"],
                declared["artifact_sha256"],
                declared["metrics_json"],
            ),
        )

    def _selection_defect(self, db, manifest, candidate, lifecycle):
        selected = (manifest.experiment or {}).get("selected_candidate_id")
        if selected is None:
            return None
        if candidate is not None and candidate[0] == selected:
            return None

        if db.execute(
            "SELECT 1 FROM candidates c JOIN runs r USING (run_id) WHERE c.experiment_id=? AND c.candidate_id=?"
            " AND r.status IN (?,?)",
            (manifest.experiment_id, selected, *COMPLETED_STATUSES),
        ).fetchone():
            return None
        if lifecycle is not None and selected in lifecycle.candidates:
            return None
        return f"Experiment {manifest.experiment_id} selects undefined candidate {selected}"

    def _index_bundle(self, db, manifest, document, digest, artifact_dir):
        old = db.execute(
            "SELECT status,manifest_sha256 FROM runs WHERE run_id=?", (manifest.run_id,)
        ).fetchone()
        if old is None:
            raise ValueError(f"Run is not registered: {manifest.run_id}")
        if old["status"] != "RUNNING":
            raise ValueError(
                f"Illegal run transition or artifact identity conflict: {manifest.run_id}"
            )
        run_row, metrics, artifacts, experiment_values, candidate = (
            self._declare_bundle(manifest, document, digest, artifact_dir)
        )
        if experiment_values is not None:
            lifecycle = self._lifecycle_snapshot(db, manifest, candidate)
            defect = self._selection_defect(db, manifest, candidate, lifecycle)
            if defect:
                raise ValueError(defect)
            self._declare_indexed_experiment(db, manifest, experiment_values, lifecycle)
            self._declare_indexed_candidate(db, manifest, candidate, lifecycle)
        db.execute(
            f"UPDATE runs SET {_bind([column for column in run_row if column != 'run_id'])} WHERE run_id=?",
            (
                *(run_row[column] for column in run_row if column != "run_id"),
                manifest.run_id,
            ),
        )
        db.execute(
            """INSERT INTO metrics (run_id,estimator_version,doc_json,total_trades,total_pnl,profit_factor,psr,
               max_drawdown_pct,win_rate,raw_sharpe,date_coverage_pct) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            metrics,
        )
        db.executemany("INSERT INTO artifacts VALUES (?,?,?,?,?)", artifacts)

    def _manifest_relationships(self, manifest):
        experiment = manifest.experiment_id
        items = []
        if experiment:
            items.append(
                (
                    Relationship(
                        "candidate_belongs_to_experiment",
                        "experiment",
                        experiment,
                        "candidate",
                        manifest.candidate_id,
                    ),
                    experiment,
                )
            )
            items.append(
                (
                    Relationship(
                        "run_executes_candidate",
                        "candidate",
                        manifest.candidate_id,
                        "run",
                        manifest.run_id,
                    ),
                    experiment,
                )
            )
        items.extend((relation, experiment) for relation in manifest.relationships)
        return items

    def _index_relationships(self, db, manifest):
        for relation, scope in self._manifest_relationships(manifest):
            self._add_relationship(db, relation, scope)

    def _bundle(self, relative: str) -> tuple[RunManifest, dict, str]:
        bundle = self.relative_path(relative)
        parts = validate_relative_path(relative).split("/")
        if len(parts) != 3 or parts[0] != "artifacts":
            raise ValueError("A run bundle must be under artifacts/YYYY-MM-DD/<run_id>")
        validate_date(parts[1])
        raw = anchored_path(bundle, MANIFEST_NAME).read_bytes()
        manifest = RunManifest.from_json(raw)
        if parts[2] != manifest.run_id:
            raise ValueError("Manifest run ID disagrees with its artifact directory")
        integrity = verify_artifacts(bundle, manifest)
        if integrity:
            raise ValueError("; ".join(integrity))
        doc = load_metrics(bundle / "metrics.json")
        if (
            doc["run_id"],
            doc["reportability"],
            doc["schema_version"],
            doc["estimator_version"],
            doc.get("coverage"),
        ) != (
            manifest.run_id,
            manifest.reportability,
            manifest.metric_schema_version,
            manifest.metric_estimator_version,
            manifest.coverage,
        ):
            raise ValueError("Metrics and manifest disagree")
        return manifest, doc, sha256(raw)
