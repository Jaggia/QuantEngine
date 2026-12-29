"""Versioned, immutable run receipts and artifact integrity helpers."""

import hashlib
import logging
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from .identity import (
    canonical_json,
    candidate_id,
    protocol_fingerprint,
    sha256,
    strict_json,
)

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
COMPLETED_STATUSES = ("COMPLETED", "COMPLETED_WITH_FAILURES")
IDENTITY_TYPES = {"run", "experiment", "candidate"}
CORE_ARTIFACTS = {"config.yaml", "metrics.json", "report.md"}
REQUIRED_RAW_FILES = {"backtest.csv", "equity_data.csv", "price_data.csv"}


def validate_relative_path(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).drive
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError(f"Expected a canonical relative path, got {value!r}")
    return value


def anchored_path(root: Path, relative: str) -> Path:
    """Reject symlinks at every component, even when they resolve under root."""
    validate_relative_path(relative)
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Symlink is forbidden in relative path: {relative}")
    return path


def validate_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", value
    ):
        raise ValueError(f"Invalid results identity: {value!r}")
    return value


def validate_sha256(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA256 value: {value!r}")


def validate_date(value: str) -> str:
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError(f"Expected YYYY-MM-DD date: {value!r}")
    return value


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("Manifest timestamps require a timezone")
    return parsed


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Artifact:
    kind: str
    rel_path: str
    size_bytes: int
    sha256: str

    def __post_init__(self):
        validate_relative_path(self.rel_path)
        validate_sha256(self.sha256)
        if (
            not isinstance(self.kind, str)
            or not self.kind
            or type(self.size_bytes) is not int
            or self.size_bytes < 0
        ):
            raise ValueError("Invalid artifact kind or size")

    @classmethod
    def from_file(
        cls, bundle: Path, rel_path: str, *, kind: str | None = None
    ) -> "Artifact":
        path = anchored_path(bundle, rel_path)
        if not path.is_file():
            raise ValueError(f"Expected regular artifact file: {rel_path}")
        return cls(kind or path.stem, rel_path, path.stat().st_size, file_sha256(path))


@dataclass(frozen=True)
class Relationship:
    relation_type: str
    parent_type: str
    parent_id: str
    child_type: str
    child_id: str
    parent_experiment_id: str | None = None
    child_experiment_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.relation_type, str) or not self.relation_type.strip():
            raise ValueError("Relationship type is required")
        for endpoint_type, endpoint_id, experiment in (
            (self.parent_type, self.parent_id, self.parent_experiment_id),
            (self.child_type, self.child_id, self.child_experiment_id),
        ):
            if endpoint_type not in IDENTITY_TYPES:
                raise ValueError(
                    f"Invalid relationship endpoint type: {endpoint_type!r}"
                )
            validate_id(endpoint_id)
            if experiment is not None:
                if endpoint_type != "candidate":
                    raise ValueError(
                        "Only candidate endpoints have an experiment scope"
                    )
                validate_id(experiment)


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    started_at: str
    completed_at: str
    status: str
    reportability: dict
    label: str
    experiment_id: str | None
    candidate_id: str
    candidate_parameters: dict
    candidate_fields: tuple[str, ...]
    protocol_fingerprint: str
    protocol: dict
    relationships: tuple[Relationship, ...]
    command: str
    arguments: dict
    config: dict
    config_sha256: str
    provenance: dict
    metric_schema_version: int
    metric_estimator_version: str
    coverage: dict
    engine_invariants_passed: bool
    ledger_restrictions: tuple[str, ...]
    warnings: tuple[str, ...]
    artifacts: tuple[Artifact, ...]
    metrics_sha256: str
    runtime: dict
    failure_reason: str | None = None
    experiment: dict | None = None
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def __post_init__(self):
        if (
            type(self.schema_version) is not int
            or self.schema_version != MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError(
                f"Unsupported manifest schema version: {self.schema_version!r}"
            )
        validate_id(self.run_id)
        if self.experiment_id is not None:
            validate_id(self.experiment_id)
        if (
            self.status not in COMPLETED_STATUSES
            or _timestamp(self.completed_at) < _timestamp(self.started_at)
            or not isinstance(self.command, str)
            or not self.command
            or not isinstance(self.label, str)
        ):
            raise ValueError(
                "Invalid manifest status, timestamps, label, or entry point"
            )
        for key in (
            "config",
            "arguments",
            "runtime",
            "coverage",
            "provenance",
            "reportability",
            "protocol",
            "candidate_parameters",
        ):
            if not isinstance(getattr(self, key), dict):
                raise ValueError(f"Invalid manifest object: {key}")
        for key in (
            "role",
            "source",
            "underlying",
            "trade_mode",
            "timeframe",
            "git",
            "execution",
            "economics",
            "benchmark",
            "provenance_id",
            "options_loader_source",
            "requested_start",
            "requested_end",
            "actual_start",
            "actual_end",
            "manifest_schema_version",
            "metric_schema_version",
            "metric_estimator_version",
        ):
            if key not in self.protocol:
                raise ValueError(f"Manifest protocol is missing {key}")
        for prefix in ("requested", "actual"):
            start, end = (
                self.protocol[f"{prefix}_{edge}"] for edge in ("start", "end")
            )
            if prefix == "actual" and start is None and end is None:
                continue
            if validate_date(start) > validate_date(end):
                raise ValueError(f"Reversed manifest {prefix} period")
        if self.config_sha256 != sha256(canonical_json(self.config)):
            raise ValueError("Effective config hash mismatch")
        if self.protocol_fingerprint != protocol_fingerprint(self.protocol):
            raise ValueError("Protocol fingerprint mismatch")
        if self.candidate_id != candidate_id(
            self.candidate_parameters, self.candidate_fields
        ):
            raise ValueError("Candidate identity mismatch")
        if self.experiment is not None and (
            not isinstance(self.experiment, dict)
            or self.experiment.get("experiment_id") != self.experiment_id
        ):
            raise ValueError("Experiment metadata identity mismatch")
        if (
            self.metric_schema_version != self.protocol["metric_schema_version"]
            or (
                self.metric_estimator_version
                != self.protocol["metric_estimator_version"]
            )
            or self.schema_version != self.protocol["manifest_schema_version"]
        ):
            raise ValueError("Manifest and protocol schema versions disagree")
        if self.provenance.get("manifest_sha256") != self.protocol.get(
            "provenance_manifest_sha256"
        ):
            raise ValueError("Manifest and protocol provenance hashes disagree")
        state = self.reportability.get("status")
        reasons = self.reportability.get("reasons")
        if (
            state
            not in {
                "REPORTABLE",
                "REPORTABLE_WITH_WARNINGS",
                "NOT_REPORTABLE",
                "FAILED",
            }
            or not isinstance(reasons, list)
            or not all(isinstance(reason, str) and reason for reason in reasons)
        ):
            raise ValueError("Invalid manifest reportability")
        if state in {"REPORTABLE", "REPORTABLE_WITH_WARNINGS"} and (
            not self.provenance.get("eligible")
            or not self.provenance.get("manifest_sha256")
        ):
            raise ValueError("Reportable run lacks eligible provenance")

        if state == "FAILED" and self.status not in {
            "COMPLETED_WITH_FAILURES",
            "FAILED",
            "ABORTED",
        }:
            raise ValueError("Manifest run status disagrees with reportability")
        if self.status == "COMPLETED" and "engine_invariants_failed" in reasons:
            raise ValueError("Manifest run status disagrees with reportability")

        if type(self.engine_invariants_passed) is not bool:
            raise ValueError("Manifest engine_invariants_passed must be a boolean")
        if (
            self.engine_invariants_passed is False
            and self.status != "COMPLETED_WITH_FAILURES"
        ):
            raise ValueError(
                "Manifest run status disagrees with failed engine invariants"
            )
        if self.failure_reason is not None and not isinstance(self.failure_reason, str):
            raise ValueError("Manifest failure reason must be a string")
        files = {artifact.rel_path: artifact for artifact in self.artifacts}
        if (
            len(files) != len(self.artifacts)
            or not CORE_ARTIFACTS <= files.keys()
            or MANIFEST_NAME in files
        ):
            raise ValueError("Invalid manifest artifact inventory")
        if (
            not REQUIRED_RAW_FILES <= files.keys()
            and "incomplete_artifact_set" not in reasons
        ):
            raise ValueError("Manifest is missing required raw artifacts")
        if files["metrics.json"].sha256 != self.metrics_sha256:
            raise ValueError("Metrics SHA256 disagrees with artifact inventory")

    @property
    def role(self) -> str:
        return self.protocol["role"]

    @property
    def source(self) -> str:
        return self.protocol["source"]

    def to_dict(self) -> dict:
        return strict_json(self.to_json())

    def to_json(self) -> bytes:
        return canonical_json(asdict(self))

    @classmethod
    def from_dict(cls, doc: dict) -> "RunManifest":
        if (
            not isinstance(doc, dict)
            or type(doc.get("schema_version")) is not int
            or doc["schema_version"] != MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError("Unsupported manifest schema version")
        values = dict(doc)
        try:
            values["artifacts"] = tuple(Artifact(**item) for item in doc["artifacts"])
            values["relationships"] = tuple(
                Relationship(**item) for item in doc["relationships"]
            )
            for key in ("candidate_fields", "ledger_restrictions", "warnings"):
                if not isinstance(doc[key], (tuple, list)) or not all(
                    isinstance(value, str) for value in doc[key]
                ):
                    raise ValueError(f"Invalid manifest field: {key}")
                values[key] = tuple(doc[key])
            return cls(**values)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Malformed run manifest: {exc}") from exc

    @classmethod
    def from_json(cls, payload: bytes | str) -> "RunManifest":
        return cls.from_dict(strict_json(payload))


def inventory_artifacts(bundle: Path) -> tuple[Artifact, ...]:
    """Inventory regular artifact files without traversing symlinks."""
    files = []
    for path in sorted(bundle.rglob("*")):
        relative = path.relative_to(bundle).as_posix()
        anchored_path(bundle, relative)
        if not path.is_dir() and relative != MANIFEST_NAME:
            files.append(Artifact.from_file(bundle, relative))
    return tuple(files)


def verify_artifacts(bundle: Path, manifest: RunManifest) -> list[str]:
    """Return exact inventory, size, and digest errors."""
    errors = []
    expected = {item.rel_path for item in manifest.artifacts}
    try:
        for path in sorted(bundle.rglob("*")):
            relative = path.relative_to(bundle).as_posix()
            if path.is_symlink() or (
                not path.is_dir() and relative not in expected | {MANIFEST_NAME}
            ):
                errors.append(f"{relative}: unexpected artifact")
        for artifact in manifest.artifacts:
            name = artifact.rel_path
            file = anchored_path(bundle, name)
            if not file.is_file():
                errors.append(f"{name}: missing regular file")
            elif file.stat().st_size != artifact.size_bytes:
                errors.append(f"{name}: size mismatch")
            elif file_sha256(file) != artifact.sha256:
                errors.append(f"{name}: hash mismatch")
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
    return errors
