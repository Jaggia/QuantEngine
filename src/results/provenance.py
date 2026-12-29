"""Load versioned data evidence and apply runtime reportability downgrades."""

import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath

from .identity import REPO_ROOT, canonical_json, sha256, strict_json

logger = logging.getLogger(__name__)

PROVENANCE_SCHEMA_VERSION = 1
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "config" / "provenance_manifests"
CACHE_MISS_LIMIT_PCT = 5.0
_SOURCE_ALIASES = {"databento": "db", "tradingview": "tv"}

_SOURCE_PATHS = {
    "databento": ("databento_equities_dir", "data/DataBento/equities/{symbol}/5min"),
    "alpaca": ("equities_dir", "data/Alpaca/equities/{symbol}/5min"),
    "tradingview": ("tv_equities_dir", "data/TV/equities/{symbol}/5min"),
}

_OPTIONS_PATHS = {
    "databento": ("options_dir", "data/options/{symbol}/1min"),
    "thetadata": ("thetadata_options_dir", "data/ThetaData/options/{symbol}/1min"),
    "thetadata_multidte": ("thetadata_multidte_dir", None),
    "nbbo_quotes": ("nbbo_quotes_dir", "data/ThetaData/quotes"),
}


@dataclass(frozen=True)
class ProvenanceManifest:
    document: dict
    manifest_sha256: str

    @property
    def provenance_id(self) -> str:
        return self.document["id"]

    @property
    def eligible(self) -> bool:
        return self.document["eligible"]

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(self.document["reasons"])

    def to_dict(self) -> dict:
        return {**self.document, "manifest_sha256": self.manifest_sha256}


@dataclass(frozen=True)
class ResolvedProvenance:
    manifest: ProvenanceManifest
    reasons: tuple[str, ...]

    dataset_paths: Mapping[str, str] | None = None

    @property
    def eligible(self) -> bool:
        return self.manifest.eligible and not self.reasons

    def to_dict(self) -> dict:
        return {
            **self.manifest.to_dict(),
            "eligible": self.eligible,
            "reasons": list(self.reasons),
            "manifest": self.manifest.document,
            "dataset_paths": None
            if self.dataset_paths is None
            else dict(self.dataset_paths),
        }


def load_provenance_manifest(
    provenance_id: str, *, manifests_dir: Path | None = None
) -> ProvenanceManifest:
    if not isinstance(provenance_id, str) or not re.fullmatch(
        r"[a-z0-9_]+", provenance_id
    ):
        raise ValueError(f"Unknown provenance ID: {provenance_id!r}")
    directory = Path(manifests_dir or DEFAULT_MANIFESTS_DIR).resolve()
    path = directory / f"{provenance_id}.json"
    if path.is_symlink():
        raise ValueError(f"Provenance manifest cannot be a symlink: {provenance_id}")
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Unknown provenance ID: {provenance_id!r}") from exc
    doc = strict_json(payload)
    if (
        not isinstance(doc, dict)
        or type(doc.get("schema_version")) is not int
        or doc["schema_version"] != 1
    ):
        raise ValueError("Unsupported provenance schema version")
    for key in ("source", "description"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise ValueError(f"Invalid provenance {key}")
    if doc.get("id") != provenance_id or type(doc.get("eligible")) is not bool:
        raise ValueError("Invalid provenance ID or eligibility")
    reasons = doc.get("reasons")
    if not isinstance(reasons, list) or not all(
        isinstance(x, str) and x for x in reasons
    ):
        raise ValueError("Invalid provenance reasons")
    if not doc["eligible"] and not reasons:
        raise ValueError("Ineligible provenance requires a reason")
    datasets = doc.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Provenance datasets are required")
    for dataset in datasets:
        validate_dataset(dataset)
    if "options_loader_source" not in doc or (
        doc["options_loader_source"] is not None
        and not isinstance(doc["options_loader_source"], str)
    ):
        raise ValueError("Invalid provenance options loader")
    minimum_datasets = {"equities"} | (
        {"options"} if doc["options_loader_source"] else set()
    )
    if {dataset["kind"] for dataset in datasets} != minimum_datasets or len(
        datasets
    ) != len(minimum_datasets):
        raise ValueError("Provenance datasets do not match the declared loaders")
    if "note" in doc and not isinstance(doc["note"], str):
        raise ValueError("Invalid provenance note")
    return ProvenanceManifest(doc, sha256(payload))


def validate_dataset(dataset: dict) -> None:
    keys = ("kind", "path", "loader", "fingerprint", "coverage", "audit_evidence")
    if not isinstance(dataset, dict) or not set(keys) <= dataset.keys():
        raise ValueError("Incomplete provenance dataset")
    path = dataset["path"]
    if (
        not isinstance(path, str)
        or not path
        or PurePosixPath(path).is_absolute()
        or ".." in PurePosixPath(path).parts
        or "\\" in path
    ):
        raise ValueError("Dataset requires a repository-relative path")
    if (
        dataset["kind"] not in {"equities", "options"}
        or not isinstance(dataset["loader"], str)
        or not dataset["loader"]
    ):
        raise ValueError("Invalid provenance dataset kind or loader")
    fingerprint = {key: value for key, value in dataset.items() if key != "fingerprint"}
    if dataset["fingerprint"] != sha256(canonical_json(fingerprint)):
        raise ValueError("Invalid provenance dataset fingerprint")
    coverage = dataset["coverage"]
    if (
        not isinstance(coverage, dict)
        or set(coverage) != {"start", "end", "basis"}
        or not coverage["basis"]
    ):
        raise ValueError("Invalid provenance coverage")
    start = (
        date.fromisoformat(coverage["start"]) if coverage["start"] is not None else None
    )
    end = date.fromisoformat(coverage["end"]) if coverage["end"] is not None else None
    if start and end and start > end:
        raise ValueError("Reversed provenance coverage")
    evidence = dataset["audit_evidence"]
    if (
        not isinstance(evidence, list)
        or not evidence
        or not all(
            isinstance(ref, str)
            and ref
            and not PurePosixPath(ref).is_absolute()
            and ".." not in PurePosixPath(ref).parts
            for ref in evidence
        )
    ):
        raise ValueError("Invalid provenance audit evidence")


def _relative_dataset_path(value) -> str | None:
    """Normalize a dataset directory to its repository-relative form, or None if it cannot be one.

    ``Path`` collapses ``.`` and duplicate slashes. Anything absolute, backslash-based,
    NUL-bearing, or containing ``..`` is refused rather than resolved: a runtime path can
    only downgrade reportability, and the manifest itself forbids ``..`` in declared paths.
    """
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        return None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        return None
    return path.as_posix()


def dataset_paths_for_config(
    data: Mapping, source: str, trade_mode: str
) -> dict[str, str]:
    """Map dataset kind to the repository-relative directory an effective ``data`` block reads.

    This is the single derivation shared by preflight and publication, so the publisher
    binds provenance to what the engine will actually load rather than to a label.
    """
    paths = {"equities": data[_SOURCE_PATHS[source][0]]}
    if trade_mode == "options":
        loader = data.get("options_loader_source")
        if loader in _OPTIONS_PATHS:
            paths["options"] = data[_OPTIONS_PATHS[loader][0]]
    return paths


def resolve_provenance(
    provenance_id: str | ProvenanceManifest,
    *,
    manifests_dir: Path | None = None,
    source: str | None = None,
    trade_mode: str | None = None,
    options_loader_source: str | None = None,
    manifest_sha256: str | None = None,
    date_coverage_pct: float | None = None,
    cache_miss_rate: float | None = None,
    actual_start: str | None = None,
    actual_end: str | None = None,
    dataset_fingerprints: Mapping[str, str] | None = None,
    dataset_paths: Mapping[str, str] | None = None,
) -> ResolvedProvenance:
    """Return a provenance snapshot. Runtime rates use percentages in [0, 100].

    ``dataset_paths`` maps dataset kind (``equities``/``options``) to the repository-relative
    directory the effective config actually reads. Each is compared with the manifest's
    declared path; a mismatch, an undeclared kind, or a missing kind is a downgrade reason.
    """
    manifest = (
        provenance_id
        if isinstance(provenance_id, ProvenanceManifest)
        else load_provenance_manifest(provenance_id, manifests_dir=manifests_dir)
    )
    doc = manifest.document
    reasons = list(manifest.reasons)
    if source is not None and _SOURCE_ALIASES.get(source, source) != doc["source"]:
        reasons.append("provenance_source_mismatch")
    if trade_mode is not None and (
        (trade_mode == "options") != bool(doc["options_loader_source"])
        or (doc["options_loader_source"] or None) != options_loader_source
    ):
        reasons.append("provenance_loader_mismatch")
    if manifest_sha256 is not None and manifest_sha256 != manifest.manifest_sha256:
        reasons.append("provenance_manifest_hash_mismatch")
    if dataset_fingerprints is not None and dict(dataset_fingerprints) != {
        dataset["kind"]: dataset["fingerprint"] for dataset in doc["datasets"]
    }:
        reasons.append("provenance_dataset_fingerprint_mismatch")
    if dataset_paths is not None:
        declared = {
            dataset["kind"]: _relative_dataset_path(dataset["path"])
            for dataset in doc["datasets"]
        }
        provided = dict(dataset_paths)
        mismatch = set(provided) != set(declared) or any(
            _relative_dataset_path(runtime) != declared.get(kind)
            for kind, runtime in provided.items()
        )
        if mismatch:
            reasons.append("provenance_path_mismatch")
    for value, name in (
        (date_coverage_pct, "date coverage"),
        (cache_miss_rate, "cache miss rate"),
    ):
        if value is not None and (
            type(value) not in {int, float}
            or not math.isfinite(value)
            or not 0 <= value <= 100
        ):
            raise ValueError(f"Invalid runtime {name} percentage")
    if date_coverage_pct is not None and date_coverage_pct < 100:
        reasons.append("insufficient_date_coverage")
    if cache_miss_rate is not None and cache_miss_rate >= CACHE_MISS_LIMIT_PCT:
        reasons.append("excessive_cache_misses")
    for dataset in doc["datasets"]:
        coverage = dataset["coverage"]
        if (
            actual_start and coverage["start"] and actual_start[:10] < coverage["start"]
        ) or (actual_end and coverage["end"] and actual_end[:10] > coverage["end"]):
            reasons.append("outside_provenance_coverage")
    return ResolvedProvenance(
        manifest,
        tuple(dict.fromkeys(reasons)),
        None if dataset_paths is None else dict(dataset_paths),
    )
