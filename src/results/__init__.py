import logging

from .identity import (
    GitState,
    candidate_id,
    canonical_json,
    experiment_id,
    get_git_state,
    protocol_fingerprint,
    run_id,
)
from .manifest import Artifact, Relationship, RunManifest
from .provenance import (
    ProvenanceManifest,
    ResolvedProvenance,
    load_provenance_manifest,
    resolve_provenance,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Artifact",
    "AtomicRunPublisher",
    "CatalogError",
    "CatalogIndexError",
    "EngineReceipt",
    "GitState",
    "ProvenanceManifest",
    "Relationship",
    "ResolvedProvenance",
    "ResultsCatalog",
    "RunManifest",
    "RunRequest",
    "backtest_metrics_v1",
    "candidate_id",
    "canonical_json",
    "experiment_id",
    "get_git_state",
    "load_provenance_manifest",
    "protocol_fingerprint",
    "resolve_provenance",
    "run_id",
]


def __getattr__(name):
    if name in {
        "AtomicRunPublisher",
        "CatalogIndexError",
        "EngineReceipt",
        "RunRequest",
    }:
        from . import artifacts

        return getattr(artifacts, name)
    if name in {"CatalogError", "ResultsCatalog"}:
        from . import catalog

        return getattr(catalog, name)
    if name == "backtest_metrics_v1":
        from .metrics_io import backtest_metrics_v1

        return backtest_metrics_v1
    raise AttributeError(name)
