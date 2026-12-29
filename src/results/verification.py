"""Verify indexed run bundles and replay their recorded metric estimator."""

import logging
import math
from pathlib import Path

import yaml

from .catalog import ResultsCatalog
from .identity import canonical_json, sha256, strict_json
from .manifest import (
    COMPLETED_STATUSES,
    MANIFEST_NAME,
    RunManifest,
    anchored_path,
    verify_artifacts,
)
from .metrics_io import ESTIMATOR_VERSION, backtest_metrics_v1, load_metrics

logger = logging.getLogger(__name__)

_ESTIMATORS = {ESTIMATOR_VERSION: backtest_metrics_v1}
_MISSING = object()


def _compare(stored, computed, path, drift):
    if isinstance(stored, dict) and isinstance(computed, dict):
        for key in sorted(stored.keys() | computed.keys()):
            _compare(
                stored.get(key, _MISSING),
                computed.get(key, _MISSING),
                f"{path}.{key}".strip("."),
                drift,
            )
    elif (
        isinstance(stored, list)
        and isinstance(computed, list)
        and len(stored) == len(computed)
    ):
        for index, (a, b) in enumerate(zip(stored, computed)):
            _compare(a, b, f"{path}[{index}]", drift)
    elif (
        type(stored) in {float, int}
        and type(computed) in {float, int}
        and (
            (type(stored) is float or type(computed) is float)
            and math.isclose(stored, computed, rel_tol=1e-12, abs_tol=1e-14)
        )
    ):
        return
    elif stored != computed or type(stored) is not type(computed):
        drift[path] = {
            "stored": None if stored is _MISSING else stored,
            "recomputed": None if computed is _MISSING else computed,
        }
        if stored is _MISSING or computed is _MISSING:
            drift[path]["missing"] = "stored" if stored is _MISSING else "recomputed"


def verify_run(catalog_or_root: ResultsCatalog | Path | str, run_id: str) -> dict:
    """Return ok, errors, and unrounded drift by field (rtol 1e-12, atol 1e-14)."""
    catalog = (
        catalog_or_root
        if isinstance(catalog_or_root, ResultsCatalog)
        else ResultsCatalog(catalog_or_root)
    )
    result = {"ok": False, "errors": [], "drift": {}}
    errors = result["errors"]
    row = catalog.get_run(run_id)
    if not row or not row["artifact_dir"]:
        errors.append(f"{run_id}: no indexed run bundle")
        return result
    try:
        bundle = catalog.relative_path(row["artifact_dir"])
        payload = anchored_path(bundle, MANIFEST_NAME).read_bytes()
        manifest = RunManifest.from_json(payload)
        if (
            row["artifact_dir"]
            != f"artifacts/{manifest.started_at[:10]}/{manifest.run_id}"
        ):
            errors.append(
                "Catalog artifact directory disagrees with run identity or date partition"
            )
        errors.extend(verify_artifacts(bundle, manifest))
        protocol = manifest.protocol
        expected = {
            "run_id": manifest.run_id,
            "manifest_sha256": sha256(payload),
            "label": manifest.label,
            "role": manifest.role,
            "source": manifest.source,
            "status": manifest.status,
            "experiment_id": manifest.experiment_id,
            "candidate_id": manifest.candidate_id,
            "protocol_fingerprint": manifest.protocol_fingerprint,
            "started_at": manifest.started_at,
            "completed_at": manifest.completed_at,
            "failure_reason": manifest.failure_reason,
            "reportability": manifest.reportability["status"],
            "provenance_manifest_id": protocol["provenance_id"],
            "provenance_manifest_sha256": protocol.get("provenance_manifest_sha256"),
            "git_commit": protocol["git"]["commit"],
            **{
                key: protocol["git"][key]
                for key in ("tracked_diff_sha256", "untracked_manifest_sha256")
            },
            **{
                key: protocol[key]
                for key in (
                    "actual_start",
                    "actual_end",
                    "requested_start",
                    "requested_end",
                )
            },
        }
        for field, value in expected.items():
            if row[field] != value:
                errors.append(
                    f"Catalog {field}: indexed {row[field]!r}, manifest {value!r}"
                )
        for field, value in {
            "manifest_json": manifest.to_dict(),
            "coverage_json": manifest.coverage,
            "reportability_reasons_json": manifest.reportability["reasons"],
            "candidate_params_json": manifest.candidate_parameters,
        }.items():
            if strict_json(row[field]) != strict_json(canonical_json(value)):
                errors.append(f"Catalog {field} disagrees with manifest")
        artifacts = {item["rel_path"]: item for item in catalog.artifact_rows(run_id)}
        for item in manifest.artifacts:
            path = f"{row['artifact_dir']}/{item.rel_path}"
            indexed = artifacts.pop(path, {})
            if (
                indexed.get("sha256"),
                indexed.get("size_bytes"),
                indexed.get("kind"),
            ) != (item.sha256, item.size_bytes, item.kind):
                errors.append(
                    f"Catalog artifact disagrees with manifest: {item.rel_path}"
                )
        errors.extend(
            f"Catalog unexpected artifact: {path}" for path in sorted(artifacts)
        )
        relations = catalog.relationship_rows("run", run_id)
        for edge in manifest.relationships:
            fields = (
                edge.relation_type,
                edge.parent_type,
                edge.parent_id,
                edge.child_type,
                edge.child_id,
            )
            if not any(
                fields
                == tuple(
                    relation[key]
                    for key in (
                        "relation_type",
                        "parent_type",
                        "parent_id",
                        "child_type",
                        "child_id",
                    )
                )
                for relation in relations
            ):
                errors.append(f"Catalog relationship missing: {fields!r}")
        config = yaml.safe_load(anchored_path(bundle, "config.yaml").read_bytes())
        if canonical_json(config) != canonical_json(manifest.config):
            errors.append("config.yaml disagrees with manifest effective config")
        stored = load_metrics(anchored_path(bundle, "metrics.json"))
        if row["metrics_json"] is None or strict_json(row["metrics_json"]) != stored:
            errors.append("Catalog metrics document disagrees with metrics.json")
        for key, value in {
            "run_id": manifest.run_id,
            "coverage": manifest.coverage,
            "reportability": manifest.reportability,
            "estimator_version": manifest.metric_estimator_version,
            "schema_version": manifest.metric_schema_version,
        }.items():
            if stored.get(key) != value:
                errors.append(f"Metrics {key} disagrees with manifest")
        indexed_metrics = catalog.metric_summary_row(run_id)
        if indexed_metrics is None:
            errors.append("Catalog metric summary is missing")
        else:
            expected_summary = {
                **stored["metrics"],
                "estimator_version": manifest.metric_estimator_version,
                "date_coverage_pct": manifest.coverage.get("date_coverage_pct"),
            }
            for metric, indexed in indexed_metrics.items():
                if indexed != expected_summary.get(metric):
                    errors.append(
                        f"Catalog metric {metric}: indexed {indexed!r}, stored {expected_summary[metric]!r}"
                    )
        estimator = _ESTIMATORS.get(manifest.metric_estimator_version)
        if estimator is None:
            errors.append(
                f"Unsupported metric estimator: {manifest.metric_estimator_version}"
            )
        else:
            replay = estimator(
                bundle,
                run_id=run_id,
                protocol=protocol,
                coverage=manifest.coverage,
                provenance=manifest.provenance,
                engine_invariants_passed=manifest.engine_invariants_passed,
                ledger_restrictions=manifest.ledger_restrictions,
                warnings=manifest.warnings,
                failed=manifest.reportability["status"] == "FAILED",
            )
            _compare(stored, replay, "", result["drift"])
    except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError) as exc:
        logger.warning("Could not verify run %s: %s", run_id, exc)
        errors.append(str(exc))
    result["ok"] = not (errors or result["drift"])
    return result


def verify_all(root: Path | str) -> dict:
    """Verify every completed indexed run and return counts and per-run details."""
    catalog = ResultsCatalog(root)
    runs = {
        row["run_id"]: verify_run(catalog, row["run_id"])
        for row in catalog.summary_rows()
        if row["status"] in COMPLETED_STATUSES
    }
    failed = sum(not result["ok"] for result in runs.values())
    return {"ok": failed == 0, "checked": len(runs), "failed": failed, "runs": runs}
