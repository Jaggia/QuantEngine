"""Read models for catalog queries."""

import difflib
import logging
import math
from collections.abc import Mapping, Sequence
from datetime import date

from src.analysis.metrics import compute_drawdown_pct

from .catalog import ResultsCatalog
from .identity import canonical_json, strict_json
from .metrics_io import SUMMARY_METRICS, read_curve

logger = logging.getLogger(__name__)

_LEADERBOARD = {"REPORTABLE", "REPORTABLE_WITH_WARNINGS"}

_UNSEALED_STATES = {"FAILED", "ABORTED", "RUNNING"}
_RUN_KEYS = (
    "run_id",
    "label",
    "role",
    "status",
    "reportability",
    "experiment_id",
    "candidate_id",
    "protocol_fingerprint",
    "source",
    "provenance_manifest_id",
    "requested_start",
    "requested_end",
    "actual_start",
    "actual_end",
    "git_commit",
    "started_at",
    "completed_at",
    "artifact_dir",
)
_COVERAGE_KEYS = (
    "entry_attempts",
    "fills",
    "cache_misses",
    "cache_miss_rate",
    "guard_skips",
    "date_coverage_pct",
)
_SORT_FIELDS = set(_RUN_KEYS) | set(SUMMARY_METRICS) | {"date_coverage_pct"}
_RELATION_FIELDS = (
    "relation_type",
    "parent_type",
    "parent_id",
    "child_type",
    "child_id",
)
_EXPERIMENT_KEYS = (
    "experiment_id",
    "label",
    "kind",
    "status",
    "protocol_fingerprint",
    "expected_count",
    "discovered_count",
    "completed_count",
    "valid_count",
    "invalid_count",
    "failed_count",
    "selected_candidate_id",
    "created_at",
    "completed_at",
    "failure_reason",
    "selection_metric",
    "sealed",
)


def _decode(row: dict, key: str, default=None):
    return strict_json(row[key]) if row.get(key) is not None else default


def _summary(row: dict) -> dict:
    metrics = _decode(row, "metrics_json", {}).get("metrics", {})
    summary = {key: row[key] for key in _RUN_KEYS}
    for key in ("reportability", "artifact_dir", "protocol_fingerprint"):
        summary[key] = summary[key] or ""
    summary["reportability_reasons"] = _decode(row, "reportability_reasons_json", [])
    summary["metrics"] = {
        key: row.get(f"metric_{key}", metrics.get(key)) for key in SUMMARY_METRICS
    }
    return summary


def _strategies(row: dict) -> tuple[str, ...]:
    config = _decode(row, "manifest_json", {}).get("config", {})
    strategy = config.get("strategy", {})
    if isinstance(strategy, dict):
        names = (strategy.get(key) for key in ("name", "label", "signal_system"))
        return tuple(
            str(name) for name in (*names, config.get("active_system")) if name
        )
    return (str(strategy),)


def list_runs(
    catalog: ResultsCatalog,
    *,
    label: str | None = None,
    strategy: str | None = None,
    experiment_id: str | None = None,
    role: str | None = None,
    source: str | None = None,
    provenance_id: str | None = None,
    requested_start: str | None = None,
    requested_end: str | None = None,
    actual_start: str | None = None,
    actual_end: str | None = None,
    git_commit: str | None = None,
    reportability: str | None = None,
    status: str | None = None,
    search: str | None = None,
    candidate_params: Mapping | None = None,
    min_pf: float | None = None,
    min_pnl: float | None = None,
    min_psr: float | None = None,
    max_dd: float | None = None,
    min_trades: int | None = None,
    min_coverage: float | None = None,
    selected: bool | None = None,
    leaderboard_only: bool = False,
    sort_by: str = "started_at",
    descending: bool = True,
    limit: int | None = None,
    offset: int = 0,
) -> dict:
    """List filtered runs. Boundaries select contained date ranges and max_dd is a loss magnitude."""
    if sort_by not in _SORT_FIELDS:
        raise ValueError(f"Unsupported run sort field: {sort_by}")
    if (
        (limit is not None and (type(limit) is not int or limit < 0))
        or type(offset) is not int
        or offset < 0
    ):
        raise ValueError("Expected nonnegative pagination bounds")
    equals = {
        "experiment_id": experiment_id,
        "role": role,
        "source": source,
        "reportability": reportability,
        "status": status,
        "provenance_manifest_id": provenance_id,
    }
    boundaries = {
        "requested_start": requested_start,
        "requested_end": requested_end,
        "actual_start": actual_start,
        "actual_end": actual_end,
    }
    for key, value in boundaries.items():
        if value is not None and date.fromisoformat(value).isoformat() != value:
            raise ValueError(f"Expected YYYY-MM-DD for {key}")
    thresholds = {
        "profit_factor": min_pf,
        "total_pnl": min_pnl,
        "psr": min_psr,
        "max_drawdown_pct": -abs(max_dd) if max_dd is not None else None,
        "total_trades": min_trades,
        "date_coverage_pct": min_coverage,
    }
    if any(
        value is not None and not math.isfinite(value) for value in thresholds.values()
    ):
        raise ValueError("Run thresholds must be finite")
    experiments = catalog.experiment_rows()
    selections = {
        row["experiment_id"]: row["selected_candidate_id"] for row in experiments
    }
    results = []
    for row in catalog.summary_rows(
        {key: value for key, value in thresholds.items() if value is not None}
    ):
        if leaderboard_only and (
            row["status"] != "COMPLETED" or row["reportability"] not in _LEADERBOARD
        ):
            continue
        if any(
            value is not None and row[key] != value for key, value in equals.items()
        ):
            continue
        if any(
            value is not None
            and (
                row[key] is None
                or (row[key] < value if key.endswith("_start") else row[key] > value)
            )
            for key, value in boundaries.items()
        ):
            continue
        if label is not None and label.casefold() not in row["label"].casefold():
            continue
        if strategy is not None and not any(
            strategy.casefold() == name.casefold() for name in _strategies(row)
        ):
            continue
        if git_commit is not None and not (row["git_commit"] or "").startswith(
            git_commit
        ):
            continue
        if search and not any(
            search.casefold() in str(value or "").casefold()
            for value in (
                row["run_id"],
                row["label"],
                row["candidate_id"],
                row["experiment_id"],
                *_strategies(row),
            )
        ):
            continue
        if selected is not None:
            winner = selections.get(row["experiment_id"])
            is_selected = winner is not None and winner == row["candidate_id"]
            if selected != is_selected:
                continue
        if candidate_params:
            params = _decode(row, "candidate_params_json", {})
            if any(
                key not in params
                or canonical_json(params[key]) != canonical_json(value)
                for key, value in candidate_params.items()
            ):
                continue
        summary = _summary(row)
        coverage = row.get("metric_date_coverage_pct")
        measured = dict(summary["metrics"], date_coverage_pct=coverage)
        sort_value = summary.get(sort_by, measured.get(sort_by))
        results.append((summary, sort_value))

    present = sorted(
        (item for item in results if item[1] is not None),
        key=lambda item: item[1],
        reverse=descending,
    )
    ordered = [*present, *(item for item in results if item[1] is None)]
    summaries = [item[0] for item in ordered]
    return {
        "summary": {
            "total_runs": len(summaries),
            "reportable": sum(
                row["reportability"] == "REPORTABLE" for row in summaries
            ),
            "warnings": sum(
                row["reportability"] == "REPORTABLE_WITH_WARNINGS" for row in summaries
            ),
            "not_reportable": sum(
                row["reportability"] == "NOT_REPORTABLE" for row in summaries
            ),
            "failed_or_aborted": sum(
                row["status"] in {"FAILED", "ABORTED"} for row in summaries
            ),
            "running_jobs": sum(row["status"] == "RUNNING" for row in summaries),
            "experiments": len(experiments),
        },
        "runs": summaries[offset : offset + limit if limit is not None else None],
    }


def get_run_detail(catalog: ResultsCatalog, run_id: str) -> dict:
    row = catalog.get_run(run_id)
    if row is None:
        raise KeyError(run_id)
    manifest = _decode(row, "manifest_json", {})
    artifacts = catalog.artifact_rows(run_id)
    config = next(
        (
            item
            for item in artifacts
            if item["rel_path"] == f"{row['artifact_dir']}/config.yaml"
        ),
        None,
    )
    yaml_text = (
        catalog.relative_path(config["rel_path"]).read_text(encoding="utf-8")
        if config
        else ""
    )
    coverage = _decode(row, "coverage_json", {})
    return {
        "run": _summary(row),
        "manifest": manifest,
        "metrics_doc": _decode(row, "metrics_json", {}),
        "failure_reason": row["failure_reason"],
        "config": manifest.get("config", {}),
        "config_yaml": yaml_text,
        "provenance": manifest.get("provenance", {}),
        "coverage": {key: coverage.get(key) for key in _COVERAGE_KEYS},
        "relationships": [
            {key: item[key] for key in _RELATION_FIELDS}
            for item in catalog.relationship_rows("run", run_id)
        ],
        "artifacts": artifacts,
    }


def _mismatches(a: dict, b: dict, prefix: str = "") -> list[dict]:
    differences = []
    for name in sorted(a.keys() | b.keys()):
        left, right = a.get(name), b.get(name)
        field = f"{prefix}.{name}" if prefix else name
        if isinstance(left, dict) and isinstance(right, dict):
            differences.extend(_mismatches(left, right, field))
        elif (
            name not in a
            or name not in b
            or canonical_json(left) != canonical_json(right)
        ):
            differences.append({"field": field, "value_a": left, "value_b": right})
    return differences


def _equity(catalog, detail):
    entry = next(
        (
            item
            for item in detail["artifacts"]
            if item["rel_path"] == f"{detail['run']['artifact_dir']}/equity_data.csv"
        ),
        None,
    )
    if not entry:
        return []
    timezone = detail["manifest"]["protocol"]["benchmark"]["timezone"]
    try:
        values = read_curve(
            catalog.relative_path(entry["rel_path"]), "equity", timezone
        )
    except ValueError:
        if detail["run"]["reportability"] in _LEADERBOARD:
            raise
        return []
    drawdown = compute_drawdown_pct(values)
    return [
        {
            "time": ts.isoformat(),
            "equity": value,
            "drawdown_pct": dd * 100 if math.isfinite(dd) else None,
        }
        for ts, value, dd in zip(values.index, values, drawdown)
    ]


def compare_runs(catalog: ResultsCatalog, ids: Sequence[str]) -> dict:
    """Return a pair comparison for exactly two run IDs."""
    if isinstance(ids, str) or len(ids) != 2:
        raise ValueError("A comparison requires exactly two run IDs")
    left, right = (get_run_detail(catalog, identifier) for identifier in ids)
    run_a, run_b = left["run"], right["run"]
    fingerprint_a, fingerprint_b = (
        run["protocol_fingerprint"] for run in (run_a, run_b)
    )
    compatible = bool(fingerprint_a and fingerprint_a == fingerprint_b)
    differences = _mismatches(
        left["manifest"].get("protocol", {}), right["manifest"].get("protocol", {})
    )
    if not compatible and not differences:
        differences.append(
            {
                "field": "protocol_fingerprint",
                "value_a": fingerprint_a,
                "value_b": fingerprint_b,
            }
        )
    same_candidate = compatible and run_a["candidate_id"] == run_b["candidate_id"]
    stable_files = ("backtest.csv", "equity_data.csv", "price_data.csv", "config.yaml")

    def digests(detail):
        root = detail["run"]["artifact_dir"]
        return {
            item["rel_path"].removeprefix(f"{root}/"): item["sha256"]
            for item in detail["artifacts"]
            if item["rel_path"].removeprefix(f"{root}/") in stable_files
        }

    reproducibility_conflict = same_candidate and (
        digests(left) != digests(right)
        or any(
            key != "run_id"
            and left["metrics_doc"].get(key) != right["metrics_doc"].get(key)
            for key in left["metrics_doc"].keys() | right["metrics_doc"].keys()
        )
    )
    diff = []
    for line in difflib.unified_diff(
        left["config_yaml"].splitlines(), right["config_yaml"].splitlines(), lineterm=""
    ):
        if line.startswith(("---", "+++", "@@")):
            continue
        diff.append(
            {"kind": {"+": "add", "-": "del"}.get(line[0], "ctx"), "text": line[1:]}
        )
    deltas = []
    if compatible:
        for key in SUMMARY_METRICS:
            if key in {"dsr", "dsr_status"}:
                continue
            a, b = (item["metrics"][key] for item in (run_a, run_b))
            delta = b - a if a is not None and b is not None else None
            deltas.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").capitalize(),
                    "value_a": a,
                    "value_b": b,
                    "delta": delta,
                }
            )
    return {
        "compatible": compatible,
        "protocol_fingerprint_a": fingerprint_a,
        "protocol_fingerprint_b": fingerprint_b,
        "protocol_mismatches": differences,
        "reproducibility_conflict": reproducibility_conflict,
        "run_a": run_a,
        "run_b": run_b,
        "config_diff_lines": diff,
        "metric_deltas": deltas,
        "equity_overlay": {
            "run_a": _equity(catalog, left),
            "run_b": _equity(catalog, right),
        }
        if compatible
        else {"run_a": [], "run_b": []},
    }


def list_experiments(catalog: ResultsCatalog) -> dict:
    return {
        "experiments": [
            {key: row[key] for key in _EXPERIMENT_KEYS}
            for row in catalog.experiment_rows()
        ]
    }


def _surface(fields, candidates):
    if (
        len(fields) != 2
        or not candidates
        or any(not all(key in row["params"] for key in fields) for row in candidates)
    ):
        return None
    x, y = fields

    def values(field):
        unique = {
            canonical_json(row["params"][field]): row["params"][field]
            for row in candidates
        }
        vals = list(unique.values())
        if all(type(value) in {int, float} for value in vals):
            return sorted(vals)
        return [unique[key] for key in sorted(unique)]

    return {
        "x_param": x,
        "y_param": y,
        "x_values": values(x),
        "y_values": values(y),
        "cells": [
            {
                "x": row["params"][x],
                "y": row["params"][y],
                "candidate_id": row["candidate_id"],
                "status": row["status"],
                "pf": row["profit_factor"],
                "raw_sharpe": row["raw_sharpe"],
                "total_trades": row["total_trades"],
                "reason": row["reason"],
            }
            for row in candidates
        ],
    }


def _lineage(catalog, experiment, candidates):
    experiment_id = experiment["experiment_id"]
    runs = {row["run_id"]: row for row in catalog.summary_rows()}
    relevant = [
        run["run_id"] for run in runs.values() if run["experiment_id"] == experiment_id
    ]
    relations = catalog.relationship_rows("experiment", experiment_id)
    for identifier in relevant:
        relations.extend(catalog.relationship_rows("run", identifier))
    nodes, edges = {}, {}

    def add(kind, identifier, scope=""):
        key = f"{kind}:{scope + ':' if scope else ''}{identifier}"
        if key in nodes:
            return key
        run = runs.get(identifier, {}) if kind == "run" else {}
        candidate = (
            candidates.get(identifier, {})
            if kind == "candidate" and scope == experiment_id
            else {}
        )
        current = (
            experiment if kind == "experiment" and identifier == experiment_id else {}
        )
        nodes[key] = {
            "id": key,
            "kind": kind,
            "label": (run.get("label") or current.get("label") or identifier),
            "subtitle": run.get("role") or current.get("kind") or "",
            "status": run.get("status")
            or candidate.get("status")
            or current.get("status")
            or "",
            "run_id": run.get("run_id", candidate.get("run_id")),
        }
        return key

    add("experiment", experiment_id)
    for candidate_id in candidates:
        add("candidate", candidate_id, experiment_id)
    for identifier in relevant:
        add("run", identifier)
    for edge in relations:
        parent = add(edge["parent_type"], edge["parent_id"], edge["parent_scope"])
        child = add(edge["child_type"], edge["child_id"], edge["child_scope"])
        relation = edge["relation_type"]
        edges[parent, child, relation] = {
            "from": parent,
            "to": child,
            "relation": relation,
        }
    delta = _validation_delta(experiment, candidates, runs, relations)
    return {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "is_to_oos_delta": delta,
    }


def _validation_delta(experiment, candidates, runs, relations):
    selected = experiment["selected_candidate_id"]
    baseline = runs.get(candidates.get(selected, {}).get("run_id"))
    if baseline is None:
        return None
    oos_ids = set()
    for edge in relations:
        if edge["relation_type"] != "oos_validates_selected_candidate":
            continue
        for candidate, run in (("parent", "child"), ("child", "parent")):
            if (
                edge[f"{candidate}_type"] == "candidate"
                and edge[f"{candidate}_id"] == selected
                and edge[f"{candidate}_scope"] == experiment["experiment_id"]
                and edge[f"{run}_type"] == "run"
            ):
                oos_ids.add(edge[f"{run}_id"])
    if len(oos_ids) != 1:
        return None
    validation = runs.get(oos_ids.pop())
    if (
        validation is None
        or validation["role"] not in {"oos", "oos_validation", "holdout"}
        or validation["reportability"] not in _LEADERBOARD
        or baseline["reportability"] not in _LEADERBOARD
    ):
        return None
    fields = {
        "pf": "profit_factor",
        "pnl": "total_pnl",
        "psr": "psr",
        "max_dd_pct": "max_drawdown_pct",
        "total_trades": "total_trades",
        "date_coverage_pct": "date_coverage_pct",
    }
    deltas = {}
    for name, field in fields.items():
        a, b = baseline[f"metric_{field}"], validation[f"metric_{field}"]
        deltas[f"{name}_delta"] = b - a if a is not None and b is not None else None
    return deltas


def get_experiment(catalog: ResultsCatalog, experiment_id: str) -> dict:
    experiment = next(
        (
            row
            for row in catalog.experiment_rows()
            if row["experiment_id"] == experiment_id
        ),
        None,
    )
    if experiment is None:
        raise KeyError(experiment_id)
    candidates = {}
    for row in catalog.candidate_rows(experiment_id):
        stats = _decode(row, "metrics_json", {})
        candidate_id = row["candidate_id"]
        candidates[candidate_id] = {
            "candidate_id": candidate_id,
            "run_id": row["run_id"],
            "params": _decode(row, "params_json"),
            "status": "SELECTED"
            if candidate_id == experiment["selected_candidate_id"]
            else row["status"],
            "reason": row["reason"],
            "raw_sharpe": row["raw_sharpe"],
            "profit_factor": stats.get("profit_factor"),
            "total_pnl": stats.get("total_pnl"),
            "psr": stats.get("psr"),
            "total_trades": stats.get("total_trades"),
        }
    items = list(candidates.values())
    dsr = dict.fromkeys(
        (
            "dsr",
            "selected_raw_sharpe",
            "psr",
            "nominal_n",
            "effective_n",
            "sigma_sr",
            "sr0",
            "skewness",
            "kurtosis",
            "n_observations",
            "estimator_version",
        )
    )
    stored_dsr = _decode(experiment, "dsr_json", {}) or {}

    unsealed = experiment["status"] in _UNSEALED_STATES and not experiment["sealed"]
    dsr.update(
        eligible=False,
        reason="experiment_not_sealed"
        if unsealed and not stored_dsr
        else "experiment_not_evaluated",
    )
    dsr.update(stored_dsr)
    lineage = _lineage(catalog, experiment, candidates)
    if experiment["kind"] in {"grid_search", "ga_search", "walk_forward_is"} and any(
        edge["relation"] == "reproducibility_conflict" for edge in lineage["edges"]
    ):
        dsr.update(eligible=False, dsr=None, reason="artifact_identity_conflict")
    metadata = _decode(experiment, "selection_lineage_json", {})
    return {
        "selection_lineage": metadata,
        "evaluation_counts": metadata.get("evaluation_counts"),
        "experiment_artifacts": metadata.get("artifacts", {}),
        "experiment": {key: experiment[key] for key in _EXPERIMENT_KEYS},
        "candidates": items,
        "parameter_surface": _decode(experiment, "parameter_surface_json")
        or _surface(_decode(experiment, "candidate_fields_json", []), items),
        "lineage": lineage,
        "dsr": dsr,
    }


def catalog_integrity(catalog: ResultsCatalog) -> dict:
    return catalog.health()
