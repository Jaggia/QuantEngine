"""Calculate and render the versioned metrics document from persisted CSVs."""

import csv
import io
import logging
import math
from dataclasses import asdict
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.analysis.metrics import (
    ENTRY_GROUP_KEYS,
    _compute_monthly_returns,
    _psr,
    _sharpe,
    _trade_sharpe_inputs,
    collapse_scale_out_legs,
    compute_buy_hold_benchmark,
    compute_drawdown_pct,
    compute_profit_factor,
)

from .identity import canonical_json, strict_json
from .provenance import CACHE_MISS_LIMIT_PCT

logger = logging.getLogger(__name__)

METRICS_SCHEMA_VERSION = 1
ESTIMATOR_VERSION = "backtest_metrics_v1"
REPORTABILITY_STATUSES = {
    "REPORTABLE",
    "REPORTABLE_WITH_WARNINGS",
    "NOT_REPORTABLE",
    "FAILED",
}
RAW_ARTIFACTS = ("backtest.csv", "equity_data.csv", "price_data.csv")
_COVERAGE_COUNTS = ("entry_attempts", "fills", "cache_misses", "guard_skips")
SUMMARY_METRICS = (
    "total_trades",
    "total_pnl",
    "profit_factor",
    "psr",
    "dsr",
    "dsr_status",
    "max_drawdown_pct",
    "win_rate",
    "raw_sharpe",
)


def normalize_coverage(coverage: dict) -> dict:
    """Derive the cache miss rate from the recorded entry outcomes."""
    normalized = dict(coverage)
    for name in _COVERAGE_COUNTS:
        number = normalized.get(name)
        normalized[name] = number if type(number) is int and number >= 0 else None
    attempts, misses = normalized["entry_attempts"], normalized["cache_misses"]
    pct = normalized.get("date_coverage_pct")
    normalized["date_coverage_pct"] = (
        pct if type(pct) in {float, int} and 0 <= pct <= 100 else None
    )
    normalized["cache_miss_rate"] = (
        (100.0 * misses / attempts if attempts else 0.0)
        if attempts is not None and misses is not None and misses <= attempts
        else None
    )
    return normalized


def parse_timestamps(values: pd.Series, timezone: str) -> pd.DatetimeIndex:
    """Require explicit ISO offsets; normalize DST transitions in the market timezone."""
    if (
        not values.astype(str)
        .str.fullmatch(
            r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})"
        )
        .all()
    ):
        raise ValueError("Timestamps require explicit timezone offsets")
    return pd.DatetimeIndex(
        pd.to_datetime(values, format="mixed", utc=True)
    ).tz_convert(ZoneInfo(timezone))


def _csv(path: Path, required: set[str], *, index_column: bool = False) -> pd.DataFrame:
    if path.is_symlink():
        raise ValueError("CSV is a symlink")
    reader = csv.reader(
        io.StringIO(path.read_bytes().decode("utf-8-sig"), newline=""), strict=True
    )
    header = next(reader, [])
    if index_column and header and header[0] == "":
        header[0] = "timestamp"
    if len(set(header)) != len(header) or not required <= set(header):
        raise ValueError(
            f"Missing or duplicate CSV columns (required: {sorted(required)})"
        )
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError("CSV row has the wrong number of fields")
        rows.append(row)
    return pd.DataFrame(rows, columns=header)


def _numbers(
    frame: pd.DataFrame, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> None:
    for name in (*required, *(key for key in optional if key in frame)):
        values = frame[name]
        if name in optional:
            values = values.replace("", np.nan)
        numeric = pd.to_numeric(values, errors="raise").astype(float)
        check = numeric[values.notna()] if name in optional else numeric
        if not np.isfinite(check).all():
            raise ValueError(f"Column {name} contains non-finite values")
        frame[name] = numeric


def _trades(path: Path, timezone: str) -> pd.DataFrame:
    frame = _csv(path, {"entry_time", "exit_time", "pnl", "pnl_pct"})
    _numbers(
        frame,
        ("pnl", "pnl_pct"),
        (
            "entry_price",
            "exit_price",
            "contracts",
            "quantity",
            "strike",
            "delta",
            "gamma",
            "theta",
            "vega",
            "commission",
            "slippage",
        ),
    )
    for name in ("entry_time", "exit_time"):
        frame[name] = parse_timestamps(frame[name], timezone)
    if (
        not frame["exit_time"].is_monotonic_increasing
        or (frame["exit_time"] < frame["entry_time"]).any()
    ):
        raise ValueError("Trades must be in exit order and cannot exit before entry")
    if set(ENTRY_GROUP_KEYS) <= set(frame) and "contracts" in frame:
        if (
            frame[["entry_price", "contracts"]].isna().any().any()
            or (frame[["entry_price", "contracts"]] <= 0).any().any()
        ):
            raise ValueError(
                "Entry prices and quantities must be positive for individual trade legs"
            )
        frame = collapse_scale_out_legs(frame, rounding=False)
    return frame


def read_curve(
    path: Path, column: str, timezone: str = "America/New_York"
) -> pd.Series:
    """Read a validated equity or benchmark CSV. Equity permits one starting-balance seed."""
    frame = _csv(path, {"timestamp", column}, index_column=True)
    _numbers(
        frame,
        (column,),
        ("cash",) if column == "equity" else ("open", "high", "low", "volume"),
    )
    index = parse_timestamps(frame["timestamp"], timezone)
    duplicates = np.flatnonzero(index.duplicated())
    if not index.is_monotonic_increasing or (
        len(duplicates) and (column != "equity" or list(duplicates) != [1])
    ):
        raise ValueError("Unexpected duplicate or non-monotonic timestamps")
    if frame.empty or (column == "close" and (frame[column] <= 0).any()):
        raise ValueError("Empty curve or nonpositive benchmark prices")
    return pd.Series(frame[column].to_numpy(), index=index, name=column)


def _read_inputs(root: Path, timezone: str) -> tuple[dict, list[str]]:
    readers = (
        _trades,
        lambda p, tz: read_curve(p, "equity", tz),
        lambda p, tz: read_curve(p, "close", tz),
    )
    inputs, reasons = {}, []
    for name, key, reader in zip(
        RAW_ARTIFACTS, ("trades", "equity", "benchmark"), readers
    ):
        try:
            inputs[key] = reader(root / name, timezone)
        except FileNotFoundError:
            reasons.append("incomplete_artifact_set")
        except (ValueError, csv.Error, OverflowError) as exc:
            logger.warning("Invalid persisted artifact %s: %s", name, exc)
            reasons.append(f"invalid_{key}")
    return inputs, reasons


def _reportability(
    protocol,
    coverage,
    provenance,
    invariants,
    reasons,
    ledger_restrictions,
    warnings,
    failed,
):
    requested = (protocol.get("requested_start"), protocol.get("requested_end"))
    actual = (protocol.get("actual_start"), protocol.get("actual_end"))
    expected = (
        protocol.get("expected_start", requested[0]),
        protocol.get("expected_end", requested[1]),
    )
    if (
        coverage["date_coverage_pct"] != 100
        or not all((*requested, *actual, *expected))
        or not requested[0] <= expected[0] <= actual[0] <= expected[1] <= requested[1]
        or actual != expected
    ):
        reasons.append("insufficient_date_coverage")
    attempts = coverage["entry_attempts"]
    outcomes = [coverage[key] for key in _COVERAGE_COUNTS[1:]]
    if attempts is None or any(value is None for value in outcomes):
        reasons.append("missing_entry_coverage")
    elif sum(outcomes) > attempts:
        reasons.append("invalid_entry_coverage")
    rate = coverage["cache_miss_rate"]
    if rate is not None and rate >= CACHE_MISS_LIMIT_PCT:
        reasons.append("excessive_cache_misses")
    elif rate:
        warnings.append("nonzero_cache_misses")
    stale = coverage.get("stale_exit_rate")
    if stale is not None and stale >= CACHE_MISS_LIMIT_PCT:
        reasons.append("excessive_stale_exits")
    elif stale:
        warnings.append("nonzero_stale_exits")
    if not provenance or not provenance.get("manifest_sha256"):
        reasons.append("unknown_provenance")
        reasons.extend(provenance.get("reasons", []))
    elif not provenance.get("eligible"):
        reasons.extend(provenance.get("reasons") or ["ineligible_provenance"])
    if provenance.get("id") != protocol.get("provenance_id"):
        reasons.append("provenance_id_mismatch")
    if protocol.get(
        "provenance_manifest_sha256", provenance.get("manifest_sha256")
    ) != provenance.get("manifest_sha256"):
        reasons.append("provenance_manifest_hash_mismatch")
    if invariants is not True:
        reasons.append("engine_invariants_failed")
    git = protocol.get("git", {})
    if (
        not git.get("commit")
        or not git.get("tracked_diff_sha256")
        or not git.get("untracked_manifest_sha256")
    ):
        reasons.append("unreproducible_protocol_metadata")
    if git.get("dirty"):
        reasons.append("dirty_protocol_metadata")
    reasons.extend(ledger_restrictions)
    if failed:
        reasons.append("run_failed")
    status = (
        "FAILED"
        if failed
        else "NOT_REPORTABLE"
        if reasons
        else "REPORTABLE_WITH_WARNINGS"
        if warnings
        else "REPORTABLE"
    )
    return {"status": status, "reasons": list(dict.fromkeys([*reasons, *warnings]))}


def _benchmark(prices, equity, trades, definition) -> dict:
    if (
        prices is None
        or equity is None
        or trades is None
        or len(prices) < 2
        or not equity.index.isin(prices.index).all()
        or prices.index[-1] != equity.index[-1]
        or not definition.get("instrument")
        or definition.get("entry") != "first_trade_or_first_bar"
        or definition.get("alignment") != "next_available_close"
    ):
        return {}
    entry = trades["entry_time"].min() if not trades.empty else prices.index[0]
    if entry < prices.index[0] or entry > prices.index[-1]:
        return {}
    start = prices.index.searchsorted(entry)
    stats = compute_buy_hold_benchmark(
        prices,
        float(equity.iloc[0]),
        float(equity.iloc[-1]),
        float(prices.iloc[start]),
        rounding=False,
    )
    return {
        "entry_time": prices.index[start].isoformat(),
        "exit_time": prices.index[-1].isoformat(),
        "return_pct": stats["bh_return_pct"],
        "pnl": stats["bh_return_usd"],
        "outperformance": stats["bh_outperformance_usd"],
    }


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def backtest_metrics_v1(
    artifact_dir: Path,
    *,
    run_id: str,
    protocol: dict,
    coverage: dict,
    provenance: dict,
    engine_invariants_passed: bool,
    ledger_restrictions=(),
    warnings=(),
    failed: bool = False,
) -> dict:
    definition = protocol.get("benchmark", {})
    timezone = definition.get("timezone", "America/New_York")
    inputs, reasons = _read_inputs(Path(artifact_dir), timezone)
    trades, equity, prices = (
        inputs.get(key) for key in ("trades", "equity", "benchmark")
    )
    stats = dict.fromkeys(SUMMARY_METRICS)

    stats["dsr_status"] = protocol.get("dsr_status")
    trade_sharpe, monthly, annualized, psr_inputs = {}, {}, {}, {}
    if trades is not None:
        returns = trades["pnl_pct"].to_numpy() / 100.0
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            sharpe = _trade_sharpe_inputs(returns)
            trade_sharpe = {**asdict(sharpe), "returns": returns.tolist()}
            psr_inputs = {"benchmark_sharpe": 0.0, "min_observations": 3}
            probability = _psr(
                sharpe.raw_sr,
                sharpe.n_observations,
                sharpe.skewness,
                sharpe.kurtosis,
                rounding=False,
            )
            stats.update(
                total_trades=len(trades),
                total_pnl=float(trades["pnl"].sum()),
                profit_factor=compute_profit_factor(trades["pnl"])
                if len(trades)
                else None,
                win_rate=float((trades["pnl"] > 0).mean() * 100)
                if len(trades)
                else None,
                raw_sharpe=sharpe.raw_sr,
                psr=probability,
            )
    diagnostics = list(warnings)
    if equity is not None:
        drawdown = compute_drawdown_pct(equity)
        monthly_returns = _compute_monthly_returns(equity)
        stats.update(
            max_drawdown_pct=float(drawdown.min() * 100),
            final_equity=float(equity.iloc[-1]),
        )
        monthly = {
            "observations": len(monthly_returns),
            "sharpe": _sharpe(monthly_returns, rounding=False),
        }
        annualized = {
            "sharpe": _sharpe(monthly_returns, annualize=True, rounding=False)
        }
        if prices is not None and (
            prices.index[0].date().isoformat() != protocol.get("actual_start")
            or prices.index[-1].date().isoformat() != protocol.get("actual_end")
        ):
            reasons.append("actual_date_artifact_mismatch")
    benchmark = _benchmark(prices, equity, trades, definition)
    if not benchmark:
        reasons.append("missing_benchmark_alignment")
    if (
        trades is not None
        and prices is not None
        and not trades.empty
        and (
            trades["entry_time"].min() < prices.index[0]
            or trades["exit_time"].max().date() > prices.index[-1].date()
        )
    ):
        reasons.append("trades_outside_evaluation_period")
    if any(
        isinstance(stats[key], float) and not math.isfinite(stats[key])
        for key in stats
        if key != "profit_factor"
    ):
        reasons.append("nonfinite_metric_calculation")
    if stats["profit_factor"] is not None and not math.isfinite(stats["profit_factor"]):
        diagnostics.append("profit_factor_undefined")
    coverage = normalize_coverage(coverage)
    if definition.get("expected_sessions") and prices is not None:
        sessions = {
            date.fromisoformat(value) for value in definition["expected_sessions"]
        }
        observed = set(prices.index.date)
        computed = 100 * len(sessions & observed) / len(sessions)
        if coverage["date_coverage_pct"] is not None:
            coverage["date_coverage_pct"] = min(coverage["date_coverage_pct"], computed)
    reportability = _reportability(
        protocol,
        coverage,
        provenance,
        engine_invariants_passed,
        reasons,
        ledger_restrictions,
        diagnostics,
        failed,
    )
    return _finite_json(
        {
            "schema_version": METRICS_SCHEMA_VERSION,
            "estimator_version": ESTIMATOR_VERSION,
            "run_id": run_id,
            "reportability": reportability,
            "metrics": stats,
            "coverage": coverage,
            "trade_sharpe": trade_sharpe,
            "monthly": monthly,
            "annualized": annualized,
            "psr_inputs": psr_inputs,
            "benchmark": {
                "definition": definition,
                "requested_period": [
                    protocol.get("requested_start"),
                    protocol.get("requested_end"),
                ],
                **benchmark,
            },
            "conventions": protocol.get("economics", {}),
        }
    )


def validate_metrics(doc: dict) -> dict:
    if (
        not isinstance(doc, dict)
        or type(doc.get("schema_version")) is not int
        or doc["schema_version"] != METRICS_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported metrics schema version")
    if doc.get("estimator_version") != ESTIMATOR_VERSION:
        raise ValueError("Unsupported metrics estimator version")
    status = doc.get("reportability")
    if (
        not isinstance(status, dict)
        or status.get("status") not in REPORTABILITY_STATUSES
        or not isinstance(status.get("reasons"), list)
        or not all(isinstance(reason, str) for reason in status["reasons"])
    ):
        raise ValueError("Invalid metrics reportability")
    if not isinstance(doc.get("metrics"), dict) or not isinstance(
        doc.get("run_id"), str
    ):
        raise ValueError("Incomplete metrics document")
    for key in SUMMARY_METRICS:
        value = doc["metrics"].get(key)
        if value is None:
            continue
        if key == "dsr_status" and isinstance(value, str):
            continue
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError(f"Invalid metrics value: {key}")
    if doc["metrics"].get("dsr") is not None:
        raise ValueError("Run metrics cannot publish experiment DSR")
    canonical_json(doc)
    return doc


def write_metrics(path: Path, doc: dict) -> None:
    Path(path).write_bytes(canonical_json(validate_metrics(doc)))


def load_metrics(path: Path) -> dict:
    return validate_metrics(strict_json(Path(path).read_bytes()))


_REPORT_LABELS = {
    "total_trades": "Total trades",
    "total_pnl": "Total P&L",
    "profit_factor": "Profit factor",
    "psr": "PSR",
    "max_drawdown_pct": "Max drawdown (%)",
    "win_rate": "Win rate (%)",
    "raw_sharpe": "Raw Sharpe (per-trade)",
    "final_equity": "Final equity",
}


def render_report_md(metrics_doc: dict, manifest: dict) -> str:
    """Render only structured metrics and metadata. Never parse or re-read raw inputs."""
    validate_metrics(metrics_doc)
    metadata = manifest.to_dict() if hasattr(manifest, "to_dict") else manifest
    status = metrics_doc["reportability"]
    items = [
        f"# {metadata.get('label') or metrics_doc['run_id']}",
        "",
        f"**{status['status']}**",
        "",
    ]
    if status["reasons"]:
        items.extend([*(f"- {reason}" for reason in status["reasons"]), ""])
    protocol = metadata.get("protocol", {})
    if protocol:
        items.extend(
            [
                f"Source **{protocol['source']}**. Requested **{protocol['requested_start']}** "
                f"through **{protocol['requested_end']}**.",
                "",
            ]
        )
    items.extend(["| Metric | Value |", "| --- | ---: |"])
    for name, value in metrics_doc["metrics"].items():
        if name in {"dsr", "dsr_status"}:
            continue
        label = _REPORT_LABELS.get(name, name.replace("_", " ").capitalize())
        if value is None:
            display = "Unavailable"
        elif not isinstance(value, float):
            display = value
        elif name == "total_pnl":
            display = f"{value:+.2f}"
        else:
            display = f"{value:.2f}"
        items.append(f"| {label} | {display} |")
    return "\n".join(items) + "\n"
