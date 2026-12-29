"""Source-independent backtest execution.

RunSpec(source, start, end, config_path, label=None, role="standalone",
        provenance_id=None, experiment_id=None, candidate_id=None,
        parameters=None, run_monte_carlo=False) describes one run.
RunHooks.report(message) and RunHooks.is_cancelled() provide progress and
cooperative cancellation. BacktestRunnerService(results_root=None, *,
catalog=None, git_state=None, clock=None, manifests_dir=None, publisher=None)
exposes preflight(spec) -> dict and run(spec, *, hooks=None) -> RunManifest.
"""

import logging
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from src.data import resolve_underlying
from src.analysis.metrics import collapse_scale_out_legs
from src.analysis.monte_carlo import run_monte_carlo, run_sizing_validation
from src.analysis.visualize import (
    plot_drawdown,
    plot_equity_curve,
    plot_signals_on_price,
)
from src.backtest.engine import BacktestEngine
from src.data.provider import create_provider
from src.signals.strategy import create_strategy
from src.utils.config_utils import validate_config
from src.utils.config_schema import validate_config as validate_config_schema
from src.utils.market_calendar import _schedule
from src.utils.strategy_config import build_strategy_configs

from .artifacts import (
    AtomicRunPublisher,
    EngineReceipt,
    RunRequest,
    _OOS_ROLES,
    _ROLES,
    _SELECTION_ROLES,
    _validate_request,
)
from .catalog import ResultsCatalog
from .identity import REPO_ROOT, candidate_id, canonical_json, sha256, strict_json
from .manifest import Relationship, RunManifest, validate_date, validate_id
from .provenance import (
    _OPTIONS_PATHS,
    _SOURCE_PATHS,
    dataset_paths_for_config,
    resolve_provenance,
)

logger = logging.getLogger(__name__)

_MARKET_TZ = "America/New_York"
PROTOCOL_VERSION = 1
_EQUITY_PROVENANCE = {
    "databento": "db_equities_v1",
    "alpaca": "alpaca_equities_v1",
    "tradingview": "tv_equities_v1",
}
_OPTIONS_PROVENANCE = {
    "thetadata": "db_thetadata_v1",
    "databento": "db_options_v1",
}
_LOCAL_PATH_KEYS = (
    *(key for key, _ in _SOURCE_PATHS.values()),
    *(key for key, _ in _OPTIONS_PATHS.values()),
    "databento_raw_dir",
)


@dataclass(frozen=True)
class RunSpec:
    source: str
    start: str
    end: str
    config_path: str
    label: str | None = None
    role: str = "standalone"
    provenance_id: str | None = None
    experiment_id: str | None = None
    candidate_id: str | None = None
    parameters: Mapping[str, Any] | None = None
    run_monte_carlo: bool = False
    sizing_validation: tuple[float, int] | None = None


class RunHooks(Protocol):
    def report(self, message: str) -> None: ...

    def is_cancelled(self) -> bool: ...


class RunnerError(Exception):
    """A run failed or was cancelled. run_id is available after registration."""

    def __init__(self, message: str, run_id: str | None = None):
        super().__init__(message)
        self.run_id = run_id


class _Cancelled(KeyboardInterrupt):
    """Publisher treats cooperative cancellation as an aborted execution."""


def _phase(hooks: RunHooks | None, message: str | None = None) -> None:
    if hooks is not None:
        if hooks.is_cancelled():
            raise _Cancelled("Run cancelled before publication")
        if message is not None:
            hooks.report(message)


def _apply_parameters(config, parameters):
    for dotted, value in parameters.items():
        if not isinstance(dotted, str) or not all(dotted.split(".")):
            raise ValueError(f"Invalid parameter path: {dotted!r}")
        *sections, key = dotted.split(".")
        target = config
        for name in sections:
            target = target.setdefault(name, {})
            if not isinstance(target, dict):
                raise ValueError(f"Parameter traverses non-mapping config: {dotted}")
        target[key] = deepcopy(value)


def _effective_config(config, spec, overrides):
    if config.get("strategies"):
        configs = build_strategy_configs(config, validate=False)
        if len(configs) > 1:
            configs = [
                item for item in configs if item["strategy"].get("label") == spec.label
            ]
        if len(configs) != 1:
            raise ValueError(
                "A run needs one enabled trading strategy. Use its strategy label to select it."
            )
        config = configs[0]
    else:
        config.pop("strategies", None)
    _apply_parameters(config, overrides)
    validate_config(config)

    raw_data = config.setdefault("data", {})
    paths = {
        key: raw_data.pop(key)
        for key in ("equities_dir", "databento_raw_dir")
        if key in raw_data
    }
    raw_data["data_source"] = spec.source
    config = validate_config_schema(config).model_dump(mode="json", exclude_none=True)
    config["data"].update(paths)
    create_strategy(config)
    return config


def _sessions(start, end):
    return [value.date().isoformat() for value in _schedule(start, end).index]


_MONTHLY_FILE = re.compile(r"(?:^|_)(\d{6})$")
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")

COVERAGE_SESSION_CAP = 400


def _bar_dates(file: Path) -> set[str] | None:
    """Distinct ``YYYY-MM-DD`` calendar dates in a CSV's first (timestamp) column.

    Bars are read as text (the first ten characters of each line) and nothing is loaded
    into a frame: every supported layout stamps bars with a leading ISO calendar date whose
    session is one NYSE day, in UTC or market-local. ``None`` when the file has no
    ``timestamp`` first column, i.e. its bars cannot be attributed to sessions.
    """
    dates: set[str] = set()
    with file.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        if (
            not handle.readline()
            .split(",", 1)[0]
            .strip()
            .casefold()
            .startswith("timestamp")
        ):
            return None
        for line in handle:
            day = line[:10]
            if _ISO_DAY.fullmatch(day):
                dates.add(day)
    return dates


def _session_coverage(files: list[Path], months: set[str], sessions: list[str]) -> dict:
    """Real session coverage of the Databento monthly layout, or ``{}`` when it cannot be derived.

    Every file under the equity directory must be a monthly ``*_<YYYYMM>.csv``: a span file
    (TradingView) or an unclassified name cannot be mapped onto sessions without loading its
    bars, so for those layouts ``coverage_pct`` / ``missing_sessions`` stay absent rather than
    guessed. Only the files whose month overlaps the request are read, and only their first
    (timestamp) column; nothing is downloaded or written.
    """
    monthly = [
        (file, found)
        for file in files
        if file.is_file() and (found := _MONTHLY_FILE.search(file.stem)) is not None
    ]
    if not sessions or not monthly or len(monthly) != len(files):
        return {}
    present: set[str] = set()
    for file, found in monthly:
        if found[1] not in months:
            continue
        try:
            dates = _bar_dates(file)
        except OSError as exc:
            logger.warning(
                "Session coverage unavailable: cannot read %s: %s", file, exc
            )
            return {}
        if dates is None:
            logger.warning(
                "Session coverage unavailable: %s has no parseable timestamp column",
                file,
            )
            return {}
        present |= dates
    missing = sorted(set(sessions) - present)
    coverage = {
        "coverage_pct": round(100 * (len(sessions) - len(missing)) / len(sessions), 2),
        "missing_sessions": missing[:COVERAGE_SESSION_CAP],
    }
    if len(missing) > COVERAGE_SESSION_CAP:
        coverage["missing_sessions_truncated"] = True
    return coverage


def _coverage_hint(path: Path, start: str, end: str) -> dict:
    months = {value.strftime("%Y%m") for value in pd.period_range(start, end, freq="M")}
    files = [path] if path.is_file() else sorted(path.rglob("*.csv"))
    found, unknown = set(), 0
    for file in files:
        span = re.search(r"(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})", file.stem)
        monthly = _MONTHLY_FILE.search(file.stem)
        if span:
            for month in months:
                period = pd.Period(f"{month[:4]}-{month[4:]}", freq="M")
                if max(span[1], start, period.start_time.date().isoformat()) <= min(
                    span[2], end, period.end_time.date().isoformat()
                ):
                    found.add(month)
        elif monthly:
            found.add(monthly[1])
        else:
            unknown += 1
    return {
        "equity_path": str(path),
        "local_files_present": bool(files),
        "expected_months": sorted(months),
        "local_months": sorted(found & months),
        "missing_months": sorted(months - found) if not unknown else [],
        "unclassified_files": unknown,
        **_session_coverage(files, months, _sessions(start, end)),
    }


def _protocol(spec, config, provenance_id, sessions, dataset_paths=None):
    strategy = config["strategy"]
    backtest = config.get("backtest", {})
    costs = config.get("costs", {})
    options = config.get("options", {})
    mode = strategy["trade_mode"]
    fill = backtest.get("fill_model", "instant")
    loader = config["data"].get("options_loader_source") if mode == "options" else None
    return {
        "protocol_version": PROTOCOL_VERSION,
        "underlying": resolve_underlying(config),
        "trade_mode": mode,
        "timeframe": strategy.get("timeframe", "5min"),
        "source": spec.source,
        "requested_start": spec.start,
        "requested_end": spec.end,
        "expected_start": sessions[0],
        "expected_end": sessions[-1],
        "role": spec.role,
        "options_loader_source": loader,
        "provenance_id": provenance_id,
        "execution": {
            "fill_model": fill,
            "intrabar": backtest.get("intrabar_1min", True),
            "timing": fill,
            "pending_entry": {
                "fill": "next_eligible_bar",
                "max_gap_minutes": backtest["max_pending_entry_gap_minutes"],
            },
            "staleness": config["data"]["max_option_staleness_minutes"],
        },
        "economics": {
            "commission": {
                k: v for k, v in costs.items() if k.startswith("commission")
            },
            "spread": costs.get("slippage_pct_of_premium", 0),
            "slippage": {k: v for k, v in costs.items() if k.startswith("slippage")},
            "multiplier": 100 if mode == "options" else 1,
            "pricing": {
                "loader": loader or "ohlcv",
                "options": options if mode == "options" else None,
            },
            "sizing": config.get("position", {}),
            "return_denominator": "entry_notional",
        },
        "benchmark": {
            "instrument": resolve_underlying(config),
            "entry": "first_trade_or_first_bar",
            "alignment": "next_available_close",
            "timezone": _MARKET_TZ,
            "expected_sessions": sessions,
        },
        "data": config["data"],
        "monte_carlo": spec.run_monte_carlo,
        "dsr_status": (
            "out_of_sample_validation"
            if spec.role in _OOS_ROLES
            else "experiment_gate_required"
            if spec.role in _SELECTION_ROLES
            else "single_trial_no_multiple_testing"
        ),
        **(
            {"sizing_validation": list(spec.sizing_validation)}
            if spec.sizing_validation
            else {}
        ),
        **({"dataset_paths": dict(dataset_paths)} if dataset_paths is not None else {}),
    }


class BacktestRunnerService:
    """Prepare validated backtests and delegate immutable writes to the publisher."""

    def __init__(
        self,
        results_root=None,
        *,
        catalog=None,
        git_state=None,
        clock=None,
        manifests_dir=None,
        publisher=None,
    ):
        self.catalog = (
            catalog
            if catalog is not None
            else (
                publisher.catalog
                if publisher is not None
                else ResultsCatalog(results_root or REPO_ROOT / "results")
            )
        )
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.manifests_dir = (
            Path(manifests_dir)
            if manifests_dir is not None
            else (getattr(publisher, "manifests_dir", None))
        )
        options = {"clock": self.clock, "manifests_dir": self.manifests_dir}
        if git_state is not None:
            options["git_state"] = (
                git_state if callable(git_state) else lambda: git_state
            )
        self.publisher = (
            publisher
            if publisher is not None
            else AtomicRunPublisher(self.catalog, **options)
        )

    def _prepare(self, spec):
        result = {
            "ok": False,
            "errors": [],
            "warnings": [],
            "config_path": str(spec.config_path),
            "resolved_provenance": None,
            "data_coverage": {},
        }
        try:
            path = REPO_ROOT / Path(spec.config_path)
            resolved = path.resolve()
            result["config_path"] = str(resolved)
            start, end = map(validate_date, (spec.start, spec.end))
            now = self.clock().astimezone(ZoneInfo(_MARKET_TZ)).date()
            if start > end or date.fromisoformat(end) > now:
                raise ValueError("Expected start <= end <= today")
            if spec.source not in _SOURCE_PATHS:
                raise ValueError(f"Unsupported backtest source: {spec.source!r}")
            if spec.role not in _ROLES:
                raise ValueError(f"Unsupported backtest role: {spec.role!r}")
            if not resolved.is_file():
                raise ValueError(f"Config file does not exist: {resolved}")
            config = yaml.safe_load(resolved.read_bytes())
            if not isinstance(config, dict) or not config:
                raise ValueError("Expected a nonempty strategy config mapping")
            if spec.parameters is not None and not isinstance(spec.parameters, Mapping):
                raise ValueError("Run parameters must be a dotted-key mapping")
            overrides = dict(spec.parameters or {})
            config = _effective_config(config, spec, overrides)
            strategy = config["strategy"]
            mode = strategy["trade_mode"]
            if mode not in {"equities", "options"}:
                raise ValueError(f"Unsupported trade mode: {mode!r}")
            data = config["data"]
            symbol = resolve_underlying(config)
            loader = None
            options_key = None
            if mode == "options":
                loader = data.setdefault("options_loader_source", spec.source)
                if loader not in _OPTIONS_PATHS:
                    raise ValueError(f"Unsupported options loader: {loader!r}")
                options_key, options_default = _OPTIONS_PATHS[loader]
                if options_default is not None:
                    data.setdefault(options_key, options_default.format(symbol=symbol))
                elif not data.get(options_key):
                    raise ValueError(
                        f"Options loader {loader} requires data.{options_key}"
                    )
            key, default = _SOURCE_PATHS[spec.source]
            data.setdefault(key, default.format(symbol=symbol))

            dataset_paths = dataset_paths_for_config(data, spec.source, mode)
            provenance_id = spec.provenance_id or (
                _EQUITY_PROVENANCE[spec.source]
                if mode == "equities"
                else _OPTIONS_PROVENANCE.get(loader)
                if spec.source == "databento"
                else None
            )
            if provenance_id is not None:
                provenance = resolve_provenance(
                    provenance_id,
                    manifests_dir=self.manifests_dir,
                    source=spec.source,
                    trade_mode=mode,
                    options_loader_source=loader,
                    dataset_paths=dataset_paths,
                )
                result["resolved_provenance"] = provenance.to_dict()
                result["warnings"].extend(provenance.reasons)
            else:
                result["warnings"].append(
                    "No declared provenance for this source and options loader"
                )
            sessions = _sessions(start, end)
            if not sessions:
                raise ValueError("Requested range contains no market sessions")
            protocol = _protocol(spec, config, provenance_id, sessions, dataset_paths)
            if result["resolved_provenance"]:
                protocol["expected_provenance_sha256"] = result["resolved_provenance"][
                    "manifest_sha256"
                ]
            result["data_coverage"] = _coverage_hint(REPO_ROOT / data[key], start, end)
            if loader is not None:
                options_path = REPO_ROOT / data[options_key]
                pattern = "*.csv.gz" if loader == "nbbo_quotes" else "*.csv"
                result["data_coverage"]["options_path"] = str(options_path)
                result["data_coverage"]["local_options_cache_present"] = bool(
                    next(options_path.glob(pattern), None)
                )
                if not result["data_coverage"]["local_options_cache_present"]:
                    result["warnings"].append(
                        "No local options cache files found for the selected loader"
                    )
            if (
                not result["data_coverage"]["local_files_present"]
                or result["data_coverage"]["missing_months"]
            ):
                result["warnings"].append("Local equity CSV coverage may be incomplete")
            if spec.experiment_id is not None:
                validate_id(spec.experiment_id)
            fields = (
                tuple(sorted(overrides))
                if spec.experiment_id or spec.candidate_id
                else tuple(sorted(config))
            )
            params = overrides if spec.experiment_id or spec.candidate_id else config
            identity = candidate_id(params, fields)
            if (
                spec.candidate_id is not None
                and validate_id(spec.candidate_id) != identity
            ):
                raise ValueError(
                    "candidate_id disagrees with canonical parameter overrides"
                )
            config_sha = sha256(canonical_json(config))
            relationships = self._oos_relationships(spec, identity, config_sha)
            request = RunRequest(
                protocol=protocol,
                config=config,
                label=spec.label or strategy.get("label", spec.source),
                command="BacktestRunnerService.run",
                arguments={
                    "source": spec.source,
                    "start": start,
                    "end": end,
                    "config_path": str(resolved),
                    "run_monte_carlo": spec.run_monte_carlo,
                },
                candidate_parameters=params,
                candidate_fields=fields,
                experiment_id=spec.experiment_id,
                run_relationships=relationships,
            )
            _validate_request(request)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            yaml.YAMLError,
        ) as exc:
            result["errors"].append(str(exc))
            return result, None
        result["ok"] = True
        return result, request

    def preflight(self, spec) -> dict:
        """Validate the spec and inspect filenames without loading bars or running the engine."""
        result, _ = self._prepare(spec)
        return result

    def run(self, spec, *, hooks: RunHooks | None = None) -> RunManifest:
        """Publish a run or raise ValueError for invalid input and RunnerError for execution errors."""
        preflight, request = self._prepare(spec)
        if request is None:
            raise ValueError(". ".join(preflight["errors"]))
        identifier = None

        def registered(run_id):
            nonlocal identifier
            identifier = run_id
            _phase(hooks, f"Run {run_id} registered")

        request = replace(
            request,
            on_registered=registered,
            before_publish=lambda: _phase(hooks),
            detect_reproductions=True,
        )
        try:
            return self.publisher.publish(
                request,
                lambda stage: self._execute(
                    spec, request.config, request.protocol, stage, hooks
                ),
            )
        except (Exception, KeyboardInterrupt) as exc:
            logger.error("Backtest %s stopped: %s", identifier, exc)
            raise RunnerError(
                str(exc) or type(exc).__name__,
                getattr(exc, "run_id", None) or identifier,
            ) from exc

    def _selection_config_sha(self, experiment_id, candidate_id):
        """``config_sha256`` of the run that executed a sealed selection's winner, or ``None``."""
        row = next(
            (
                item
                for item in self.catalog.candidate_rows(experiment_id)
                if item["candidate_id"] == candidate_id and item.get("run_id")
            ),
            None,
        )
        run = self.catalog.get_run(row["run_id"]) if row is not None else None
        return (
            strict_json(run["manifest_json"]).get("config_sha256")
            if run is not None
            else None
        )

    def _oos_relationships(self, spec, candidate, config_sha):
        if spec.role != "oos_validation" or spec.experiment_id is None:
            return None
        experiment = next(
            (
                row
                for row in self.catalog.experiment_rows()
                if row["experiment_id"] == spec.experiment_id
            ),
            None,
        )
        lineage = (
            strict_json(experiment["selection_lineage_json"]) if experiment else {}
        )
        parent, selected = (
            lineage.get("is_experiment_id"),
            lineage.get("selected_candidate_id"),
        )
        if (
            parent is None
            and experiment is not None
            and experiment["sealed"]
            and experiment["selected_candidate_id"]
        ):
            parent, selected = (
                experiment["experiment_id"],
                experiment["selected_candidate_id"],
            )
            lineage = {
                **lineage,
                "is_config_sha256": self._selection_config_sha(parent, selected),
            }
        if parent is None:
            return None
        if candidate != selected:
            raise ValueError("OOS candidate disagrees with the frozen IS selection")
        if lineage.get("is_config_sha256") not in {None, config_sha}:
            raise ValueError(
                "OOS effective config disagrees with the frozen IS configuration"
            )

        def relationships(run_id):
            return (
                Relationship(
                    "oos_validates_selected_candidate",
                    "candidate",
                    candidate,
                    "run",
                    run_id,
                    parent_experiment_id=parent,
                ),
            )

        return relationships

    def _execute(self, spec, config, protocol, stage, hooks):
        warmup = 0 if spec.source == "tradingview" else 3
        load_start = (
            (pd.Timestamp(spec.start) - pd.DateOffset(months=warmup)).date().isoformat()
        )
        _phase(
            hooks,
            f"Loading {spec.source} equity data from {load_start} through {spec.end}",
        )
        runtime_config = deepcopy(config)
        paths = runtime_config["data"]
        for name in _LOCAL_PATH_KEYS:
            if paths.get(name):
                paths[name] = str(REPO_ROOT / paths[name])
        provider = create_provider(runtime_config)
        provider.ensure_data(spec.start, spec.end, warmup)
        _phase(hooks)
        bars = provider.load_equity_data(load_start, spec.end)
        if (
            bars.empty
            or not isinstance(bars.index, pd.DatetimeIndex)
            or bars.index.tz is None
        ):
            raise ValueError(
                "Expected nonempty market bars with a timezone-aware DatetimeIndex"
            )
        bars = bars.tz_convert(_MARKET_TZ).sort_index()
        start = pd.Timestamp(spec.start, tz=_MARKET_TZ)
        end = pd.Timestamp(spec.end, tz=_MARKET_TZ) + pd.DateOffset(days=1)
        bars = bars.loc[bars.index < end]
        if not (bars.index >= start).any() or bars.index.has_duplicates:
            raise ValueError(
                "No evaluation bars or duplicate timestamps in loaded data"
            )
        _phase(hooks, "Computing indicators and running the backtest")
        engine = BacktestEngine(
            config=runtime_config, equity_data=bars, trade_start=start, oos_start=start
        )
        portfolio = engine.run()
        _phase(hooks, "Writing backtest artifacts")
        trades = portfolio.get_trade_log()
        if trades.empty:
            trades = trades.reindex(
                columns=["entry_time", "exit_time", "pnl", "pnl_pct"]
            )
        else:
            trades = trades.sort_values("exit_time", kind="stable")
        equity = portfolio.get_equity_df()
        if not equity.empty:
            equity = equity.loc[start:]

        if len(equity) >= 3 and equity.index[-2] == equity.index[-1]:
            equity = pd.concat([equity.iloc[:-2], equity.iloc[-1:]])
        prices = _chart_prices(engine.data, config).loc[start:]
        trades.to_csv(stage / "backtest.csv", index=False)
        equity.to_csv(stage / "equity_data.csv", index_label="timestamp")
        prices.to_csv(stage / "price_data.csv", index_label="timestamp")
        charts = stage / "charts"
        charts.mkdir()
        if not equity.empty:
            plot_equity_curve(equity, save_path=str(charts / "equity_curve.png"))
            plot_drawdown(equity, save_path=str(charts / "drawdown.png"))
        plot_signals_on_price(prices, trades, save_path=str(charts / "signals.png"))
        warnings = []
        if spec.run_monte_carlo or spec.sizing_validation:
            if len(collapse_scale_out_legs(trades)) >= 5:
                if spec.run_monte_carlo:
                    _phase(hooks, "Running Monte Carlo")
                    run_monte_carlo(str(stage), config)
                if spec.sizing_validation:
                    _phase(hooks, "Running sizing validation")
                    tolerance, contracts = spec.sizing_validation
                    run_sizing_validation(
                        str(stage),
                        config,
                        sizing_tolerance_pct=tolerance,
                        max_contracts=contracts,
                    )
            else:
                warnings.append("monte_carlo_requires_five_entries")
        sessions = set(protocol["benchmark"]["expected_sessions"])
        observed = {day.isoformat() for day in prices.index.date}
        entries = [record["status"] for record in engine.entry_attempt_records]
        return EngineReceipt(
            prices.index[0].date().isoformat(),
            prices.index[-1].date().isoformat(),
            {
                "entry_attempts": len(entries),
                "fills": sum(s in {"filled", "partially_filled"} for s in entries),
                "cache_misses": entries.count("cache_miss"),
                "guard_skips": entries.count("entry_guard"),
                "stale_exits": engine.stale_mark_exits,
                "stale_exit_rate": engine.stale_exit_rate_pct,
                "date_coverage_pct": 100 * len(sessions & observed) / len(sessions),
            },
            "pending" not in entries,
            warnings=tuple(warnings),
        )


def _chart_prices(bars, config):
    return bars[["open", "high", "low", "close", "volume"]].copy()
