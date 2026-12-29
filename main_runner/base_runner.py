"""Compatibility interface for source-specific catalog-backed backtest runners."""

import argparse
import logging
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from src.data.provider import create_provider
from src.results.manifest import validate_date
from src.results.runner_service import BacktestRunnerService, RunSpec
from src.utils.strategy_config import build_strategy_configs

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/example.yaml"


def _load_config(path=DEFAULT_CONFIG) -> dict:
    path = ROOT / Path(path)
    if not path.is_file():
        raise ValueError(f"Config file does not exist: {path}")
    config = yaml.safe_load(path.read_bytes())
    if not isinstance(config, dict) or not config:
        raise ValueError("Expected a nonempty strategy config mapping")
    return config


def run_configured(
    config,
    start,
    end,
    *,
    source="databento",
    label=None,
    parameters=None,
    results_root=ROOT / "results",
):
    from src.experiments.lifecycle import CandidateOutcome
    from src.results.query import get_run_detail

    service = BacktestRunnerService(results_root)
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "candidate.yaml"
        path.write_text(yaml.safe_dump(config))
        manifest = service.run(
            RunSpec(source, start, end, str(path), label=label, parameters=parameters)
        )
    detail = get_run_detail(service.catalog, manifest.run_id)
    detail["artifact_directory"] = service.catalog.relative_path(
        detail["run"]["artifact_dir"]
    )
    detail["candidate_metrics"] = CandidateOutcome.from_run(
        service.catalog, manifest
    ).metrics
    return detail


class _LegacyArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        logger.error("%s", message)
        raise SystemExit(1)


class BaseBacktestRunner:
    data_source: str

    def _config_with_runner_source(self, config: dict) -> dict:
        return {
            **config,
            "data": {**config.get("data", {}), "data_source": self.data_source},
        }

    def _dates(self, args, config):
        start, end = (
            validate_date(value) if value else None for value in (args.start, args.end)
        )
        if not start or not end:
            bars = create_provider(config).load_equity_data(start, end)
            if bars.empty:
                raise ValueError(
                    "Cannot infer missing dates from an empty equity cache"
                )
            start = start or bars.index.min().date().isoformat()
            end = end or bars.index.max().date().isoformat()
        if start > end:
            raise ValueError("Expected start <= end")
        return start, end

    def run(self, argv=None, *, default_config=DEFAULT_CONFIG):
        parser = _LegacyArgumentParser(description="Publish a source-specific backtest")
        parser.add_argument("start", nargs="?")
        parser.add_argument("end", nargs="?")
        parser.add_argument("--config", type=Path)
        parser.add_argument("--mc", action="store_true")
        parser.add_argument("--sizing", action="store_true")
        parser.add_argument("--sizing-tolerance", type=float, default=10.0)
        parser.add_argument("--sizing-max-contracts", type=int, default=20)
        args = parser.parse_intermixed_args(argv)
        if (
            not math.isfinite(args.sizing_tolerance)
            or args.sizing_tolerance <= 0
            or args.sizing_max_contracts < 1
        ):
            parser.error("Sizing tolerance and maximum contracts must be positive")
        config_path = (
            args.config.resolve()
            if args.config is not None
            else ROOT / Path(default_config)
        )
        raw = _load_config(config_path)
        config = self._config_with_runner_source(raw)
        strategies = (
            build_strategy_configs(raw, validate=False)
            if raw.get("strategies")
            else [raw]
        )
        runnable = list(strategies)
        if not runnable:
            logger.error("No runnable strategies")
            return []
        if any(item.get("data", {}) != raw.get("data", {}) for item in runnable):
            parser.error("Per-strategy data overrides require separate config files")
        if len(runnable) > 1:
            labels = [item["strategy"].get("label") for item in runnable]
            if None in labels or len(labels) != len(set(labels)):
                parser.error("Enabled strategies must have distinct labels")
        start, end = self._dates(args, config)
        overrides = {
            f"data.{key}": value
            for key, value in config["data"].items()
            if key != "data_source" and raw.get("data", {}).get(key) != value
        }
        source = "tradingview" if self.data_source == "tv" else self.data_source
        sizing = (
            (args.sizing_tolerance, args.sizing_max_contracts) if args.sizing else None
        )
        service = BacktestRunnerService(
            Path(os.environ.get("QUANTENGINE_RESULTS_ROOT", ROOT)) / "results"
        )
        manifests = []
        for item in runnable:
            spec = RunSpec(
                source,
                start,
                end,
                str(config_path),
                label=item.get("strategy", {}).get("label"),
                parameters=overrides,
                run_monte_carlo=args.mc,
                sizing_validation=sizing,
            )
            manifest = service.run(spec)
            manifests.append(manifest)
            logger.info("Published run %s", manifest.run_id)
        return manifests
