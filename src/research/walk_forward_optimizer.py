from __future__ import annotations

import copy
import itertools
import json
import logging
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from src.analysis.metrics import TradeSharpeInputs
from src.experiments.walk_forward import run_walk_forward
from src.optimization.is_only_evaluator import (
    EvaluationError,
    ISOnlyEvaluator,
    ApplyParamsFn,
)

logger = logging.getLogger(__name__)


DEFAULT_MIN_IS_TRADES = 20


DEGRADATION_WARN_RATIO = 1.5


def param_grid(**value_lists) -> list[dict]:
    """Cartesian product of named value lists -> list of param dicts.

    param_grid(tp=[5, 10], sl=[30, 40]) -> [{"tp":5,"sl":30}, {"tp":5,"sl":40},
    {"tp":10,"sl":30}, {"tp":10,"sl":40}]
    """
    keys = list(value_lists.keys())
    return [
        dict(zip(keys, combo)) for combo in itertools.product(*value_lists.values())
    ]


def _metric_value(metrics: dict, metric: str) -> float:
    v = metrics.get(metric)
    if v is None:
        return float("-inf")
    v = float(v)
    if v != v:
        return float("-inf")
    return v


@dataclass
class GridPoint:
    params: dict
    metrics: dict

    trade_log: pd.DataFrame = field(repr=False, default=None)
    equity_curve: pd.DataFrame = field(repr=False, default=None)
    candidate_id: str = ""
    trade_inputs: TradeSharpeInputs | None = None


@dataclass
class WalkForwardResult:
    is_grid: list[GridPoint]
    best_params: dict
    is_metrics: dict
    oos_metrics: dict
    oos_trade_log: pd.DataFrame
    metric: str
    n_trials: int
    degradation_ratio: float | None
    warnings: list[str]
    dsr_unavailable_reason: str | None = None

    def summary(self) -> str:
        lines = [
            f"IS optimization: {len(self.is_grid)} combos, ranked by {self.metric}",
            f"  winner: {self.best_params}",
            f"  IS  {self.metric}={_metric_value(self.is_metrics, self.metric):.3f}  "
            f"n={self.is_metrics.get('total_trades', 0)}  "
            f"pnl=${self.is_metrics.get('total_pnl', 0):+,.2f}",
            f"  OOS {self.metric}={_metric_value(self.oos_metrics, self.metric):.3f}  "
            f"n={self.oos_metrics.get('total_trades', 0)}  "
            f"pnl=${self.oos_metrics.get('total_pnl', 0):+,.2f}  "
            f"(PSR only -- OOS never claims a DSR)",
        ]
        if "dsr" in self.is_metrics and self.is_metrics["dsr"] is not None:
            lines.append(
                f"  IS DSR={self.is_metrics['dsr']:.3f}  PSR={self.is_metrics.get('psr', float('nan')):.3f}  "
                f"(n_trials={self.n_trials} unique IS candidates)"
            )
        elif self.dsr_unavailable_reason is not None:
            lines.append(f"  IS DSR unavailable: {self.dsr_unavailable_reason}")
        if self.degradation_ratio is not None:
            lines.append(
                f"  degradation ratio (OOS/IS) = {self.degradation_ratio:+.2f}"
            )
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)

    def save_sweep_trials(self, path: str) -> None:
        payload = {
            "schema_version": 1,
            "metric": self.metric,
            "best_params": self.best_params,
            "n_unique_candidates": self.n_trials,
            "dsr_unavailable_reason": self.dsr_unavailable_reason,
            "candidates": [
                {
                    "params": g.params,
                    "candidate_id": g.candidate_id,
                    "raw_sharpe": g.trade_inputs.raw_sr if g.trade_inputs else None,
                    "invalid_reason": g.trade_inputs.undefined_reason
                    if g.trade_inputs
                    else None,
                    "total_trades": g.metrics.get("total_trades", 0),
                }
                for g in self.is_grid
            ],
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=False)


class WalkForwardOptimizer:
    """Select params on IS data alone; evaluate the frozen winner once on OOS data.

    The catalog publishes separate IS and OOS runs and links the OOS validation
    to the frozen winner before any validation begins.
    """

    @staticmethod
    def run_catalog(
        catalog,
        is_spec,
        oos_spec,
        candidates,
        *,
        selection_metric="profit_factor",
        **options,
    ):
        """Publish a dotted-parameter grid and validate the sealed winner once."""
        return run_walk_forward(
            catalog,
            is_spec,
            oos_spec,
            candidates,
            selection_metric=selection_metric,
            **options,
        )

    def __init__(
        self,
        base_config: dict,
        is_start: str,
        is_end: str,
        oos_start: str,
        oos_end: str | None = None,
        warmup_months: int = 3,
        options_loader=None,
        metric: str = "profit_factor",
        min_is_trades: int = DEFAULT_MIN_IS_TRADES,
    ):
        logger.warning(
            "In-memory WalkForwardOptimizer is deprecated. Use run_catalog with RunSpec."
        )
        self.base_config = copy.deepcopy(base_config)
        self.metric = metric
        self.min_is_trades = min_is_trades
        self.evaluator = ISOnlyEvaluator(
            base_config=self.base_config,
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            warmup_months=warmup_months,
            options_loader=options_loader,
            metric=metric,
        )
        self.is_start_str = is_start
        self.is_end_str = is_end
        self.oos_start_str = oos_start
        self.oos_end = oos_end

    @property
    def is_start(self) -> pd.Timestamp:
        return self.evaluator.is_start

    @property
    def oos_start(self) -> pd.Timestamp:
        return self.evaluator.oos_start

    @property
    def _is_equity(self) -> pd.DataFrame:
        return self.evaluator._is_equity

    @property
    def _oos_equity(self) -> pd.DataFrame | None:
        return self.evaluator._oos_equity

    @property
    def provider(self):
        return self.evaluator.provider

    def run_is_optimization(
        self,
        param_grid_: list[dict],
        apply_params_fn: ApplyParamsFn,
    ) -> tuple[dict, list[GridPoint]]:
        """Run every combo on IS data ONLY. Rank by self.metric. Return (best_params, full grid)."""
        if not param_grid_:
            raise ValueError("param_grid_ is empty")

        last_error = None
        grid: list[GridPoint] = []
        for params in param_grid_:
            try:
                m = self.evaluator.evaluate(params, apply_params_fn)
            except EvaluationError as exc:
                logger.error("Grid combo has no result: %s", exc)
                last_error, m = exc, {}
            grid.append(
                GridPoint(
                    params=params,
                    metrics=m,
                    trade_log=m.get("_trade_log"),
                    equity_curve=m.get("_equity_curve"),
                    candidate_id=m.get("_candidate_id"),
                    trade_inputs=m.get("_is_trade_inputs"),
                )
            )

        n_dead = sum(1 for g in grid if not g.metrics)
        if n_dead * 2 >= len(grid):
            raise RuntimeError(
                f"{n_dead}/{len(grid)} grid combos produced no result — refusing "
                f"to pick a winner from a broken grid. Last error: {last_error}"
            ) from last_error

        eligible = [
            g for g in grid if g.metrics.get("total_trades", 0) >= self.min_is_trades
        ]
        pool = eligible if eligible else grid
        best = max(pool, key=lambda g: _metric_value(g.metrics, self.metric))
        return best.params, grid

    def run_oos_evaluation(
        self,
        frozen_params: dict,
        apply_params_fn: ApplyParamsFn,
    ) -> tuple[dict, pd.DataFrame]:
        return self.evaluator.evaluate_oos(frozen_params, apply_params_fn)

    def run(
        self, param_grid_: list[dict], apply_params_fn: ApplyParamsFn
    ) -> WalkForwardResult:
        """Compatibility workflow for frozen scripts with custom config callbacks."""
        best_params, grid = self.run_is_optimization(param_grid_, apply_params_fn)
        best_point = next(g for g in grid if g.params == best_params)
        is_metrics = {
            key: value
            for key, value in best_point.metrics.items()
            if not key.startswith("_")
        }
        status = "legacy_research_outside_catalog"
        is_metrics.update(dsr=None, dsr_status=status)
        oos_metrics, oos_tl = self.run_oos_evaluation(best_params, apply_params_fn)
        n_unique_candidates = len({g.candidate_id for g in grid if g.candidate_id})
        best_point.metrics = is_metrics

        warnings: list[str] = []
        if best_point.metrics.get("total_trades", 0) < self.min_is_trades:
            warnings.append(
                f"IS winner has only {best_point.metrics.get('total_trades', 0)} trades "
                f"(< min_is_trades={self.min_is_trades}) — no combo cleared the bar."
            )

        is_val = _metric_value(best_point.metrics, self.metric)
        oos_val = _metric_value(oos_metrics, self.metric)
        ratio = None
        if is_val not in (float("-inf"), float("inf")) and is_val == is_val:
            if is_val != 0.0:
                ratio = oos_val / is_val

            threshold = is_val + (DEGRADATION_WARN_RATIO - 1.0) * abs(is_val)
            suspicious = oos_val > threshold
            if suspicious:
                warnings.append(
                    f"OOS {self.metric} ({oos_val:.3f}) looks much better than the "
                    f"IS-winner's {self.metric} ({is_val:.3f}) — a search-selected "
                    "winner usually looks WORSE out of sample, not much better. "
                    "Check window boundaries and data alignment before trusting this."
                )
        if oos_metrics.get("total_trades", 0) < 10:
            warnings.append(
                f"OOS window has only {oos_metrics.get('total_trades', 0)} trades — "
                "any metric here is close to noise."
            )

        return WalkForwardResult(
            is_grid=grid,
            best_params=best_params,
            is_metrics=is_metrics,
            oos_metrics=oos_metrics,
            oos_trade_log=oos_tl,
            metric=self.metric,
            n_trials=n_unique_candidates,
            degradation_ratio=ratio,
            warnings=warnings,
            dsr_unavailable_reason=status,
        )
