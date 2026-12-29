from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import time
from typing import Callable

import pandas as pd

from src.data import resolve_underlying
from src.results.identity import candidate_id
from src.analysis.metrics import compute_metrics, _trade_sharpe_inputs
from src.backtest.engine import BacktestEngine
from src.data.provider import create_provider
from src.data.thetadata_loader import ThetaDataOptionsLoader

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
ApplyParamsFn = Callable[[dict, dict], dict]


class EvaluationError(RuntimeError):
    """A candidate could not be backtested, so it has no metrics to rank."""


def _hash_params(params: dict) -> str:
    """Deterministic hash of parameter dictionary."""
    normalized = {}
    for k, v in sorted(params.items()):
        if isinstance(v, (float, int, str, bool)):
            normalized[k] = v
        else:
            normalized[k] = str(v)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()[
        :16
    ]


class ISOnlyEvaluator:
    """Evaluate candidates strictly on In-Sample (IS) data, with deferred OOS evaluation."""

    def __init__(
        self,
        base_config: dict,
        is_start: str,
        is_end: str,
        oos_start: str,
        oos_end: str | None = None,
        warmup_months: int = 3,
        options_loader: ThetaDataOptionsLoader | None = None,
        metric: str = "profit_factor",
    ):
        logger.warning(
            "In-memory ISOnlyEvaluator is deprecated. Use catalog experiments for new runs."
        )
        self.base_config = copy.deepcopy(base_config)
        self.metric = metric
        self.warmup_months = warmup_months
        self.is_start_str = is_start
        self.is_end_str = is_end
        self.oos_start_str = oos_start
        self.oos_end_str = oos_end

        self.eval_count = 0
        self.cache_hits = 0

        self._cache: dict[tuple, dict] = {}
        # Cache keys use id(apply_fn). Keep each function alive so that a later
        # one cannot be given the same id.
        self._apply_fns: dict[int, ApplyParamsFn] = {}

        self.provider = create_provider(self.base_config)
        self.oos_warm = (
            pd.Timestamp(oos_start) - pd.DateOffset(months=warmup_months)
        ).strftime("%Y-%m-%d")
        is_warm = (
            pd.Timestamp(is_start) - pd.DateOffset(months=warmup_months)
        ).strftime("%Y-%m-%d")

        logger.info(
            "Loading IS equity %s..%s (warmup from %s)", is_start, is_end, is_warm
        )
        self._is_equity = self.provider.load_equity_data(is_warm, is_end)
        self._oos_equity: pd.DataFrame | None = None

        if self._is_equity.empty:
            raise ValueError(f"IS equity slice is empty for {is_warm}..{is_end}")

        self.is_start = pd.Timestamp(is_start, tz=self._is_equity.index.tz)
        self.oos_start = pd.Timestamp(oos_start, tz=self._is_equity.index.tz)

        if self._is_equity.index.max() >= self.oos_start:
            raise ValueError(
                "IS equity extends into the OOS window "
                f"({self._is_equity.index.max()} >= {self.oos_start}) — "
                "the data provider returned more than requested."
            )

        if options_loader is not None:
            self._options_loader = options_loader
        else:
            trade_mode = self.base_config.get("strategy", {}).get("trade_mode")
            loader_source = self.base_config.get("data", {}).get(
                "options_loader_source"
            )
            opts_dir = self.base_config.get("data", {}).get("thetadata_options_dir")
            if loader_source == "thetadata" and opts_dir and os.path.exists(opts_dir):
                logger.info("Preloading options cache from %s", opts_dir)
                self._options_loader = ThetaDataOptionsLoader.preload_all(
                    cache_dir=opts_dir, underlying=resolve_underlying(self.base_config)
                )
            elif trade_mode == "options" and opts_dir and os.path.exists(opts_dir):
                logger.info(
                    "options_loader_source=%r (not thetadata) with thetadata_options_dir "
                    "set — deferring options loader selection to BacktestEngine",
                    loader_source,
                )
                self._options_loader = None
            else:
                self._options_loader = None

    def _run_one(self, cfg: dict, equity: pd.DataFrame, trade_start: pd.Timestamp):
        """Run engine for a single backtest slice."""
        engine = BacktestEngine(
            config=cfg,
            equity_data=equity,
            trade_start=trade_start,
            oos_start=trade_start,
            options_loader=self._options_loader,
        )
        portfolio = engine.run()
        return portfolio.get_trade_log(), portfolio.get_equity_df()

    def evaluate(self, params: dict, apply_fn: ApplyParamsFn) -> dict:
        """Run backtest on In-Sample (IS) data ONLY and return IS metrics.

        The engine never sees OOS bars. Successful results are cached by
        (apply_fn identity, params) — two different injectors mapping the
        same params dict produce different configs, so the fn is part of
        the key. Rejected input raises EvaluationError at once. Other failures
        are retried up to MAX_RETRIES times first. Failures are never cached.
        """
        cache_key = (id(apply_fn), _hash_params(params))
        if cache_key in self._cache:
            self.cache_hits += 1
            return self._cache[cache_key]

        config = apply_fn(copy.deepcopy(self.base_config), params)
        self.eval_count += 1

        for attempt in range(1, MAX_RETRIES + 2):
            t0 = time.perf_counter()
            try:
                trade_log, equity_curve = self._run_one(
                    config, self._is_equity, self.is_start
                )
                metrics = compute_metrics(trade_log, equity_curve)
                pnl_pcts = (
                    trade_log["pnl_pct"].to_numpy(dtype=float) / 100.0
                    if not trade_log.empty
                    else []
                )
                metrics["_is_trade_inputs"] = _trade_sharpe_inputs(pnl_pcts)
                metrics["_candidate_id"] = candidate_id(config, sorted(config))
                metrics["_trade_log"] = trade_log
                metrics["_equity_curve"] = equity_curve
                self._cache[cache_key] = metrics
                self._apply_fns[id(apply_fn)] = apply_fn
                return metrics
            except ValueError as e:
                raise EvaluationError(f"Rejected params {params}: {e}") from e
            except Exception as e:
                elapsed = time.perf_counter() - t0
                if attempt <= MAX_RETRIES:
                    logger.warning(
                        "Engine crash (attempt %d/%d, %.1fs) on params %s: %s — retrying",
                        attempt,
                        MAX_RETRIES + 1,
                        elapsed,
                        params,
                        e,
                    )
                    continue
                raise EvaluationError(
                    f"Engine crash after {MAX_RETRIES} retries on params {params}: {e}"
                ) from e

    def evaluate_oos(
        self, frozen_params: dict, apply_fn: ApplyParamsFn
    ) -> tuple[dict, pd.DataFrame]:
        """Run ONE backtest on Out-Of-Sample (OOS) data with frozen params.

        Loads OOS equity lazily on first call.
        Returns (oos_metrics, oos_trade_log).
        """
        if self._oos_equity is None:
            logger.info(
                "Loading OOS equity %s..%s (warmup from %s)",
                self.oos_start_str,
                self.oos_end_str,
                self.oos_warm,
            )
            self._oos_equity = self.provider.load_equity_data(
                self.oos_warm, self.oos_end_str
            )
            if self._oos_equity.empty:
                raise ValueError(
                    f"OOS equity slice is empty for {self.oos_warm}..{self.oos_end_str}"
                )

        config = apply_fn(copy.deepcopy(self.base_config), frozen_params)
        trade_log, equity_curve = self._run_one(
            config, self._oos_equity, self.oos_start
        )
        metrics = compute_metrics(trade_log, equity_curve)
        return {
            **metrics,
            "dsr": None,
            "dsr_status": "out_of_sample_validation",
        }, trade_log
