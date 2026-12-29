"""Programmatic backtest evaluator for GA optimization.

Loads equity data AND options data ONCE, then runs single-backtest IS/OOS
evaluations using the engine's built-in split (trade_start / oos_start).

Options data is preloaded in memory at initialization.
Every engine instance reuses the same in-memory loader — zero disk I/O per eval.

Failures raise EvaluationError and are never cached. Errors other than rejected
input are retried up to 2 times first.
"""

import copy
import hashlib
import json
import logging
import time
import pandas as pd

from src.data import resolve_underlying
from src.results.identity import candidate_id
from src.backtest.engine import BacktestEngine
from src.analysis.metrics import compute_metrics, _trade_sharpe_inputs
from src.data.thetadata_loader import ThetaDataOptionsLoader
from src.optimization.is_only_evaluator import EvaluationError

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


class BacktestEvaluator:
    def __init__(
        self,
        base_config: dict,
        equity_data: pd.DataFrame,
        is_start: str,
        oos_start: str,
        warmup_months: int = 3,
        holdout_start: str | None = None,
    ):
        logger.warning(
            "BacktestEvaluator is deprecated. Use the catalog runner and experiment lifecycle."
        )
        self._base_config = copy.deepcopy(base_config)
        self._equity_data = equity_data
        self._trade_start = is_start
        self._oos_start = oos_start
        self._warmup_months = warmup_months

        self._holdout_start = holdout_start
        self._eval_count = 0
        self._cache: dict = {}

        self._options_loader = None
        if base_config.get("strategy", {}).get("trade_mode") == "options":
            symbol = resolve_underlying(base_config)
            opts_dir = base_config.get("data", {}).get(
                "thetadata_options_dir", f"data/ThetaData/options/{symbol}/1min"
            )
            self._options_loader = ThetaDataOptionsLoader.preload_all(
                cache_dir=opts_dir, underlying=symbol
            )
            logger.info(
                "Pre-loaded %d option contracts into memory",
                self._options_loader.preload_count,
            )

    def inject_params(self, params: dict) -> dict:

        from src.optimization.ga_optimizer import inject_ga_params

        return inject_ga_params(self._base_config, params)

    def evaluate(self, params: dict) -> dict:
        """Run one backtest, return {is_metrics, oos_metrics, elapsed_s}.

        Rejected input raises EvaluationError at once. Other failures are
        retried up to MAX_RETRIES times first. Failures are never cached.
        """
        param_hash = _hash_params(params)
        if param_hash in self._cache:
            return self._cache[param_hash]

        config = self.inject_params(params)
        self._eval_count += 1

        portfolio = None
        for attempt in range(1, MAX_RETRIES + 2):
            t0 = time.perf_counter()
            try:
                engine = BacktestEngine(
                    config=config,
                    equity_data=self._equity_data,
                    trade_start=self._trade_start,
                    oos_start=self._oos_start,
                    options_loader=self._options_loader,
                )
                portfolio = engine.run()
                break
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

        trade_log = portfolio.get_trade_log()
        equity_curve = portfolio.get_equity_df()

        holdout_metrics = None
        if self._holdout_start is not None:
            hold_ts = pd.Timestamp(self._holdout_start)
            if not equity_curve.empty and equity_curve.index.tz is not None:
                hold_ts = (
                    hold_ts.tz_localize(equity_curve.index.tz)
                    if hold_ts.tz is None
                    else hold_ts.tz_convert(equity_curve.index.tz)
                )
            hold_tl = (
                trade_log[trade_log["entry_time"] >= hold_ts]
                if not trade_log.empty
                else trade_log
            )
            hold_ec = (
                equity_curve[equity_curve.index >= hold_ts]
                if not equity_curve.empty
                else equity_curve
            )
            holdout_metrics = compute_metrics(hold_tl, hold_ec)

            trade_log = (
                trade_log[trade_log["entry_time"] < hold_ts]
                if not trade_log.empty
                else trade_log
            )
            equity_curve = (
                equity_curve[equity_curve.index < hold_ts]
                if not equity_curve.empty
                else equity_curve
            )

        oos_ts = pd.Timestamp(self._oos_start)
        if not equity_curve.empty and equity_curve.index.tz is not None:
            if oos_ts.tz is None:
                oos_ts = oos_ts.tz_localize(equity_curve.index.tz)
            else:
                oos_ts = oos_ts.tz_convert(equity_curve.index.tz)

        if not trade_log.empty:
            is_tl = trade_log[trade_log["entry_time"] < oos_ts]
            oos_tl = trade_log[trade_log["entry_time"] >= oos_ts]
        else:
            is_tl = trade_log
            oos_tl = trade_log

        if not equity_curve.empty:
            is_ec = equity_curve[equity_curve.index < oos_ts]
            oos_ec = equity_curve[equity_curve.index >= oos_ts]
        else:
            is_ec = equity_curve
            oos_ec = equity_curve

        is_metrics = compute_metrics(is_tl, is_ec)
        oos_metrics = compute_metrics(oos_tl, oos_ec)

        is_trade_inputs = _trade_sharpe_inputs(
            is_tl["pnl_pct"].to_numpy(dtype=float) / 100.0 if not is_tl.empty else []
        )
        identifier = candidate_id(config, sorted(config))

        elapsed = time.perf_counter() - t0
        result = {
            "is_metrics": is_metrics,
            "oos_metrics": oos_metrics,
            "elapsed_s": round(elapsed, 2),
            "_holdout_metrics": holdout_metrics,
            "candidate_id": identifier,
            "is_trade_inputs": is_trade_inputs,
        }

        self._cache[param_hash] = result
        return result

    @property
    def eval_count(self):
        return self._eval_count

    @property
    def cache_hits(self):
        return len(self._cache)


def _hash_params(params: dict) -> str:
    """Stable hash for caching."""
    return hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()
