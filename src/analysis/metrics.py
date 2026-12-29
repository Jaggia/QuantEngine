import logging
import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from src.constants import OPTIONS_MULTIPLIER

logger = logging.getLogger(__name__)

RFR_MONTHLY = 0.02 / 12

EULER_MASCHERONI = 0.5772156649015329


SHARPE_ANNUALIZATION_FACTOR = math.sqrt(12)


def _sharpe(
    returns: pd.Series,
    rfr: float = RFR_MONTHLY,
    annualize: bool = False,
    *,
    rounding: bool = True,
) -> float | None:
    if len(returns) < 2:
        logger.warning(
            "Sharpe: insufficient monthly returns (%d periods) — returning None",
            len(returns),
        )
        return None
    # Equal returns still differ by rounding once divided out of an equity curve.
    if returns.std() < 1e-12:
        logger.warning("Sharpe: monthly returns do not vary — returning None")
        return None
    ratio = (returns.mean() - rfr) / returns.std()
    if annualize:
        ratio *= SHARPE_ANNUALIZATION_FACTOR
    return round(ratio, 2) if rounding else float(ratio)


def _sortino(returns: pd.Series, rfr: float = RFR_MONTHLY) -> float:
    """Sortino ratio on monthly returns, matching TradingView's formula.

    DD = sqrt(mean(min(0, r)^2)) across all N returns (not just negatives).
    """
    if len(returns) < 2:
        logger.warning(
            "Sortino: insufficient monthly returns (%d periods) — returning None",
            len(returns),
        )
        return None
    dd = np.sqrt((np.minimum(returns.values, 0) ** 2).mean())
    if dd == 0:
        return float("inf") if returns.mean() > rfr else 0.0
    return round((returns.mean() - rfr) / dd, 2)


def _skewness(x: np.ndarray) -> float:
    """Fisher-Pearson skewness of a sample."""
    if len(x) < 3:
        return 0.0
    mu = np.mean(x)
    sigma = np.std(x, ddof=0)
    if sigma == 0:
        return 0.0
    return np.mean(((x - mu) / sigma) ** 3)


def _kurtosis(x: np.ndarray) -> float:
    """Pearson kurtosis (absolute, not excess)."""
    if len(x) < 4:
        return 3.0
    mu = np.mean(x)
    sigma = np.std(x, ddof=0)
    if sigma == 0:
        return 3.0
    return np.mean(((x - mu) / sigma) ** 4)


def _norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def _psr(
    sharpe: float,
    n_trades: int,
    skewness: float,
    kurt: float,
    benchmark_sharpe: float = 0.0,
    *,
    rounding: bool = True,
) -> float | None:
    """Probabilistic Sharpe Ratio (López de Prado).

    Estimates the probability that the true Sharpe Ratio is greater than
    a benchmark. Corrects for skewness, kurtosis, and sample size.
    """
    if sharpe is None or n_trades < 3:
        return None

    denom = 1.0 - skewness * sharpe + (kurt - 1.0) / 4.0 * sharpe**2
    if denom <= 0:
        return 1.0 if sharpe > benchmark_sharpe else 0.0

    sr_std = np.sqrt(denom / (n_trades - 1.0))

    if sr_std == 0:
        return 1.0 if sharpe > benchmark_sharpe else 0.0

    z = (sharpe - benchmark_sharpe) / sr_std
    probability = _norm_cdf(z)
    return round(probability, 4) if rounding else probability


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (quantile function).

    Uses Acklam's rational approximation, accurate to ~1e-9.
    Valid for 0 < p < 1.
    """
    if p <= 0 or p >= 1:
        raise ValueError(f"p must be in (0, 1), got {p}")

    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        numer = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        denom = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        x = -(numer / denom)

    return x


def _expected_max_sharpe(n_trials: int | float, sr_std: float = 1.0) -> float:
    """Expected maximum Sharpe Ratio under the null (all strategies have zero true SR).

    Uses the Bailey & López de Prado (2014) formula:
        SR* = σ_SR · [(1 - γ) · Φ⁻¹(1 - 1/N) + γ · Φ⁻¹(1 - 1/(N·e))]

    where γ is the Euler-Mascheroni constant and σ_SR is the estimated
    standard deviation of the Sharpe estimate. The default sr_std=1.0 returns
    the unscaled expected maximum of standard-normal trials.

    `n_trials` accepts a non-integer effective trial count (`N_eff`) from a
    correlation adjustment; the formula itself has no integrality
    requirement.
    """
    if n_trials <= 1:
        return 0.0
    if sr_std < 0:
        raise ValueError(f"sr_std must be non-negative, got {sr_std}")
    g = EULER_MASCHERONI
    term1 = _norm_ppf(1.0 - 1.0 / n_trials)
    term2 = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return sr_std * ((1.0 - g) * term1 + g * term2)


DSR_ESTIMATOR_ID = "per_trade_raw_ddof1_v1"


@dataclass(frozen=True)
class TradeSharpeInputs:
    """Per-trade raw Sharpe and moments — the DSR selected-trial estimator.

    `raw_sr` is None (with `undefined_reason` set) when there are fewer than
    two observations, the sample has zero variance, or any input is
    non-finite. `skewness`/`kurtosis` are 0.0/3.0 (their no-adjustment
    defaults) in that case, matching `_skewness`/`_kurtosis`'s own
    short-sample fallback.
    """

    raw_sr: float | None
    n_observations: int
    skewness: float
    kurtosis: float
    estimator_id: str
    undefined_reason: str | None = None


def _trade_sharpe_inputs(pnl_pcts) -> TradeSharpeInputs:
    """Raw per-trade Sharpe (ddof=1) and moments for the selected trial.

    Kept independent of any equity-curve/annualization step so it stays
    available even when no equity curve is supplied. `ddof=1` (sample, not
    population, standard deviation) matches the DSR paper's definition and
    intentionally differs from `compute_metrics`'s existing `trade_sharpe`,
    which currently uses `ddof=0`.
    """
    arr = np.asarray(pnl_pcts, dtype=float)
    t = len(arr)

    if t < 2 or not np.all(np.isfinite(arr)):
        return TradeSharpeInputs(
            None, t, 0.0, 3.0, DSR_ESTIMATOR_ID, "undefined_current_sharpe"
        )

    std = np.std(arr, ddof=1)
    if std == 0:
        return TradeSharpeInputs(
            None, t, 0.0, 3.0, DSR_ESTIMATOR_ID, "undefined_current_sharpe"
        )

    raw_sr = float(np.mean(arr) / std)

    return TradeSharpeInputs(
        raw_sr, t, float(_skewness(arr)), float(_kurtosis(arr)), DSR_ESTIMATOR_ID, None
    )


def _cross_trial_sigma_sr(candidate_raw_sharpes) -> float:
    """Cross-sectional std (ddof=1) of comparable raw Sharpes.

    The caller is responsible for including the selected candidate's own
    raw Sharpe exactly once in `candidate_raw_sharpes`, alongside every
    other comparable candidate — this function only computes the dispersion
    of whatever pool it is handed. Returns 0.0 when every candidate has an
    identical raw Sharpe (the `empirical_zero_variance` case).
    """
    arr = np.asarray(candidate_raw_sharpes, dtype=float)
    if len(arr) < 2:
        raise ValueError(
            f"cross-trial sigma_sr requires >= 2 candidates, got {len(arr)}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("cross-trial sigma_sr requires finite candidate Sharpes")
    return float(np.std(arr, ddof=1))


def repo_root() -> str:
    """Absolute path to the repository root (two levels up from src/analysis/)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


RESULTS_ROOT_ENV = "QUANTENGINE_RESULTS_ROOT"


def results_root() -> str:
    return os.environ.get(RESULTS_ROOT_ENV) or repo_root()


def resolve_results_path(path: str) -> str:
    """Resolve relative results paths independently of the working directory."""
    if os.path.isabs(path):
        return path
    return os.path.join(results_root(), path)


ENTRY_GROUP_KEYS = (
    "entry_time",
    "entry_price",
    "direction",
    "trade_mode",
    "strike",
    "expiry",
    "option_type",
)


def collapse_scale_out_legs(
    trade_log: pd.DataFrame, *, rounding: bool = True
) -> pd.DataFrame:
    """Collapse scale-out legs into one row per entry.

    Groups by `ENTRY_GROUP_KEYS` (the fill identity shared by every leg of
    one entry), sums `pnl` and `contracts` across the group, and recomputes
    `pnl_pct` as total pnl / total entry notional (entry_price * contracts,
    x100 for options) -- the same cost-basis convention
    `Portfolio.close_position()` uses per leg. `exit_time`/`exit_price`/
    `exit_reason` come from whichever leg closed last. A new `n_legs` column
    records how many rows were folded into each entry (1 when scale-out
    never split it).

    A trade log that doesn't carry every `ENTRY_GROUP_KEYS` column (e.g. a
    minimal synthetic fixture with only `pnl`/`pnl_pct`) cannot be grouped
    into entries at all -- it is returned unchanged (with `n_legs=1` added)
    rather than raising, since "one row per entry" is already true for a
    log with no entry-identity columns to split on in the first place.

    An entry with any leg whose ``pnl`` is missing is left out entirely:
    summing the known legs would record a partial result as a whole one.
    """
    keys = [c for c in ENTRY_GROUP_KEYS if c in trade_log.columns]
    if "pnl" in trade_log.columns and trade_log["pnl"].isna().any():
        incomplete = trade_log["pnl"].isna()
        if len(keys) == len(ENTRY_GROUP_KEYS):
            entry = trade_log.groupby(keys, dropna=False, sort=False).ngroup()
            incomplete = incomplete.groupby(entry).transform("any")
        logger.warning(
            "Excluding %d trade rows of entries with an unknown result",
            int(incomplete.sum()),
        )
        trade_log = trade_log[~incomplete]

    if trade_log.empty:
        out = trade_log.copy()
        out["n_legs"] = 1
        return out

    missing = [c for c in ENTRY_GROUP_KEYS if c not in trade_log.columns]
    if missing:
        logger.debug(
            "collapse_scale_out_legs: trade_log missing %s -- treating every "
            "row as its own entry (no leg collapsing possible)",
            missing,
        )
        out = trade_log.copy()
        out["n_legs"] = 1
        return out

    df = trade_log.copy()
    group_ids = df.groupby(list(ENTRY_GROUP_KEYS), dropna=False, sort=False).ngroup()
    df["_entry_group"] = group_ids

    rows = []
    for _, g in df.groupby("_entry_group", sort=False):
        g = g.sort_values("exit_time") if "exit_time" in g.columns else g
        first = g.iloc[0]
        last = g.iloc[-1]

        contracts = (
            float(g["contracts"].sum()) if "contracts" in g.columns else float(len(g))
        )
        pnl = float(g["pnl"].sum())
        multiplier = OPTIONS_MULTIPLIER if first.get("trade_mode") == "options" else 1.0
        entry_notional = float(first["entry_price"] or 0.0) * contracts * multiplier
        pnl_pct = (pnl / entry_notional) * 100.0 if entry_notional else 0.0

        row = {col: first[col] for col in g.columns if col != "_entry_group"}
        row["exit_time"] = last.get("exit_time")
        row["exit_price"] = last.get("exit_price")
        row["exit_reason"] = last.get("exit_reason")
        row["contracts"] = contracts
        row["pnl"] = round(pnl, 2) if rounding else pnl
        row["pnl_pct"] = round(pnl_pct, 2) if rounding else pnl_pct
        row["n_legs"] = len(g)
        for greek in ("delta", "gamma", "theta", "vega"):
            if greek in g.columns:
                row[greek] = g[greek].mean()
        rows.append(row)

    collapsed = pd.DataFrame(rows)
    if "entry_time" in collapsed.columns:
        collapsed = collapsed.sort_values("entry_time").reset_index(drop=True)
    return collapsed


def compute_drawdown_pct(equity):
    """Return drawdown as a fraction (e.g. -0.05 = -5%). Works with both pd.Series and np.ndarray."""
    if isinstance(equity, np.ndarray):
        running_max = np.maximum.accumulate(equity)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(running_max != 0, (equity - running_max) / running_max, 0.0)
    else:
        running_max = equity.cummax()
        return (equity - running_max) / running_max.replace(0, np.nan)


def compute_profit_factor(pnl) -> float:
    """Gross profit / gross loss. Returns inf if no losses."""
    arr = np.asarray(pnl, dtype=float)
    gross_profit = arr[arr > 0].sum()
    gross_loss = abs(arr[arr < 0].sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.where(gross_loss > 0, gross_profit / gross_loss, np.inf))


def _compute_monthly_returns(equity: pd.Series) -> pd.Series:
    """Resample equity/price curve to monthly returns, matching TradingView."""
    if equity.empty:
        return pd.Series(dtype=float)
    monthly_equity = equity.resample("ME").last().dropna()

    first_idx = equity.index[0]
    if first_idx not in monthly_equity.index:
        monthly_equity = pd.concat(
            [pd.Series({first_idx: equity.iloc[0]}), monthly_equity]
        )

    return monthly_equity.pct_change().dropna()


def _capm_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    rfr: float = RFR_MONTHLY,
) -> dict:
    """Compute CAPM-based metrics: Beta, Jensen's Alpha, Correlation, Treynor ratio.

    Regresses strategy monthly returns on benchmark monthly returns:
        R_strategy = α + β × R_benchmark

    Parameters
    ----------
    strategy_returns : Monthly returns from strategy equity curve.
    benchmark_returns : Monthly returns from benchmark price series (e.g. underlying, SPY).
    rfr : Monthly risk-free rate.

    Returns
    -------
    dict with 'beta', 'jensen_alpha', 'correlation', 'treynor_ratio'.
    Empty dict if fewer than 3 aligned data points or zero variance.
    """

    aligned = pd.concat(
        [strategy_returns.rename("strat"), benchmark_returns.rename("bench")],
        axis=1,
        sort=True,
    ).dropna()

    if len(aligned) < 3:
        logger.info(
            "CAPM metrics skipped: only %d aligned monthly returns (need >= 3)",
            len(aligned),
        )
        return {}

    strat = aligned["strat"].values
    bench = aligned["bench"].values

    if np.std(bench) == 0 or np.std(strat) == 0:
        return {}

    beta, intercept = np.polyfit(bench, strat, 1)
    correlation = float(np.corrcoef(strat, bench)[0, 1])

    mean_strat = strat.mean()
    mean_bench = bench.mean()
    capm_expected = rfr + beta * (mean_bench - rfr)
    jensen_alpha = mean_strat - capm_expected

    treynor = (mean_strat - rfr) / beta if abs(beta) > 1e-8 else None

    return {
        "beta": round(beta, 4),
        "jensen_alpha": round(jensen_alpha, 4),
        "correlation": round(correlation, 4),
        "treynor_ratio": round(treynor, 4) if treynor is not None else None,
    }


def compute_metrics(
    trade_log: pd.DataFrame,
    equity_curve: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
) -> dict:
    """Compute performance metrics from a backtest.

    Parameters
    ----------
    trade_log : DataFrame with at least 'pnl' and 'pnl_pct' columns
    equity_curve : DataFrame with 'equity' column indexed by timestamp
    benchmark_prices : Optional close-price series for CAPM metrics (beta,
        Jensen's alpha, correlation, Treynor ratio). Typically the underlying
        or SPY. If None, CAPM metrics are omitted.
    Returns
    -------
    dict of metric name -> value
    """
    metrics = {}

    entry_log = collapse_scale_out_legs(trade_log)

    metrics["total_trades"] = len(entry_log)
    if trade_log.empty:
        return metrics

    wins = entry_log[entry_log["pnl"] > 0]
    losses = entry_log[entry_log["pnl"] < 0]

    metrics["winning_trades"] = len(wins)
    metrics["losing_trades"] = len(losses)
    metrics["win_rate"] = (
        round(len(wins) / len(entry_log) * 100, 2) if len(entry_log) > 0 else 0
    )
    metrics["avg_win"] = round(wins["pnl"].mean(), 2) if len(wins) > 0 else 0
    metrics["avg_loss"] = round(losses["pnl"].mean(), 2) if len(losses) > 0 else 0
    metrics["total_pnl"] = round(entry_log["pnl"].sum(), 2)
    metrics["avg_pnl_pct"] = round(entry_log["pnl_pct"].mean(), 2)

    pf = compute_profit_factor(entry_log["pnl"])
    metrics["profit_factor"] = round(min(pf, 999.99), 2)

    if len(trade_log) != len(entry_log):
        leg_wins = trade_log[trade_log["pnl"] > 0]
        leg_losses = trade_log[trade_log["pnl"] < 0]
        leg_pf = compute_profit_factor(trade_log["pnl"])
        metrics["leg_total_trades"] = len(trade_log)
        metrics["leg_winning_trades"] = len(leg_wins)
        metrics["leg_losing_trades"] = len(leg_losses)
        metrics["leg_win_rate"] = round(len(leg_wins) / len(trade_log) * 100, 2)
        metrics["leg_avg_win"] = (
            round(leg_wins["pnl"].mean(), 2) if len(leg_wins) > 0 else 0
        )
        metrics["leg_avg_loss"] = (
            round(leg_losses["pnl"].mean(), 2) if len(leg_losses) > 0 else 0
        )
        metrics["leg_avg_pnl_pct"] = round(trade_log["pnl_pct"].mean(), 2)
        metrics["leg_profit_factor"] = round(min(leg_pf, 999.99), 2)

    pnl_pcts = entry_log["pnl_pct"].values / 100.0
    trade_inputs = _trade_sharpe_inputs(pnl_pcts)

    if trade_inputs.raw_sr is not None:
        metrics["psr"] = _psr(
            trade_inputs.raw_sr,
            trade_inputs.n_observations,
            trade_inputs.skewness,
            trade_inputs.kurtosis,
        )

    if "exit_reason" in trade_log.columns:
        metrics["exit_reasons"] = trade_log["exit_reason"].value_counts().to_dict()

    if not equity_curve.empty and "equity" in equity_curve.columns:
        equity = equity_curve["equity"]

        returns = _compute_monthly_returns(equity)

        metrics["sharpe_ratio"] = _sharpe(returns, annualize=True)
        metrics["sortino_ratio"] = _sortino(returns)

        metrics["max_drawdown_pct"] = round(compute_drawdown_pct(equity).min() * 100, 2)

        metrics["final_equity"] = round(equity.iloc[-1], 2)
        metrics["total_return_pct"] = round(
            (equity.iloc[-1] / equity.iloc[0] - 1) * 100, 2
        )

        equity_span_days = max(
            (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / 86400.0,
            1.0,
        )
        total_return_frac = equity.iloc[-1] / equity.iloc[0] - 1.0
        # An account that lost everything has no compound rate.
        annualized_return_pct = (
            round(
                ((1.0 + total_return_frac) ** (365.0 / equity_span_days) - 1.0) * 100,
                2,
            )
            if total_return_frac > -1.0
            else None
        )
        metrics["annualized_return_pct"] = annualized_return_pct

        mdd = metrics.get("max_drawdown_pct", 0)
        if annualized_return_pct is None:
            metrics["calmar_ratio"] = None
        elif mdd < 0:
            metrics["calmar_ratio"] = round(annualized_return_pct / abs(mdd), 2)
        elif annualized_return_pct > 0:
            metrics["calmar_ratio"] = float("inf")
        else:
            metrics["calmar_ratio"] = 0.0

        if len(pnl_pcts) >= 2:
            duration = equity_curve.index[-1] - equity_curve.index[0]
            days = max(duration.total_seconds() / 86400.0, 1.0)
            trades_per_year = len(pnl_pcts) * (365.0 / days)
            metrics["trades_per_year"] = round(trades_per_year, 1)

            std_pnl = pnl_pcts.std()
            if std_pnl > 0:
                annualized_raw_sr = pnl_pcts.mean() / std_pnl
                metrics["trade_sharpe"] = round(
                    annualized_raw_sr * np.sqrt(trades_per_year), 2
                )

        if benchmark_prices is not None and not benchmark_prices.empty:
            benchmark_returns = _compute_monthly_returns(benchmark_prices)
            capm = _capm_metrics(returns, benchmark_returns)
            metrics.update(capm)

    return metrics


def compute_buy_hold_benchmark(
    price_series: pd.Series,
    initial_capital: float,
    strategy_final_equity: float,
    first_trade_price: float = None,
    *,
    rounding: bool = True,
) -> dict:
    """Compute buy-and-hold benchmark matching TradingView's methodology.

    TV defines B&H as: invest entire initial capital at the close of the bar
    where the strategy's first trade fires (same process_orders_on_close fill),
    hold until the last bar close of the test period.

    Parameters
    ----------
    price_series : Close price series over the trading period (must have >= 2 bars).
    initial_capital : Initial portfolio value (e.g. 100_000).
    strategy_final_equity : Strategy's final equity for outperformance calculation.
    first_trade_price : Entry price of the strategy's first trade. If None, falls
        back to the first bar's close price.

    Returns
    -------
    dict with bh_return_usd, bh_return_pct, bh_outperformance_usd.
    """
    if price_series.empty or len(price_series) < 2:
        return {}

    start_price = (
        first_trade_price
        if first_trade_price is not None
        else float(price_series.iloc[0])
    )
    end_price = float(price_series.iloc[-1])

    shares = initial_capital / start_price
    bh_pnl = shares * (end_price - start_price)
    bh_pct = (end_price / start_price - 1) * 100
    outperformance = strategy_final_equity - (initial_capital + bh_pnl)

    return {
        "bh_return_usd": round(bh_pnl, 2) if rounding else bh_pnl,
        "bh_return_pct": round(bh_pct, 2) if rounding else bh_pct,
        "bh_outperformance_usd": round(outperformance, 2)
        if rounding
        else outperformance,
    }


def print_metrics(metrics: dict):
    """Pretty-print backtest metrics."""
    print("\n" + "=" * 50)
    print("BACKTEST RESULTS")
    print("=" * 50)
    for key, value in metrics.items():
        if key == "exit_reasons":
            print(f"\nExit Reasons:")
            for reason, count in value.items():
                print(f"  {reason}: {count}")
        else:
            print(f"  {key}: {'N/A' if value is None else value}")
    print("=" * 50)


def print_benchmark(bh: dict):
    """Pretty-print buy-and-hold benchmark comparison."""
    if not bh:
        return
    print("\n" + "=" * 50)
    print("BENCHMARK COMPARISON (Buy & Hold)")
    print("=" * 50)
    sign = "+" if bh["bh_return_usd"] >= 0 else ""
    print(
        f"  Buy & Hold Return:      {sign}{bh['bh_return_usd']:,.2f} USD  ({sign}{bh['bh_return_pct']:.2f}%)"
    )
    sign_out = "+" if bh["bh_outperformance_usd"] >= 0 else ""
    print(f"  Strategy Outperformance:{sign_out}{bh['bh_outperformance_usd']:,.2f} USD")
    print("=" * 50)


def save_report_md(
    metrics: dict,
    config: dict,
    data_range: str,
    save_path: str,
    bh: dict = None,
    entry_fill_stats: dict = None,
):
    lines = [
        "# Backtest Report",
        "",
        f"**Data Range:** {data_range}",
        f"**Trade Mode:** {config.get('strategy', {}).get('trade_mode', 'N/A')}",
        f"**Initial Capital:** ${config.get('strategy', {}).get('initial_capital', 10_000):,.0f}",
        "",
    ]

    if entry_fill_stats and entry_fill_stats.get("entry_attempts"):
        attempts = entry_fill_stats["entry_attempts"]
        skipped = entry_fill_stats.get("entries_skipped_no_price", 0)
        guard_skipped = entry_fill_stats.get("entries_skipped_entry_guard", 0)
        rate = entry_fill_stats.get("skip_rate_pct", 0.0)
        lines += [
            "## Entry Fill Coverage",
            "",
            f"| Attempted entries | {attempts} |",
            "|---|---|",
            f"| Filled | {attempts - skipped - guard_skipped} |",
            f"| Skipped (strike not in options cache) | {skipped} |",
            f"| Skipped (entry guard) | {guard_skipped} |",
            f"| Skip rate | {rate:.1f}% |",
            "",
        ]
        if not entry_fill_stats.get("results_are_reportable", True):
            lines += [
                f"> **THESE RESULTS ARE NOT REPORTABLE.** {rate:.1f}% of entries were",
                "> dropped because strikes were missing. This can bias performance.",
                "> Rebuild the cache on a",
                "> strategy-independent strike grid before quoting any number below.",
                "",
            ]
        elif skipped:
            lines += [
                f"> {skipped} entries ({rate:.1f}%) were dropped on a cache miss and are",
                "> absent from every metric below.",
                "",
            ]

    lines += [
        "",
        "## Performance Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    metric_labels = {
        "total_trades": "Total Trades (per entry)",
        "winning_trades": "Winning Trades",
        "losing_trades": "Losing Trades",
        "win_rate": "Win Rate (%)",
        "avg_win": "Avg Win ($)",
        "avg_loss": "Avg Loss ($)",
        "total_pnl": "Total P&L ($)",
        "avg_pnl_pct": "Avg P&L (%)",
        "profit_factor": "Profit Factor",
        "trades_per_year": "Trades per Year",
        "trade_sharpe": "Trade-level Sharpe",
        "psr": "Probabilistic Sharpe (PSR)",
        "calmar_ratio": "Calmar Ratio",
        "beta": "Beta (vs Benchmark)",
        "jensen_alpha": "Jensen's Alpha (Monthly)",
        "correlation": "Correlation (vs Benchmark)",
        "treynor_ratio": "Treynor Ratio",
        "sharpe_ratio": "Sharpe Ratio (Annualized, assumes always-invested)",
        "sortino_ratio": "Sortino Ratio",
        "max_drawdown_pct": "Max Drawdown (%)",
        "final_equity": "Final Equity ($)",
        "total_return_pct": "Total Return (%)",
        "annualized_return_pct": "Annualized Return (%)",
    }

    leg_metric_labels = {
        "leg_total_trades": "Total Legs",
        "leg_winning_trades": "Winning Legs",
        "leg_losing_trades": "Losing Legs",
        "leg_win_rate": "Win Rate (%)",
        "leg_avg_win": "Avg Win ($)",
        "leg_avg_loss": "Avg Loss ($)",
        "leg_avg_pnl_pct": "Avg P&L (%)",
        "leg_profit_factor": "Profit Factor",
    }

    for key, label in metric_labels.items():
        if key in metrics:
            val = metrics[key]
            if val is None:
                lines.append(f"| {label} | N/A |")
            elif isinstance(val, float):
                lines.append(f"| {label} | {val:,.2f} |")
            else:
                lines.append(f"| {label} | {val} |")

    if "leg_total_trades" in metrics:
        lines += [
            "",
            "## Leg-Level Detail (secondary — scale-out legs, not entries)",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ]
        for key, label in leg_metric_labels.items():
            if key in metrics:
                val = metrics[key]
                if val is None:
                    lines.append(f"| {label} | N/A |")
                elif isinstance(val, float):
                    lines.append(f"| {label} | {val:,.2f} |")
                else:
                    lines.append(f"| {label} | {val} |")

    if "exit_reasons" in metrics:
        lines += [
            "",
            "## Exit Reasons",
            "",
            "| Reason | Count |",
            "|--------|-------|",
        ]
        for reason, count in metrics["exit_reasons"].items():
            lines.append(f"| {reason} | {count} |")

    if bh:
        sign = "+" if bh["bh_return_usd"] >= 0 else ""
        sign_out = "+" if bh["bh_outperformance_usd"] >= 0 else ""
        lines += [
            "",
            "## Benchmark Comparison (Buy & Hold)",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Buy & Hold Return | {sign}{bh['bh_return_usd']:,.2f} USD ({sign}{bh['bh_return_pct']:.2f}%) |",
            f"| Strategy Outperformance | {sign_out}{bh['bh_outperformance_usd']:,.2f} USD |",
        ]

    sig_system = config.get("strategy", {}).get("signal_system", "column")
    lines += [
        "",
        "## Strategy Config",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Signal System | {sig_system} |",
    ]
    lines += [
        f"| TP / SL | {config.get('exits', {}).get('profit_target_pct')}% / {config.get('exits', {}).get('stop_loss_pct')}% |",
        f"| Position Sizing | {config.get('position', {}).get('sizing_mode', 'fixed')} @ {config.get('position', {}).get('sizing_pct', 'N/A')}% |",
        "",
        "## Charts",
        "",
    ]

    lines += [
        "![Equity Curve](equity_curve.png)",
        "![Drawdown](drawdown.png)",
        "![Signals](signals.png)",
    ]

    with open(save_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Report saved to %s", save_path)


def save_config_snapshot(config: dict, path: str):
    """Dump full config YAML alongside results."""
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    logger.info("Config snapshot saved to %s", path)
