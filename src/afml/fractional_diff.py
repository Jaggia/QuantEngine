"""
Fractional Differencing (AFML Chapter 5).

Makes a price series stationary while preserving memory.

Standard differencing (d=1) makes series stationary but loses all memory.
Standard prices (d=0) retain all memory but are non-stationary.

Fractional differencing (0 < d < 1) finds the sweet spot:
- Stationary enough for ML (passes ADF test)
- Retains enough memory to be predictive

We use the FFD (Fractional Differencing with Fixed Window) approach.
"""

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


def get_weights_ffd(d: float, threshold: float = 1e-5) -> np.ndarray:
    """
    Compute weights for fractional differencing with fixed window.
    Stop when weights fall below threshold.
    """
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1])


def frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-5) -> pd.Series:
    """
    Fractional differencing with fixed window (FFD).
    Constant width window — skips early observations.
    """
    w = get_weights_ffd(d, threshold)
    width = len(w)
    n = len(series)

    if width >= n:
        raise ValueError(
            f"Window width ({width}) >= series length ({n}). "
            f"Try a smaller d or threshold."
        )

    values = series.values.astype(np.float64)
    output = np.full(n, np.nan)

    for i in range(width - 1, n):
        window = values[i - width + 1 : i + 1]

        if np.any(np.isnan(window)):
            continue
        output[i] = np.dot(w, window)

    return pd.Series(output, index=series.index)


def find_min_d(
    series: pd.Series,
    d_range: np.ndarray = None,
    threshold: float = 1e-5,
    significance: float = 0.01,
) -> tuple:
    """
    Find minimum d that makes the series stationary (passes ADF test).

    Returns (d_value, adf_pvalue, frac_diff_series)
    """
    if d_range is None:
        d_range = np.arange(0.0, 1.01, 0.1)

    for d in d_range:
        if d == 0:
            diffed = series.copy()
        else:
            try:
                diffed = frac_diff_ffd(series, d, threshold)
            except ValueError as exc:
                logger.warning("d=%.2f skipped: %s", d, exc)
                continue

        diffed = diffed.dropna()
        if len(diffed) < 100:
            continue

        try:
            adf_result = adfuller(diffed.values, maxlag=1, regression="c")
        except Exception:
            logger.exception("ADF failed for d=%.2f", d)
            raise
        pvalue = adf_result[1]
        logger.info(
            "d=%.2f: ADF p-value=%.6f (%s)",
            d,
            pvalue,
            "pass" if pvalue < significance else "fail",
        )

        if pvalue < significance:
            return d, pvalue, diffed

    logger.warning("No candidate d passed ADF; testing d=1.0 fallback")
    best_d = 1.0
    best_series = frac_diff_ffd(series, 1.0, threshold).dropna()
    try:
        best_adf = adfuller(best_series.values, maxlag=1, regression="c")
    except Exception:
        logger.exception("ADF failed for d=1.00 fallback")
        raise
    best_pvalue = float(best_adf[1])
    logger.info("d=1.00 fallback: ADF p-value=%.6f", best_pvalue)
    return best_d, best_pvalue, best_series


def build_fold_fracdiff_features(
    close: pd.Series,
    train_index,
    output_index,
    lags=(1, 2, 6, 12),
    d_range=None,
    threshold: float = 1e-5,
    significance: float = 0.05,
):
    """Fit ``d`` on training observations and build causal fold features."""
    train_close = close.reindex(pd.DatetimeIndex(train_index)).dropna()
    if train_close.empty:
        raise ValueError("Training index contains no close observations")

    training_daily_close = train_close.resample("D").last().dropna()
    d, pvalue, _ = find_min_d(
        training_daily_close,
        d_range=d_range,
        threshold=threshold,
        significance=significance,
    )

    frac = frac_diff_ffd(close, d, threshold=threshold)
    features = pd.DataFrame(index=pd.DatetimeIndex(output_index))
    features["fracdiff"] = frac.reindex(features.index)
    for lag in lags:
        features[f"fracdiff_lag{lag}"] = frac.shift(lag).reindex(features.index)
    return features, d, pvalue
