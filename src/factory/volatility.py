"""Yang-Zhang intraday RV estimator + expanding-window tercile regime."""

from __future__ import annotations

import numpy as np
import pandas as pd

TERCILE_LOW_PCT = 33.33
TERCILE_HIGH_PCT = 66.67


def compute_yang_zhang(
    bars: pd.DataFrame,
    window: int,
    min_periods: int,
    k: float,
) -> pd.Series:
    """Per-bar YZ sigma (per-sqrt-min, no annualization), reset per session.

    YZ^2_t = k * var(log(C/O)) + (1-k) * mean(RS_bar), with the variance (ddof=0)
    and the mean taken over the trailing `window` bars (current bar included).
    RS_bar is the Rogers-Satchell variance of one bar:
    RS_bar = log(H/O)*(log(H/O)-log(C/O)) + log(L/O)*(log(L/O)-log(C/O)).
    The overnight term is omitted intra-session.
    """
    log_ho = np.log(bars["high"] / bars["open"])
    log_lo = np.log(bars["low"] / bars["open"])
    log_co = np.log(bars["close"] / bars["open"])
    rs_bar = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

    session = bars["session"]
    var_o2c = log_co.groupby(session).transform(
        lambda s: s.rolling(window, min_periods=min_periods).var(ddof=0)
    )
    mean_rs = rs_bar.groupby(session).transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean().clip(lower=0)
    )
    yz2 = k * var_o2c + (1 - k) * mean_rs
    return np.sqrt(yz2)


def classify_expanding_tercile(
    yz: pd.Series,
    session: pd.Series,
    min_prior: int,
    low_pct: float = TERCILE_LOW_PCT,
    high_pct: float = TERCILE_HIGH_PCT,
) -> pd.Series:
    """Causal LOW/MID/HIGH regime from strictly-prior same-session finite YZ values.

    Percentile cut points use `np.percentile` linear interpolation on the prior
    reference set only (current bar's own YZ value is never in its reference
    set). Ties at a boundary fall into the upper bucket. Regime is NaN until
    `min_prior` finite prior observations have accumulated for the session, or
    if the current bar's own YZ is not finite.
    """
    yz_arr = yz.to_numpy()
    session_arr = session.to_numpy()
    n = len(yz_arr)
    regime = np.full(n, None, dtype=object)

    prev_session = None
    history: list[float] = []
    for i in range(n):
        if session_arr[i] != prev_session:
            history = []
            prev_session = session_arr[i]
        val = yz_arr[i]
        if len(history) >= min_prior and not np.isnan(val):
            p_low = np.percentile(history, low_pct)
            p_high = np.percentile(history, high_pct)
            if val < p_low:
                regime[i] = "LOW"
            elif val < p_high:
                regime[i] = "MID"
            else:
                regime[i] = "HIGH"
        if not np.isnan(val):
            history.append(val)

    return pd.Series(regime, index=yz.index)
