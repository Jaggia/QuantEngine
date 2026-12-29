"""
Triple-Barrier Labeling (AFML Chapter 3).

Labels each bar by which barrier is hit first:
  +1 = upper (profit-taking) barrier
  -1 = lower (stop-loss) barrier
   0 = vertical (time) barrier

Barriers are set DYNAMICALLY using rolling volatility, not fixed %.
This adapts to regime changes automatically.
"""

import numpy as np
import pandas as pd


def compute_daily_volatility(close: pd.Series, span: int = 100) -> pd.Series:
    """
    Compute EWMA of daily returns as volatility estimate.
    Uses 5-min returns grouped by day, takes std of intraday returns,
    then smooths with EWMA.

    For 5-min bars: group by trading day, compute std of log returns.
    """
    log_returns = np.log(close / close.shift(1))

    daily_vol = log_returns.groupby(log_returns.index.date).std()
    daily_vol = pd.Series(daily_vol.values, index=pd.to_datetime(daily_vol.index))

    daily_vol = daily_vol.ewm(span=span, min_periods=10).mean()
    return daily_vol


def compute_intraday_volatility(close: pd.Series, span: int = 50) -> pd.Series:
    """
    EWMA of 5-min log returns — per-bar volatility estimate.
    """
    log_returns = np.log(close / close.shift(1))
    vol = log_returns.ewm(span=span, min_periods=10).std()
    return vol


def apply_triple_barrier(
    close: pd.Series,
    events: pd.DataFrame,
    pt_sl: tuple = (1.0, 1.0),
    target: pd.Series = None,
    high: pd.Series = None,
    low: pd.Series = None,
) -> pd.DataFrame:
    """
    Apply triple-barrier method to a subset of bars.

    Parameters
    ----------
    close : pd.Series of close prices (DatetimeIndex)
    events : DataFrame with columns:
        - 't_start': entry time (index)
        - 't_vertical': vertical barrier time (when time expires)
    pt_sl : (upper_width, lower_width) in units of `target` volatility
    target : pd.Series of volatility at each entry time
    high, low : optional intrabar extremes. If omitted, close is used.

    Returns
    -------
    DataFrame with 't_start', 't_vertical', 'label', 't_hit'
    """
    high = close if high is None else high
    low = close if low is None else low
    if not high.index.equals(close.index) or not low.index.equals(close.index):
        raise ValueError("close, high, and low must have the same index")

    results = []

    for _, row in events.iterrows():
        t0 = row["t_start"]
        t1 = row["t_vertical"]

        if t0 not in close.index or t1 not in close.index:
            continue

        entry_price = close.loc[t0]
        sigma = target.loc[t0] if target is not None else 0.01

        path = close.loc[t0:t1].iloc[1:]
        horizon_bars = max(len(path), 1)
        horizon_sigma = sigma * np.sqrt(horizon_bars)
        upper = entry_price * (1 + pt_sl[0] * horizon_sigma)
        lower = entry_price * (1 - pt_sl[1] * horizon_sigma)

        label = 0
        t_hit = t1
        for timestamp in path.index:
            lower_hit = low.loc[timestamp] <= lower
            upper_hit = high.loc[timestamp] >= upper

            if lower_hit:
                label = -1
                t_hit = timestamp
                break
            if upper_hit:
                label = 1
                t_hit = timestamp
                break

        terminal_return = (close.loc[t1] / entry_price) - 1
        terminal_return_sign = int(np.sign(terminal_return))
        realized_return = (close.loc[t_hit] / entry_price) - 1

        results.append(
            {
                "t_start": t0,
                "t_vertical": t1,
                "label": label,
                "t_hit": t_hit,
                "entry_price": entry_price,
                "exit_price": close.loc[t_hit]
                if t_hit in close.index
                else close.loc[t1],
                "return": realized_return,
                "terminal_return_sign": terminal_return_sign,
            }
        )

    return pd.DataFrame(results).set_index("t_start")


def _barrier_scan(highs, lows, closes, upper_levels, lower_levels, vertical_idx):
    """
    Label each bar by the first barrier touched within the horizon.
    highs, lows, closes: 1D OHLC arrays for the full series
    upper_levels, lower_levels: 1D arrays of barrier levels
    vertical_idx: number of bars to scan forward (same for all)
    """
    n = len(closes)
    labels = np.zeros(n, dtype=np.int8)
    hit_indices = np.full(n, -1, dtype=np.int64)

    for i in range(n - vertical_idx):
        upper = upper_levels[i]
        lower = lower_levels[i]
        end = i + vertical_idx

        for j in range(i + 1, end + 1):
            if j >= n:
                break

            if lows[j] <= lower:
                labels[i] = -1
                hit_indices[i] = j
                break
            elif highs[j] >= upper:
                labels[i] = 1
                hit_indices[i] = j
                break
        else:
            labels[i] = 0
            hit_indices[i] = end

    return labels, hit_indices


def label_all_bars(
    close: pd.Series,
    vol: pd.Series,
    pt_sl: tuple = (2.0, 2.0),
    num_bars: int = 78,
    sample: str = "all",
    high: pd.Series = None,
    low: pd.Series = None,
) -> pd.DataFrame:
    """
    Label ALL bars (or a sample) using triple-barrier method.

    Parameters
    ----------
    close : pd.Series of close prices
    vol : pd.Series of per-bar volatility (from compute_intraday_volatility)
    pt_sl : (upper, lower) multipliers on volatility
    num_bars : vertical barrier in number of bars
    sample : 'all' to label every bar, 'cusum' for CUSUM sampling

    Returns
    -------
    DataFrame indexed by timestamp with 'label', 't1' (hit time), 'ret'.
    Bars without a finite volatility (such as its warm-up) have no barriers and
    are omitted.
    """
    high = close if high is None else high
    low = close if low is None else low
    if not high.index.equals(close.index) or not low.index.equals(close.index):
        raise ValueError("close, high, and low must have the same index")
    if num_bars < 1:
        raise ValueError("num_bars must be positive")

    prices = close.values.astype(np.float64)
    highs = high.values.astype(np.float64)
    lows = low.values.astype(np.float64)
    vols = vol.reindex(close.index).ffill().values.astype(np.float64)

    horizon_vols = vols * np.sqrt(num_bars)
    upper_levels = prices * (1 + pt_sl[0] * horizon_vols)
    lower_levels = prices * (1 - pt_sl[1] * horizon_vols)

    n = len(prices)
    labels = np.zeros(n, dtype=np.int8)
    t1_indices = np.full(n, -1, dtype=np.int64)

    for i in range(n - num_bars):
        upper = upper_levels[i]
        lower = lower_levels[i]
        end = min(i + num_bars, n - 1)

        found = False
        for j in range(i + 1, end + 1):
            if lows[j] <= lower:
                labels[i] = -1
                t1_indices[i] = j
                found = True
                break
            elif highs[j] >= upper:
                labels[i] = 1
                t1_indices[i] = j
                found = True
                break

        if not found:
            labels[i] = 0
            t1_indices[i] = end

    timestamps = close.index
    result = pd.DataFrame(
        {
            "label": labels[: n - num_bars],
            "t1_idx": t1_indices[: n - num_bars],
            "entry_price": prices[: n - num_bars],
        },
        index=timestamps[: n - num_bars],
    )

    valid = (result["t1_idx"] >= 0) & np.isfinite(vols[: n - num_bars])
    result = result[valid].copy()
    result["exit_price"] = prices[result["t1_idx"].values]
    result["t1"] = timestamps[result["t1_idx"].values]
    result["ret"] = (result["exit_price"] / result["entry_price"]) - 1
    result["terminal_return_sign"] = np.sign(result["ret"]).astype(np.int8)

    result = result.drop(columns=["t1_idx", "entry_price", "exit_price"])

    return result
