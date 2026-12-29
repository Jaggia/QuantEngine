"""Within-session volatility states for backtest option contract allocation."""

from __future__ import annotations

import numpy as np

import pandas as pd


from src.utils.config_schema import VolRegimeSizingSection


def filter_volatility(data, settings):
    """Example filter using only completed sessions and explicit user inputs."""
    window = settings.get("vol_gate_window_days")
    threshold = settings.get("vol_gate_threshold_pct")
    if (
        not isinstance(window, int)
        or window < 2
        or threshold is None
        or not np.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("Specify a volatility window and a nonnegative threshold")
    close = data.close.resample("1D").last().dropna()
    daily = close.pct_change(fill_method=None).rolling(window).std().shift(1)
    data["daily_vol"] = daily.reindex(data.index, method="ffill")
    data["vol_allowed"] = data.daily_vol.le(threshold / 100)
    return data


def compute_sizing_regimes(
    bars: pd.DataFrame, config: VolRegimeSizingSection
) -> pd.Series:
    """Return completed-bar states, excluding premarket from rolling histories.

    Windows count supplied bars. Naive
    timestamps follow the engine convention of New York local time. The caller
    must select a completed bar, never the entry bar's unfinished OHLC.
    """
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("vol_regime requires sorted, unique bar timestamps")
    local = bars.copy()
    local.index = (
        local.index.tz_localize("America/New_York")
        if local.index.tz is None
        else local.index.tz_convert("America/New_York")
    )
    local = local.between_time("09:30", "16:00", inclusive="left")
    local["session"] = local.index.date
    # Illustrative classification by relative range versus previous ranges.
    spread = (local.high - local.low) / local.close.replace(0, np.nan)
    sessions = local["session"]
    current = spread.groupby(sessions).transform(
        lambda x: x.rolling(config.window).mean()
    )
    reference = current.groupby(sessions).transform(
        lambda x: x.shift().expanding(min_periods=config.min_prior).mean()
    )
    state = pd.Series("MID", index=local.index, dtype=object)
    state[current < reference] = "LOW"
    state[current > reference] = "HIGH"
    state = state.where(current.notna() & reference.notna())

    out = state.reindex(
        bars.index.tz_localize("America/New_York")
        if bars.index.tz is None
        else bars.index.tz_convert("America/New_York")
    )
    out.index = bars.index
    return out
