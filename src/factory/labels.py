"""Session-safe, gap-safe exact-minute forward return labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_HORIZONS = (15, 30, 45)


def nbo_event_return(
    bars: pd.DataFrame,
    signal_ts: pd.Timestamp,
    horizon_minutes: int,
    direction: float,
) -> float:
    """Signal-aligned return from the exact next-minute open to horizon close.

    Both price observations must exist exactly within the signal's session:
    entry at ``signal_ts + 1 minute`` and exit ``horizon_minutes`` later.
    Missing/duplicate clock bars, a zero
    entry open, or a non-finite direction produces ``NaN``.
    """
    required = {"timestamp", "session", "open", "close"}
    missing = sorted(required.difference(bars.columns))
    if missing:
        raise ValueError(f"bars missing required columns: {missing}")
    if horizon_minutes < 1:
        raise ValueError("horizon_minutes must be at least 1")

    signal_ts = pd.Timestamp(signal_ts)
    signal_rows = bars.loc[bars["timestamp"] == signal_ts]
    if len(signal_rows) != 1 or not np.isfinite(direction):
        return np.nan

    session = signal_rows.iloc[0]["session"]
    session_bars = bars.loc[bars["session"] == session]
    entry_rows = session_bars.loc[
        session_bars["timestamp"] == signal_ts + pd.Timedelta(minutes=1)
    ]
    exit_ts = signal_ts + pd.Timedelta(minutes=horizon_minutes + 1)
    exit_rows = session_bars.loc[session_bars["timestamp"] == exit_ts]
    if len(entry_rows) != 1 or len(exit_rows) != 1:
        return np.nan

    expected_timestamps = pd.date_range(
        signal_ts + pd.Timedelta(minutes=1), exit_ts, freq="1min"
    )
    observed = session_bars.loc[
        session_bars["timestamp"].isin(expected_timestamps), "timestamp"
    ]
    if len(observed) != len(expected_timestamps) or observed.nunique() != len(
        expected_timestamps
    ):
        return np.nan

    entry_open = float(entry_rows.iloc[0]["open"])
    exit_close = float(exit_rows.iloc[0]["close"])
    if not np.isfinite(entry_open) or entry_open == 0.0 or not np.isfinite(exit_close):
        return np.nan
    return float(direction) * (exit_close - entry_open) / entry_open


def compute_nbo_forward_returns(
    bars: pd.DataFrame, horizons: tuple[int, ...] = DEFAULT_HORIZONS
) -> pd.DataFrame:
    """Unsigned all-bar NBO returns for event and matched-control construction."""
    required = {"timestamp", "session", "open", "close"}
    missing = sorted(required.difference(bars.columns))
    if missing:
        raise ValueError(f"bars missing required columns: {missing}")
    if any(horizon < 1 for horizon in horizons):
        raise ValueError("horizons must contain only positive minute counts")

    n = len(bars)
    timestamps = bars["timestamp"].to_numpy()
    sessions = bars["session"].to_numpy()
    opens = bars["open"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    out = {horizon: np.full(n, np.nan) for horizon in horizons}

    start = 0
    for end in range(1, n + 1):
        if end < n and sessions[end] == sessions[start]:
            continue
        contiguous_run = np.ones(end - start, dtype=int)
        for local_position in range(end - start - 2, -1, -1):
            position = start + local_position
            if pd.Timestamp(timestamps[position + 1]) == pd.Timestamp(
                timestamps[position]
            ) + pd.Timedelta(minutes=1):
                contiguous_run[local_position] = contiguous_run[local_position + 1] + 1
        for position in range(start, end):
            signal_ts = pd.Timestamp(timestamps[position])
            entry_position = position + 1
            if entry_position >= end or pd.Timestamp(
                timestamps[entry_position]
            ) != signal_ts + pd.Timedelta(minutes=1):
                continue
            entry_open = opens[entry_position]
            if not np.isfinite(entry_open) or entry_open == 0.0:
                continue
            for horizon in horizons:
                exit_position = position + horizon + 1
                if (
                    exit_position >= end
                    or contiguous_run[position - start] < horizon + 2
                ):
                    continue
                exit_close = closes[exit_position]
                if np.isfinite(exit_close):
                    out[horizon][position] = (exit_close - entry_open) / entry_open
        start = end

    return pd.DataFrame(
        {f"ret_raw_nbo_{horizon}m": out[horizon] for horizon in horizons},
        index=bars.index,
    )


def compute_raw_forward_returns(
    bars: pd.DataFrame, horizons: tuple[int, ...] = DEFAULT_HORIZONS
) -> pd.DataFrame:
    """RAW forward returns (C_{t+h}-C_t)/C_t for every bar, same-session only.

    A label at bar t and horizon h requires bar t+h (exact clock minutes) to
    exist in the SAME session with all h intervening 1-min bars present (no
    gaps). Otherwise NaN. Never rolls into the next session.
    """
    n = len(bars)
    closes = bars["close"].to_numpy(dtype=float)
    timestamps = bars["timestamp"].to_numpy()
    sessions = bars["session"].to_numpy()
    out = {h: np.full(n, np.nan) for h in horizons}

    start = 0
    for i in range(1, n + 1):
        if i == n or sessions[i] != sessions[start]:
            _fill_session_forward_returns(closes, timestamps, start, i, horizons, out)
            start = i

    return pd.DataFrame({f"ret_raw_{h}m": out[h] for h in horizons}, index=bars.index)


def _fill_session_forward_returns(
    closes: np.ndarray,
    timestamps: np.ndarray,
    start: int,
    end: int,
    horizons: tuple[int, ...],
    out: dict[int, np.ndarray],
) -> None:
    ts_to_pos = {timestamps[j]: j for j in range(start, end)}
    for h in horizons:
        delta = np.timedelta64(h, "m")
        for j in range(start, end):
            target_pos = ts_to_pos.get(timestamps[j] + delta)
            if target_pos is None or target_pos - j != h:
                continue
            out[h][j] = (closes[target_pos] - closes[j]) / closes[j]


def attach_event_labels(
    events: pd.DataFrame,
    raw_returns: pd.DataFrame,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Sign-align each event's raw forward return by its direction: R = d_e * raw_ret."""
    out = events.copy()
    for h in horizons:
        out[f"ret_{h}m"] = (
            out["direction"] * raw_returns.loc[out.index, f"ret_raw_{h}m"]
        )
    return out
