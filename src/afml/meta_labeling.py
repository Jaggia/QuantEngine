import numpy as np
import pandas as pd


def _to_utc_naive(values):
    converted = pd.to_datetime(values, utc=True)
    if isinstance(converted, pd.Series):
        return converted.dt.tz_localize(None)
    return converted.tz_localize(None)


def build_meta_features(
    trades: pd.DataFrame,
    indicators: pd.DataFrame,
    strike_selection_type: str,
) -> pd.DataFrame:
    """Build trade features from the last fully completed left-labeled bar."""
    if not isinstance(indicators.index, pd.DatetimeIndex):
        raise TypeError("indicators must have a DatetimeIndex")
    if not indicators.index.is_monotonic_increasing:
        raise ValueError("indicators index must be sorted")

    market_data = indicators.copy()
    market_data.index = _to_utc_naive(market_data.index)
    rows = []
    for _, trade in trades.iterrows():
        entry = _to_utc_naive(pd.DatetimeIndex([trade["entry_time"]]))[0]
        # Session clock features use New York time; naive entries are read as such.
        local = pd.Timestamp(trade["entry_time"])
        if local.tzinfo is not None:
            local = local.tz_convert("America/New_York")
        exit_time = _to_utc_naive(pd.DatetimeIndex([trade["exit_time"]]))[0]

        idx = market_data.index.searchsorted(entry, side="left") - 1
        if idx < 0:
            continue

        market = market_data.iloc[idx]
        row = market.to_dict()
        row.update(
            {
                "dte": trade["dte"],
                "direction_long": int(trade["direction"] == "long"),
                "strike_selection_type": trade.get(
                    "strike_selection_type", strike_selection_type
                ),
                "entry_hour": local.hour,
                "entry_minute": local.minute,
                "day_of_week": local.dayofweek,
                "minutes_from_open": (local.hour - 9) * 60 + local.minute - 30,
                "label": trade["label"],
                "pnl": trade["pnl"],
                "exit_reason": trade["exit_reason"],
                "entry_time": entry,
                "exit_time": exit_time,
                "entry_date": entry.normalize(),
                "feature_bar_time": market_data.index[idx],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def grouped_walk_forward_splits(entry_times, exit_times, n_splits=5):
    """Yield purged expanding-window splits grouped by entry timestamp."""
    entries = pd.DatetimeIndex(pd.to_datetime(entry_times))
    exits = pd.DatetimeIndex(pd.to_datetime(exit_times))
    if len(entries) != len(exits):
        raise ValueError("entry_times and exit_times must have the same length")
    if n_splits < 1:
        raise ValueError("n_splits must be positive")

    unique_entries = pd.DatetimeIndex(entries.unique()).sort_values()
    if len(unique_entries) < n_splits + 1:
        raise ValueError("Need at least n_splits + 1 unique entry timestamps")

    blocks = np.array_split(unique_entries, n_splits + 1)
    for fold in range(1, len(blocks)):
        train_groups = unique_entries[unique_entries < blocks[fold][0]]
        test_groups = blocks[fold]
        train_idx = np.flatnonzero(entries.isin(train_groups))
        test_idx = np.flatnonzero(entries.isin(test_groups))

        test_start = entries[test_idx].min()
        test_end = exits[test_idx].max()
        overlaps = (entries[train_idx] <= test_end) & (exits[train_idx] >= test_start)
        yield train_idx[~np.asarray(overlaps)], test_idx
