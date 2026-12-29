import pandas as pd

from src.afml.meta_labeling import build_meta_features, grouped_walk_forward_splits


def _trade(entry, exit_time, dte=1):
    return {
        "entry_time": entry,
        "exit_time": exit_time,
        "direction": "long",
        "dte": dte,
        "label": 1,
        "pnl": 25.0,
        "exit_reason": "profit_target",
        "entry_price": 1.25,
        "delta": 0.4,
        "gamma": 0.1,
        "theta": -0.2,
        "vega": 0.08,
    }


def test_build_meta_features_uses_strictly_previous_left_labeled_bar():
    index = pd.date_range("2025-01-02 09:30", periods=3, freq="5min")
    indicators = pd.DataFrame({"ret_1": [10.0, 20.0, 30.0]}, index=index)
    trades = pd.DataFrame([_trade(index[1], index[2])])

    result = build_meta_features(trades, indicators, strike_selection_type="1_OTM")

    assert result.loc[0, "ret_1"] == 10.0
    assert result.loc[0, "feature_bar_time"] == index[0]


def test_build_meta_features_excludes_realized_fill_and_entry_greeks():
    index = pd.date_range("2025-01-02 09:30", periods=3, freq="5min")
    indicators = pd.DataFrame({"ret_1": [10.0, 20.0, 30.0]}, index=index)
    trades = pd.DataFrame([_trade(index[1], index[2])])

    result = build_meta_features(trades, indicators, strike_selection_type="1_OTM")

    assert "entry_price" not in result
    assert not {"entry_delta", "entry_gamma", "entry_theta", "entry_vega"} & set(result)
    assert result.loc[0, "direction_long"] == 1
    assert result.loc[0, "dte"] == 1
    assert result.loc[0, "strike_selection_type"] == "1_OTM"


def test_grouped_walk_forward_uses_only_past_non_overlapping_groups():
    entry = pd.to_datetime(
        [
            "2025-01-01 10:00",
            "2025-01-01 10:00",
            "2025-01-02 10:00",
            "2025-01-03 10:00",
            "2025-01-04 10:00",
            "2025-01-05 10:00",
        ]
    )
    exit_time = pd.to_datetime(
        [
            "2025-01-01 11:00",
            "2025-01-01 11:00",
            "2025-01-04 11:00",
            "2025-01-03 11:00",
            "2025-01-04 11:00",
            "2025-01-05 11:00",
        ]
    )

    splits = list(grouped_walk_forward_splits(entry, exit_time, n_splits=2))

    assert len(splits) == 2
    for train_idx, test_idx in splits:
        assert entry[train_idx].max() < entry[test_idx].min()
        assert set(entry[train_idx]).isdisjoint(set(entry[test_idx]))
        assert not (
            (entry[train_idx] <= exit_time[test_idx].max())
            & (exit_time[train_idx] >= entry[test_idx].min())
        ).any()


def test_grouped_walk_forward_rejects_mismatched_interval_lengths():
    entry = pd.to_datetime(["2025-01-01", "2025-01-02"])
    exit_time = pd.to_datetime(["2025-01-01"])

    try:
        list(grouped_walk_forward_splits(entry, exit_time, n_splits=2))
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("Expected mismatched intervals to raise ValueError")


def test_session_features_use_new_york_time():
    rows = []
    for day in ("2025-01-02", "2025-07-02"):
        entry = pd.Timestamp(f"{day} 09:40", tz="America/New_York")
        rows.append(_trade(entry, entry + pd.Timedelta(minutes=5)))
    index = pd.DatetimeIndex(
        [row["entry_time"] - pd.Timedelta(minutes=5) for row in rows]
    )
    result = build_meta_features(
        pd.DataFrame(rows), pd.DataFrame({"x": [1.0, 2.0]}, index=index), "ATM"
    )
    assert list(result["minutes_from_open"]) == [10, 10]
    assert list(result["entry_hour"]) == [9, 9]
