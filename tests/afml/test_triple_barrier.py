import numpy as np
import pandas as pd
import pytest

from src.afml.triple_barrier import apply_triple_barrier, label_all_bars


def _series(values):
    index = pd.date_range("2025-01-02 09:30", periods=len(values), freq="5min")
    return pd.Series(values, index=index, dtype=float)


def test_apply_triple_barrier_detects_intrabar_high_when_close_does_not_cross():
    close = _series([100.0, 100.2, 100.1])
    high = _series([100.0, 101.2, 100.3])
    low = _series([100.0, 99.9, 99.8])
    events = pd.DataFrame({"t_start": [close.index[0]], "t_vertical": [close.index[2]]})
    target = pd.Series(0.005, index=close.index)

    result = apply_triple_barrier(
        close, events, pt_sl=(1.0, 1.0), target=target, high=high, low=low
    )

    assert result.iloc[0]["label"] == 1
    assert result.iloc[0]["t_hit"] == close.index[1]


def test_label_all_bars_assumes_lower_barrier_first_when_both_hit_same_bar():
    close = _series([100.0, 100.0, 100.0])
    high = _series([100.0, 102.0, 100.0])
    low = _series([100.0, 98.0, 100.0])
    vol = pd.Series(0.01, index=close.index)

    result = label_all_bars(
        close, vol, pt_sl=(1.0, 1.0), num_bars=2, high=high, low=low
    )

    assert result.iloc[0]["label"] == -1


def test_label_all_bars_vertical_hit_is_zero_with_terminal_direction_separate():
    close = _series([100.0, 100.1, 100.2])
    vol = pd.Series(0.10, index=close.index)

    result = label_all_bars(close, vol, num_bars=2)

    assert result.iloc[0]["label"] == 0
    assert result.iloc[0]["terminal_return_sign"] == 1


def test_label_all_bars_scales_per_bar_volatility_to_vertical_horizon():
    close = _series([100.0, 101.5, 100.5, 100.4, 100.2, 100.1])
    vol = pd.Series(0.01, index=close.index)

    result = label_all_bars(close, vol, pt_sl=(1.0, 1.0), num_bars=4)

    assert result.iloc[0]["label"] == 0


def test_label_all_bars_rejects_misaligned_high_low_data():
    close = _series([100.0, 100.1, 100.2])
    vol = pd.Series(0.01, index=close.index)
    high = pd.Series([101.0, 101.0])

    with pytest.raises(ValueError, match="same index"):
        label_all_bars(close, vol, num_bars=2, high=high)


def test_label_all_bars_omits_bars_without_volatility():
    close = _series([100.0, 90.0, 100.0, 100.0, 100.0])
    vol = pd.Series([float("nan"), float("nan"), 0.1, 0.1, 0.1], index=close.index)

    result = label_all_bars(close, vol, num_bars=2)

    assert list(result.index) == [close.index[2]]
