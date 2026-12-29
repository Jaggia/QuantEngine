from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.factory.conftest import make_bars
from src.factory import labels
from src.factory.labels import attach_event_labels, compute_raw_forward_returns


def _full_session(start="09:31", end="15:59", base_price=100.0):
    times = pd.date_range(
        f"2023-01-03 {start}", f"2023-01-03 {end}", freq="1min"
    ).strftime("%H:%M")
    return [
        (t, base_price + i, base_price + i, base_price + i, base_price + i, 100)
        for i, t in enumerate(times)
    ]


def test_exact_minute_forward_return_and_last_eligible_times():
    bars = make_bars({"2023-01-03": _full_session()})
    labels = compute_raw_forward_returns(bars, horizons=(15, 30, 45))
    idx = bars.set_index(bars["timestamp"].dt.strftime("%H:%M")).index

    pos_1544 = list(idx).index("15:44")
    pos_1545 = list(idx).index("15:45")
    assert np.isfinite(labels.loc[pos_1544, "ret_raw_15m"])
    assert np.isnan(labels.loc[pos_1545, "ret_raw_15m"])

    pos_1529 = list(idx).index("15:29")
    pos_1530 = list(idx).index("15:30")
    assert np.isfinite(labels.loc[pos_1529, "ret_raw_30m"])
    assert np.isnan(labels.loc[pos_1530, "ret_raw_30m"])

    pos_1514 = list(idx).index("15:14")
    pos_1515 = list(idx).index("15:15")
    assert np.isfinite(labels.loc[pos_1514, "ret_raw_45m"])
    assert np.isnan(labels.loc[pos_1515, "ret_raw_45m"])

    pos_931 = 0
    close_931 = bars.loc[pos_931, "close"]
    close_946 = bars.loc[list(idx).index("09:46"), "close"]
    assert np.isclose(
        labels.loc[pos_931, "ret_raw_15m"], (close_946 - close_931) / close_931
    )


def test_gap_in_intervening_bars_gives_nan():
    rows = _full_session(end="10:00")

    rows = [r for r in rows if r[0] != "09:40"]
    bars = make_bars({"2023-01-03": rows})
    labels = compute_raw_forward_returns(bars, horizons=(15,))
    idx = list(bars["timestamp"].dt.strftime("%H:%M"))

    pos_931 = idx.index("09:31")
    assert np.isnan(labels.loc[pos_931, "ret_raw_15m"])

    pos_941 = idx.index("09:41")
    assert np.isfinite(labels.loc[pos_941, "ret_raw_15m"])


def test_no_next_session_roll():

    bars = make_bars(
        {
            "2023-01-03": [("15:59", 100, 100, 100, 100, 10)],
            "2023-01-04": [
                ("09:31", 200, 200, 200, 200, 10),
                ("09:46", 201, 201, 201, 201, 10),
            ],
        }
    )
    labels = compute_raw_forward_returns(bars, horizons=(15,))
    assert np.isnan(labels.loc[0, "ret_raw_15m"])


def test_attach_event_labels_sign_alignment():
    bars = make_bars({"2023-01-03": _full_session(end="10:00")})
    raw = compute_raw_forward_returns(bars, horizons=(15,))
    events = pd.DataFrame(
        {"timestamp": [bars.loc[0, "timestamp"]], "direction": [-1.0]}, index=[0]
    )
    labeled = attach_event_labels(events, raw, horizons=(15,))
    assert np.isclose(labeled.loc[0, "ret_15m"], -1.0 * raw.loc[0, "ret_raw_15m"])


def test_nbo_event_return_uses_exact_next_open_and_horizon_close():
    bars = make_bars(
        {
            "2023-01-03": [
                ("10:00", 99, 101, 98, 100, 100),
                ("10:01", 110, 112, 109, 111, 100),
                ("10:02", 111, 115, 110, 114, 100),
                ("10:03", 114, 122, 113, 120, 100),
            ]
        }
    )

    result = labels.nbo_event_return(
        bars, bars.loc[0, "timestamp"], horizon_minutes=2, direction=1.0
    )

    assert np.isclose(result, (120.0 - 110.0) / 110.0)


def test_nbo_event_return_missing_exit_bar_is_nan():
    bars = make_bars(
        {
            "2023-01-03": [
                ("10:00", 100, 101, 99, 100, 100),
                ("10:01", 101, 102, 100, 101, 100),
                ("10:02", 102, 103, 101, 102, 100),
            ]
        }
    )

    result = labels.nbo_event_return(
        bars, bars.loc[0, "timestamp"], horizon_minutes=2, direction=1.0
    )

    assert np.isnan(result)


def test_nbo_event_return_applies_direction_sign():
    bars = make_bars(
        {
            "2023-01-03": [
                ("10:00", 100, 101, 99, 100, 100),
                ("10:01", 110, 112, 109, 111, 100),
                ("10:02", 111, 115, 110, 114, 100),
                ("10:03", 114, 122, 113, 120, 100),
            ]
        }
    )
    signal_ts = bars.loc[0, "timestamp"]

    long_return = labels.nbo_event_return(bars, signal_ts, 2, 1.0)
    short_return = labels.nbo_event_return(bars, signal_ts, 2, -1.0)

    assert np.isclose(short_return, -long_return)


def test_nbo_event_return_requires_next_bar_at_exactly_one_minute():
    exact = make_bars(
        {
            "2023-01-03": [
                ("10:00", 100, 101, 99, 100, 100),
                ("10:01", 105, 106, 104, 105, 100),
                ("10:02", 106, 108, 105, 107, 100),
                ("10:03", 107, 111, 106, 110, 100),
            ]
        }
    )
    gapped = exact.drop(index=1).reset_index(drop=True)

    exact_result = labels.nbo_event_return(exact, exact.loc[0, "timestamp"], 2, 1.0)
    gapped_result = labels.nbo_event_return(gapped, gapped.loc[0, "timestamp"], 2, 1.0)

    assert np.isclose(exact_result, (110.0 - 105.0) / 105.0)
    assert np.isnan(gapped_result)


def test_nbo_event_return_rejects_missing_price_columns():
    bars = make_bars(
        {
            "2023-01-03": [
                ("10:00", 100, 101, 99, 100, 100),
                ("10:01", 101, 102, 100, 101, 100),
            ]
        }
    ).drop(columns="open")

    with pytest.raises(ValueError, match="missing required columns.*open"):
        labels.nbo_event_return(bars, bars.loc[0, "timestamp"], 1, 1.0)


def test_compute_nbo_forward_returns_matches_scalar_helper_for_all_bars():
    bars = make_bars(
        {
            "2023-01-03": [
                ("10:00", 100, 101, 99, 100, 100),
                ("10:01", 105, 106, 104, 105, 100),
                ("10:02", 106, 108, 105, 107, 100),
                ("10:03", 107, 111, 106, 110, 100),
            ]
        }
    )

    result = labels.compute_nbo_forward_returns(bars, horizons=(2,))

    expected = labels.nbo_event_return(bars, bars.loc[0, "timestamp"], 2, 1.0)
    assert np.isclose(result.loc[0, "ret_raw_nbo_2m"], expected)
    assert np.isnan(result.loc[1, "ret_raw_nbo_2m"])
