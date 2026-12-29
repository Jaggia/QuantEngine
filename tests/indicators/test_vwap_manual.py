import pandas as pd
import pytest
from src.indicators import compute_vwap


def test_vwap_manual_calculation():

    idx = pd.to_datetime(
        [
            "2025-01-02 09:30",
            "2025-01-02 09:35",
            "2025-01-03 09:30",
            "2025-01-03 09:35",
            "2025-01-03 09:40",
        ]
    ).tz_localize("America/New_York")

    df = pd.DataFrame(
        {
            "high": [10.0, 12.0, 20.0, 22.0, 24.0],
            "low": [8.0, 10.0, 18.0, 20.0, 22.0],
            "close": [9.0, 11.0, 19.0, 21.0, 23.0],
            "volume": [100.0, 200.0, 100.0, 0.0, 100.0],
        },
        index=idx,
    )

    result = compute_vwap(df)

    assert result.iloc[0] == pytest.approx(9.0)
    assert result.iloc[1] == pytest.approx(3100.0 / 300.0)
    assert result.iloc[2] == pytest.approx(19.0)
    assert result.iloc[3] == pytest.approx(19.0)
    assert result.iloc[4] == pytest.approx(4200.0 / 200.0)
