import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.indicators.regime.gex import (
    compute_gex,
    compute_gex_for_expiration,
    compute_gex_zscore,
    compute_gex_percentile,
    compute_gex_normalized,
    _normalize_oi_columns,
    _normalize_greeks_columns,
    _filter_valid_greeks,
    _merge_oi_greeks,
    _extract_spot,
)


@pytest.fixture
def sample_oi_df():
    return pd.DataFrame(
        {
            "date": ["2026-07-13"] * 6,
            "expiration": ["2026-07-14"] * 6,
            "strike": [515, 515, 520, 520, 525, 525],
            "right": ["C", "P", "C", "P", "C", "P"],
            "open_interest": [500, 300, 1000, 800, 400, 200],
        }
    )


@pytest.fixture
def sample_greeks_df():
    return pd.DataFrame(
        {
            "date": ["2026-07-13"] * 6 + ["2026-07-14"] * 6,
            "expiration": ["2026-07-14"] * 12,
            "strike": [515, 515, 520, 520, 525, 525] * 2,
            "right": ["C", "P", "C", "P", "C", "P"] * 2,
            "gamma": [0.04, 0.04, 0.05, 0.05, 0.03, 0.03] * 2,
            "underlying_price": [520.0] * 12,
        }
    )


@pytest.fixture
def tmp_data_dir(tmp_path, sample_oi_df, sample_greeks_df):
    oi_dir = tmp_path / "oi" / "QQQ"
    greeks_dir = tmp_path / "greeks" / "QQQ"
    oi_dir.mkdir(parents=True)
    greeks_dir.mkdir(parents=True)

    sample_oi_df.to_csv(oi_dir / "2026-07-14.csv", index=False)

    valid = sample_greeks_df[sample_greeks_df["date"] < "2026-07-14"]
    valid.to_csv(greeks_dir / "2026-07-14.csv", index=False)

    return tmp_path


class TestNormalizeColumns:
    def test_oi_normalization(self, sample_oi_df):
        df = _normalize_oi_columns(sample_oi_df)
        assert "date_col" in df.columns
        assert (df["right"].str[:1] == df["right"]).all()

    def test_greeks_normalization(self, sample_greeks_df):
        df = _normalize_greeks_columns(sample_greeks_df)
        assert "date_col" in df.columns
        assert "gamma" in df.columns


class TestFilterValidGreeks:
    def test_drops_post_expiration(self, sample_greeks_df):
        df = _normalize_greeks_columns(sample_greeks_df)
        filtered = _filter_valid_greeks(df, "2026-07-14")
        assert (filtered["date_col"].astype(str) < "2026-07-14").all()
        assert len(filtered) == 6

    def test_no_date_col_keeps_all(self):
        df = pd.DataFrame({"strike": [515], "right": ["C"], "gamma": [0.05]})
        filtered = _filter_valid_greeks(df, "2026-07-14")
        assert len(filtered) == 1


class TestMergeOiGreeks:
    def test_merge_on_strike_right(self, sample_oi_df, sample_greeks_df):
        oi = _normalize_oi_columns(sample_oi_df)
        greeks = _normalize_greeks_columns(sample_greeks_df)
        greeks_valid = _filter_valid_greeks(greeks, "2026-07-14")
        latest_date = greeks_valid["date_col"].astype(str).max()
        greeks_latest = greeks_valid[
            greeks_valid["date_col"].astype(str) == latest_date
        ]

        merged = _merge_oi_greeks(oi, greeks_latest)
        assert len(merged) == 6
        assert "open_interest" in merged.columns
        assert "gamma" in merged.columns


class TestExtractSpot:
    def test_finds_underlying_price(self, sample_greeks_df):
        df = _normalize_greeks_columns(sample_greeks_df)
        spot = _extract_spot(df)
        assert spot == 520.0

    def test_no_spot_column(self):
        df = pd.DataFrame({"gamma": [0.05]})
        assert _extract_spot(df) is None


class TestComputeGexForExpiration:
    def test_basic_gex_calculation(self, tmp_data_dir):
        result = compute_gex_for_expiration("2026-07-14", data_dir=tmp_data_dir)
        assert result is not None
        assert "net_gex" in result
        assert isinstance(result["net_gex"], float)
        assert result["spot"] == 520.0
        assert result["date_used"] == "2026-07-13"

    def test_missing_files_returns_none(self, tmp_path):
        result = compute_gex_for_expiration("2099-01-01", data_dir=tmp_path)
        assert result is None

    def test_gex_formula_signs(self, tmp_data_dir):
        result = compute_gex_for_expiration("2026-07-14", data_dir=tmp_data_dir)

        assert result["net_gex"] > 0

    def test_gamma_flip(self, tmp_data_dir):
        result = compute_gex_for_expiration("2026-07-14", data_dir=tmp_data_dir)

        if result["gamma_flip"] is not None:
            assert isinstance(result["gamma_flip"], float)

    def test_call_put_walls(self, tmp_data_dir):
        result = compute_gex_for_expiration("2026-07-14", data_dir=tmp_data_dir)

        assert result["call_wall"] == 520.0

        assert result["put_wall"] == 520.0


class TestComputeGex:
    def test_aligns_to_bar_index(self, tmp_data_dir):

        from datetime import time as dt_time

        dates = pd.date_range("2026-07-14 09:30", "2026-07-14 15:55", freq="5min")
        dates = dates[dates.time >= dt_time(9, 30)]
        dates = dates[dates.time <= dt_time(15, 55)]

        df = pd.DataFrame(
            {"open": 520, "high": 521, "low": 519, "close": 520, "volume": 1000},
            index=dates,
        )

        gex = compute_gex(df, ticker="QQQ", data_dir=tmp_data_dir)
        assert len(gex) == len(df)
        assert gex.name == "gex"

        assert gex.dropna().nunique() <= 1

    def test_returns_nan_for_missing_data(self, tmp_path):
        dates = pd.date_range("2026-07-14 09:30", periods=5, freq="5min")
        df = pd.DataFrame({"close": 520.0}, index=dates)
        gex = compute_gex(df, ticker="QQQ", data_dir=tmp_path)
        assert gex.isna().all()


class TestStationarizedGex:
    def test_gex_zscore_and_percentile(self):

        dates = pd.date_range("2026-01-01 09:30", periods=15 * 78, freq="5min")
        values = np.repeat(np.linspace(10e9, 50e9, 15), 78)
        gex_series = pd.Series(values, index=dates, name="gex")

        zscore = compute_gex_zscore(gex_series, window_days=10, min_periods=5)
        pct = compute_gex_percentile(gex_series, window_days=10, min_periods=5)
        norm = compute_gex_normalized(
            gex_series, pd.Series(500.0, index=dates), shares_outstanding=3.9e9
        )

        assert len(zscore) == len(gex_series)
        assert len(pct) == len(gex_series)
        assert len(norm) == len(gex_series)

        assert zscore.iloc[-1] > 0
        assert pct.iloc[-1] == 1.0
        assert norm.iloc[-1] == pytest.approx(50e9 / (500.0 * 3.9e9))


def test_gamma_flip_is_the_sign_change_nearest_spot(tmp_path):
    strikes = [300, 310, 515, 520, 525]
    rights = ["P", "C", "P", "C", "C"]
    base = dict(expiration="2026-07-14", strike=strikes, right=rights)
    for name, columns in (
        ("oi", dict(open_interest=[1, 5, 500, 900, 400])),
        ("greeks", dict(gamma=0.01, underlying_price=519.0)),
    ):
        (tmp_path / name / "QQQ").mkdir(parents=True)
        pd.DataFrame({"date": "2026-07-13", **base, **columns}).to_csv(
            tmp_path / name / "QQQ" / "2026-07-14.csv", index=False
        )
    result = compute_gex_for_expiration("2026-07-14", data_dir=tmp_path)
    assert result["gamma_flip"] == 515.0
