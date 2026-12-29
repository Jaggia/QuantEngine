import os
import textwrap
from datetime import datetime

import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from src.data.alpaca_loader import (
    load_cached_csvs,
    download_bars,
    _needs_update,
    update_to_present,
)
from src.data.tradingview_loader import load_tradingview_csv
from src.data.databento_loader import load_databento_equities, DatabentoOptionsLoader


OHLCV_COLS = {"open", "high", "low", "close", "volume"}


def _assert_ohlcv(df: pd.DataFrame) -> None:
    missing = OHLCV_COLS - set(df.columns)
    assert not missing, f"Missing OHLCV columns: {missing}"


def _assert_est_index(df: pd.DataFrame) -> None:
    assert isinstance(df.index, pd.DatetimeIndex), "Index is not a DatetimeIndex"
    assert df.index.tz is not None, "Index has no timezone"

    assert str(df.index.tz) in ("America/New_York", "US/Eastern"), (
        f"Unexpected timezone: {df.index.tz}"
    )


def _write_alpaca_csv(path: str, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)

    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC").astype(str)
    df.to_csv(path, index=False)


class TestAlpacaLoadCachedCsvs:
    def test_returns_ohlcv_columns(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202501.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        _assert_ohlcv(df)

    def test_index_is_est_datetime(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202501.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        _assert_est_index(df)

    def test_utc_timestamps_converted_to_est(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202501.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-01-02 19:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        ts = df.index[0]
        assert (ts.hour, ts.minute) == (14, 30)

    def test_multiple_files_concatenated_and_sorted(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_alpaca_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
            ],
        )
        _write_alpaca_csv(
            str(year_dir / "QQQ_5min_202502.csv"),
            [
                {
                    "timestamp": "2025-02-03 14:35:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        assert len(df) == 2
        assert df.index.is_monotonic_increasing

    def test_duplicates_dropped(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202501.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 492.0,
                    "high": 493.0,
                    "low": 491.0,
                    "close": 492.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        assert len(df) == 1
        assert df["open"].iloc[0] == pytest.approx(492.0)

    def test_start_filter(self, tmp_path):
        _write_alpaca_csv(
            str(tmp_path / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
            ],
        )
        _write_alpaca_csv(
            str(tmp_path / "QQQ_5min_202502.csv"),
            [
                {
                    "timestamp": "2025-02-03 14:30:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path), start="2025-02-01")
        assert len(df) == 1
        assert df.index[0].month == 2

    def test_end_filter(self, tmp_path):
        _write_alpaca_csv(
            str(tmp_path / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
            ],
        )
        _write_alpaca_csv(
            str(tmp_path / "QQQ_5min_202502.csv"),
            [
                {
                    "timestamp": "2025-02-03 14:30:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path), end="2025-01-31")
        assert len(df) == 1
        assert df.index[0].month == 1

    def test_row_level_start_filter(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202511.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-11-03 14:30:00",
                    "open": 480.0,
                    "high": 481.0,
                    "low": 479.0,
                    "close": 480.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-11-10 14:30:00",
                    "open": 482.0,
                    "high": 483.0,
                    "low": 481.0,
                    "close": 482.5,
                    "volume": 1100,
                },
                {
                    "timestamp": "2025-11-17 14:30:00",
                    "open": 484.0,
                    "high": 485.0,
                    "low": 483.0,
                    "close": 484.5,
                    "volume": 1200,
                },
                {
                    "timestamp": "2025-11-20 14:30:00",
                    "open": 486.0,
                    "high": 487.0,
                    "low": 485.0,
                    "close": 486.5,
                    "volume": 1300,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path), start="2025-11-17")
        assert len(df) == 2, f"Expected 2 rows (Nov 17 and 20), got {len(df)}"
        assert df.index[0].day == 17
        assert df.index[1].day == 20

    def test_row_level_end_filter(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202511.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-11-03 14:30:00",
                    "open": 480.0,
                    "high": 481.0,
                    "low": 479.0,
                    "close": 480.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-11-10 14:30:00",
                    "open": 482.0,
                    "high": 483.0,
                    "low": 481.0,
                    "close": 482.5,
                    "volume": 1100,
                },
                {
                    "timestamp": "2025-11-17 14:30:00",
                    "open": 484.0,
                    "high": 485.0,
                    "low": 483.0,
                    "close": 484.5,
                    "volume": 1200,
                },
                {
                    "timestamp": "2025-11-20 14:30:00",
                    "open": 486.0,
                    "high": 487.0,
                    "low": 485.0,
                    "close": 486.5,
                    "volume": 1300,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path), end="2025-11-10")
        assert len(df) == 2, f"Expected 2 rows (Nov 3 and 10), got {len(df)}"
        assert df.index[0].day == 3
        assert df.index[1].day == 10

    def test_file_not_found_raises(self, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            load_cached_csvs(base_dir=str(empty_dir))

    def test_ohlcv_values_preserved(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202501.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-01-02 14:30:00",
                    "open": 490.12,
                    "high": 491.34,
                    "low": 489.56,
                    "close": 490.78,
                    "volume": 12345,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        assert df["open"].iloc[0] == pytest.approx(490.12)
        assert df["high"].iloc[0] == pytest.approx(491.34)
        assert df["low"].iloc[0] == pytest.approx(489.56)
        assert df["close"].iloc[0] == pytest.approx(490.78)
        assert df["volume"].iloc[0] == pytest.approx(12345.0)

    def test_half_day_bars_after_early_close_are_trimmed(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202511.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-11-28 17:30:00",
                    "open": 480.0,
                    "high": 481.0,
                    "low": 479.0,
                    "close": 480.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-11-28 18:30:00",
                    "open": 481.0,
                    "high": 482.0,
                    "low": 480.0,
                    "close": 481.5,
                    "volume": 1100,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        assert len(df) == 1
        assert df.index[0].hour == 12

    def test_weekend_rows_are_dropped(self, tmp_path):
        csv_path = tmp_path / "QQQ_5min_202511.csv"
        _write_alpaca_csv(
            str(csv_path),
            [
                {
                    "timestamp": "2025-11-01 14:30:00",
                    "open": 480.0,
                    "high": 481.0,
                    "low": 479.0,
                    "close": 480.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-11-03 14:30:00",
                    "open": 482.0,
                    "high": 483.0,
                    "low": 481.0,
                    "close": 482.5,
                    "volume": 1100,
                },
            ],
        )
        df = load_cached_csvs(base_dir=str(tmp_path))
        assert len(df) == 1
        assert df.index[0].day == 3


def _write_tv_csv(path: str, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


class TestTradingViewLoader:
    def test_returns_ohlcv_columns(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        _assert_ohlcv(df)

    def test_index_is_est_datetime(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        _assert_est_index(df)

    def test_offset_is_converted_to_new_york(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        ts = df.index[0]

        assert (ts.hour, ts.minute) == (12, 30)

    def test_offset_is_converted_in_summer(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"

        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-07-01 09:30:00-07:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        ts = df.index[0]

        assert (ts.hour, ts.minute) == (12, 30)

    def test_index_name_is_timestamp(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        assert df.index.name == "timestamp"

    def test_start_filter(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "datetime": "2025-01-03 09:30:00-08:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path), start="2025-01-03")
        assert len(df) == 1
        assert df.index[0].date() == pd.Timestamp("2025-01-03").date()

    def test_end_filter(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "datetime": "2025-01-03 09:30:00-08:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path), end="2025-01-02")
        assert len(df) == 1
        assert df.index[0].date() == pd.Timestamp("2025-01-02").date()

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_tradingview_csv(path=str(tmp_path / "no_such_file.csv"))

    def test_ohlcv_values_preserved(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.12,
                    "high": 491.34,
                    "low": 489.56,
                    "close": 490.78,
                    "volume": 12345,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        assert df["open"].iloc[0] == pytest.approx(490.12)
        assert df["high"].iloc[0] == pytest.approx(491.34)
        assert df["low"].iloc[0] == pytest.approx(489.56)
        assert df["close"].iloc[0] == pytest.approx(490.78)
        assert df["volume"].iloc[0] == pytest.approx(12345.0)

    def test_multiple_rows_all_converted(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"

        rows = [
            {
                "datetime": f"2025-01-0{d} 09:30:00-08:00",
                "open": 490.0,
                "high": 491.0,
                "low": 489.0,
                "close": 490.5,
                "volume": 1000,
            }
            for d in (2, 3, 6)
        ]
        _write_tv_csv(str(csv_path), rows)
        df = load_tradingview_csv(path=str(csv_path))
        assert len(df) == 3
        for ts in df.index:
            assert (ts.hour, ts.minute) == (12, 30)

    def test_half_day_bars_after_early_close_are_trimmed(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-11-28 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "datetime": "2025-11-28 10:45:00-08:00",
                    "open": 491.0,
                    "high": 492.0,
                    "low": 490.0,
                    "close": 491.5,
                    "volume": 1100,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        assert len(df) == 1
        assert df.index[0].hour == 12

    def test_weekend_rows_are_dropped(self, tmp_path):
        csv_path = tmp_path / "tradingview_exact.csv"
        _write_tv_csv(
            str(csv_path),
            [
                {
                    "datetime": "2025-01-05 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "datetime": "2025-01-06 09:30:00-08:00",
                    "open": 492.0,
                    "high": 493.0,
                    "low": 491.0,
                    "close": 492.5,
                    "volume": 1100,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        assert len(df) == 1
        assert df.index[0].date() == pd.Timestamp("2025-01-06").date()


def _write_databento_csv(path: str, rows: list[dict], tz_aware: bool = True) -> None:
    df = pd.DataFrame(rows)
    if tz_aware:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(
            "America/New_York"
        )
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    df.to_csv(path)

    @pytest.mark.parametrize(
        "column, stamps",
        [
            ("time", [1704292200, 1720013400]),
            ("time", ["2024-01-03T09:30:00-05:00", "2024-07-03T09:30:00-04:00"]),
            ("datetime", ["2024-01-03T14:30:00Z", "2024-07-03T13:30:00Z"]),
        ],
    )
    def test_reads_a_stock_export(self, tmp_path, column, stamps):
        """Both of TradingView's time formats, across a clock change."""
        rows = [
            {column: t, "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10}
            for t in stamps
        ]
        _write_tv_csv(str(tmp_path / "tv.csv"), rows)
        df = load_tradingview_csv(path=str(tmp_path / "tv.csv"))
        assert [str(t) for t in df.index] == [
            "2024-01-03 09:30:00-05:00",
            "2024-07-03 09:30:00-04:00",
        ]

    @pytest.mark.parametrize(
        "row, message",
        [
            ({"time": "2024-01-03 09:30:00"}, "UTC offset"),
            ({"date": "2024-01-03"}, "no 'time' or 'datetime' column"),
        ],
    )
    def test_rejects_times_it_cannot_place(self, tmp_path, row, message):
        rows = [{**row, "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10}]
        _write_tv_csv(str(tmp_path / "tv.csv"), rows)
        with pytest.raises(ValueError, match=message):
            load_tradingview_csv(path=str(tmp_path / "tv.csv"))


class TestDatabentoLoadEquities:
    def test_returns_ohlcv_columns(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path))
        _assert_ohlcv(df)

    def test_index_is_est_datetime(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path))
        _assert_est_index(df)

    def test_multiple_files_concatenated_and_sorted(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
            ],
        )
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202502.csv"),
            [
                {
                    "timestamp": "2025-02-03 09:35:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path))
        assert len(df) == 2
        assert df.index.is_monotonic_increasing

    def test_duplicates_dropped(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 492.0,
                    "high": 493.0,
                    "low": 491.0,
                    "close": 492.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path))
        assert len(df) == 1
        assert df["open"].iloc[0] == pytest.approx(490.0)

    def test_start_filter(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-01-03 09:30:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path), start="2025-01-03")
        assert len(df) == 1
        assert df.index[0].date() == pd.Timestamp("2025-01-03").date()

    def test_end_filter(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 1000,
                },
                {
                    "timestamp": "2025-01-03 09:30:00",
                    "open": 495.0,
                    "high": 496.0,
                    "low": 494.0,
                    "close": 495.5,
                    "volume": 2000,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path), end="2025-01-02")
        assert len(df) == 1
        assert df.index[0].date() == pd.Timestamp("2025-01-02").date()

    def test_file_not_found_raises(self, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            load_databento_equities(cache_dir=str(empty_dir))

    def test_ohlcv_values_preserved(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()
        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.12,
                    "high": 491.34,
                    "low": 489.56,
                    "close": 490.78,
                    "volume": 12345,
                },
            ],
        )
        df = load_databento_equities(cache_dir=str(tmp_path))
        assert df["open"].iloc[0] == pytest.approx(490.12)
        assert df["high"].iloc[0] == pytest.approx(491.34)
        assert df["low"].iloc[0] == pytest.approx(489.56)
        assert df["close"].iloc[0] == pytest.approx(490.78)
        assert df["volume"].iloc[0] == pytest.approx(12345.0)

    def test_naive_timestamps_localized_to_est(self, tmp_path):
        year_dir = tmp_path / "2025"
        year_dir.mkdir()

        _write_databento_csv(
            str(year_dir / "QQQ_5min_202501.csv"),
            [
                {
                    "timestamp": "2025-01-02 09:30:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                }
            ],
            tz_aware=False,
        )
        df = load_databento_equities(cache_dir=str(tmp_path))
        _assert_est_index(df)


def _write_options_cache_csv(path: str, timestamps: list) -> None:
    df = pd.DataFrame(
        {"open": [5.0] * len(timestamps), "close": [5.0] * len(timestamps)},
        index=pd.DatetimeIndex(timestamps, name="timestamp").tz_localize(
            "America/New_York"
        ),
    )
    df.to_csv(path)


class TestDatabentoOptionsLoader:
    def _make_loader(
        self, mock_db, cache_dir: str, allow_download: bool = False
    ) -> DatabentoOptionsLoader:
        mock_db.Historical.return_value = MagicMock()
        return DatabentoOptionsLoader(
            api_key=mock_db.sentinel,
            cache_dir=cache_dir,
            allow_download=allow_download,
        )

    def test_cache_hit_skips_api_call(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "TEST_SYM"
        cache_path = os.path.join(cache_dir, f"{symbol}.csv")
        _write_options_cache_csv(
            cache_path,
            [
                "2025-01-02 09:30:00",
                "2025-01-02 16:00:00",
            ],
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir)
            start = datetime(2025, 1, 2, 9, 30)
            end = datetime(2025, 1, 2, 16, 0)
            df = loader.load_option_bars(symbol, start, end)

        assert not df.empty
        loader.client.timeseries.get_range.assert_not_called()

    def test_cache_miss_downloads_and_saves_when_explicitly_allowed(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "MISS_SYM"

        mock_df = pd.DataFrame(
            {"open": [5.0], "close": [5.0]},
            index=pd.DatetimeIndex(["2025-01-02 09:30:00"], name="ts").tz_localize(
                "America/New_York"
            ),
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir, allow_download=True)
            loader.client.timeseries.get_range.return_value.to_df.return_value = mock_df
            result = loader.load_option_bars(
                symbol, datetime(2025, 1, 2, 9, 30), datetime(2025, 1, 2, 16, 0)
            )

        assert not result.empty
        cache_path = os.path.join(cache_dir, f"{symbol}.csv")
        assert os.path.exists(cache_path)

    def test_retry_succeeds_on_third_attempt(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "RETRY_SYM"

        mock_df = pd.DataFrame(
            {"open": [5.0]},
            index=pd.DatetimeIndex(["2025-01-02 09:30:00"], name="ts").tz_localize(
                "America/New_York"
            ),
        )

        call_count = [0]

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] < 3:
                raise Exception("transient API error")
            result = MagicMock()
            result.to_df.return_value = mock_df
            return result

        with (
            patch("src.data.databento_loader.db") as mock_db,
            patch("src.data.databento_loader.time.sleep"),
        ):
            loader = self._make_loader(mock_db, cache_dir, allow_download=True)
            loader.client.timeseries.get_range.side_effect = side_effect
            result = loader.load_option_bars(
                symbol, datetime(2025, 1, 2, 9, 0), datetime(2025, 1, 2, 16, 0)
            )

        assert not result.empty
        assert call_count[0] == 3

    def test_retry_exhausted_raises(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)

        with (
            patch("src.data.databento_loader.db") as mock_db,
            patch("src.data.databento_loader.time.sleep"),
        ):
            loader = self._make_loader(mock_db, cache_dir, allow_download=True)
            loader.client.timeseries.get_range.side_effect = Exception("API down")
            with pytest.raises(Exception, match="API down"):
                loader.load_option_bars(
                    "FAIL", datetime(2025, 1, 2), datetime(2025, 1, 2)
                )

    def test_cache_miss_without_allow_download_raises_not_downloads(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir)
            with pytest.raises(RuntimeError, match="explicit consent"):
                loader.load_option_bars(
                    "NEVER_SEEN",
                    datetime(2025, 1, 2, 9, 30),
                    datetime(2025, 1, 2, 16, 0),
                )
            loader.client.timeseries.get_range.assert_not_called()

    def test_insufficient_cache_without_allow_download_raises_not_downloads(
        self, tmp_path
    ):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "PARTIAL_SYM"
        cache_path = os.path.join(cache_dir, f"{symbol}.csv")
        _write_options_cache_csv(cache_path, ["2025-01-02 09:30:00"])

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir)
            with pytest.raises(RuntimeError, match="explicit consent"):
                loader.load_option_bars(
                    symbol,
                    datetime(2025, 1, 2, 9, 30),
                    datetime(2025, 6, 1, 16, 0),
                )
            loader.client.timeseries.get_range.assert_not_called()

    def test_no_client_and_insufficient_cache_still_returns_partial_no_raise(
        self, tmp_path
    ):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "NOKEY_SYM"
        cache_path = os.path.join(cache_dir, f"{symbol}.csv")
        _write_options_cache_csv(cache_path, ["2025-01-02 09:30:00"])

        loader = DatabentoOptionsLoader(api_key=None, cache_dir=cache_dir)
        result = loader.load_option_bars(
            symbol,
            datetime(2025, 1, 2, 9, 30),
            datetime(2025, 6, 1, 16, 0),
        )
        assert not result.empty

    def test_no_client_and_no_cache_returns_empty_no_raise(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        loader = DatabentoOptionsLoader(api_key=None, cache_dir=cache_dir)
        result = loader.load_option_bars(
            "GHOST",
            datetime(2025, 1, 2, 9, 30),
            datetime(2025, 1, 2, 16, 0),
        )
        assert result.empty

    def test_cache_hit_is_trimmed_to_requested_window(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "WIDE_SYM"
        cache_path = os.path.join(cache_dir, f"{symbol}.csv")
        _write_options_cache_csv(
            cache_path,
            [
                "2025-01-02 09:30:00",
                "2025-01-02 10:00:00",
                "2025-01-02 15:55:00",
            ],
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir)
            df = loader.load_option_bars(
                symbol,
                datetime(2025, 1, 2, 9, 30),
                datetime(2025, 1, 2, 10, 0),
            )

        assert len(df) == 2
        assert df.index.max() <= pd.Timestamp("2025-01-02 10:00:00", tz=df.index.tz)

    def test_get_contract_definition_returns_raw_symbol(self, tmp_path):
        mock_definition_df = pd.DataFrame(
            {
                "strike_price": [450.0],
                "expiration": pd.to_datetime(["2025-01-10"]),
                "put_call": ["C"],
                "raw_symbol": ["QQQ   250110C00450000"],
            }
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, str(tmp_path), allow_download=True)
            loader.client.timeseries.get_range.return_value.to_df.return_value = (
                mock_definition_df
            )
            result = loader.get_contract_definition(
                ts=datetime(2025, 1, 2, 9, 30),
                strike=450.0,
                expiry=datetime(2025, 1, 10),
                option_type="C",
            )

        assert result == "QQQ   250110C00450000"

    def test_get_contract_definition_raises_on_unexpected_put_call(self, tmp_path):
        mock_definition_df = pd.DataFrame(
            {
                "strike_price": [450.0],
                "expiration": pd.to_datetime(["2025-01-10"]),
                "put_call": ["UNKNOWN"],
                "raw_symbol": ["QQQ   250110C00450000"],
            }
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, str(tmp_path), allow_download=True)
            loader.client.timeseries.get_range.return_value.to_df.return_value = (
                mock_definition_df
            )
            with pytest.raises(
                ValueError, match="Unexpected put_call values after normalization"
            ):
                loader.get_contract_definition(
                    ts=datetime(2025, 1, 2, 9, 30),
                    strike=450.0,
                    expiry=datetime(2025, 1, 10),
                    option_type="C",
                )

    def test_get_contract_definition_raises_on_empty_put_call(self, tmp_path):
        mock_definition_df = pd.DataFrame(
            {
                "strike_price": [450.0],
                "expiration": pd.to_datetime(["2025-01-10"]),
                "put_call": [""],
                "raw_symbol": ["QQQ   250110C00450000"],
            }
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, str(tmp_path), allow_download=True)
            loader.client.timeseries.get_range.return_value.to_df.return_value = (
                mock_definition_df
            )
            with pytest.raises(
                ValueError, match="Unexpected put_call values after normalization"
            ):
                loader.get_contract_definition(
                    ts=datetime(2025, 1, 2, 9, 30),
                    strike=450.0,
                    expiry=datetime(2025, 1, 10),
                    option_type="C",
                )


def _write_alpaca_month_csv(path: str, last_day: int, year: int, month: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ts = pd.Timestamp(
        f"{year}-{month:02d}-{last_day:02d} 14:30:00", tz="America/New_York"
    )
    df = pd.DataFrame(
        {"open": [490.0], "close": [490.5]},
        index=pd.DatetimeIndex([ts], name="timestamp"),
    )
    df.to_csv(path)


class TestAlpacaDownloadFunctions:
    def test_needs_update_missing_file_returns_true(self, tmp_path):
        assert _needs_update(str(tmp_path), "QQQ_5min", 2024, 1) is True

    def test_needs_update_complete_past_month_returns_false(self, tmp_path):

        folder = str(tmp_path)
        prefix = "QQQ_5min"
        year, month = 2024, 1
        path = os.path.join(folder, str(year), f"{prefix}_{year:04d}{month:02d}.csv")
        _write_alpaca_month_csv(path, last_day=30, year=year, month=month)
        assert _needs_update(folder, prefix, year, month) is False

    def test_needs_update_incomplete_past_month_returns_true(self, tmp_path):

        folder = str(tmp_path)
        prefix = "QQQ_5min"
        year, month = 2024, 1
        path = os.path.join(folder, str(year), f"{prefix}_{year:04d}{month:02d}.csv")
        _write_alpaca_month_csv(path, last_day=5, year=year, month=month)
        assert _needs_update(folder, prefix, year, month) is True

    def test_needs_update_wrong_month_in_csv_returns_true(self, tmp_path):
        folder = str(tmp_path)
        prefix = "QQQ_5min"
        year, month = 2025, 2
        path = os.path.join(folder, str(year), f"{prefix}_{year:04d}{month:02d}.csv")

        _write_alpaca_month_csv(path, last_day=31, year=2025, month=1)
        assert _needs_update(folder, prefix, year, month) is True

    def test_download_bars_returns_ohlcv(self):
        mock_df = pd.DataFrame(
            {
                "symbol": ["QQQ"],
                "open": [490.0],
                "high": [491.0],
                "low": [489.0],
                "close": [490.5],
                "volume": [10000],
            },
            index=pd.DatetimeIndex(
                [pd.Timestamp("2025-01-02 14:30:00", tz="UTC")], name="timestamp"
            ),
        )

        with (
            patch("src.data.alpaca_loader._get_client") as mock_get_client,
            patch("alpaca.data.requests.StockBarsRequest"),
        ):
            mock_get_client.return_value.get_stock_bars.return_value.df = mock_df
            result = download_bars("QQQ", datetime(2025, 1, 2), datetime(2025, 1, 3))

        assert result is not None
        _assert_ohlcv(result)

    def test_download_bars_filters_to_rth(self):
        mock_df = pd.DataFrame(
            {
                "symbol": ["QQQ", "QQQ", "QQQ"],
                "open": [490.0, 491.0, 492.0],
                "high": [490.5, 491.5, 492.5],
                "low": [489.5, 490.5, 491.5],
                "close": [490.2, 491.2, 492.2],
                "volume": [10000, 11000, 12000],
            },
            index=pd.DatetimeIndex(
                [
                    pd.Timestamp("2025-01-02 13:00:00", tz="UTC"),
                    pd.Timestamp("2025-01-02 14:30:00", tz="UTC"),
                    pd.Timestamp("2025-01-02 21:05:00", tz="UTC"),
                ],
                name="timestamp",
            ),
        )

        with (
            patch("src.data.alpaca_loader._get_client") as mock_get_client,
            patch("alpaca.data.requests.StockBarsRequest"),
        ):
            mock_get_client.return_value.get_stock_bars.return_value.df = mock_df
            result = download_bars("QQQ", datetime(2025, 1, 2), datetime(2025, 1, 3))

        assert result is not None

        assert len(result) == 1
        assert result.index[0].hour == 9
        assert result.index[0].minute == 30

    def test_update_to_present_calls_download_month(self):
        with patch("src.data.alpaca_loader._download_month") as mock_download:
            update_to_present(symbol="QQQ", start_year=2025, start_month=1)

        assert mock_download.call_count >= 2

    def test_update_to_present_no_existing_files_uses_current_year(self):
        with (
            patch("src.data.alpaca_loader.globmod.glob", return_value=[]),
            patch("src.data.alpaca_loader._download_month") as mock_download,
        ):
            update_to_present(symbol="QQQ")

        assert mock_download.call_count >= 2


class TestTradingViewLoaderTzAware:
    def _write_tz_aware_csv(self, path, rows):
        df = pd.DataFrame(rows)
        df.to_csv(str(path), index=False)

    def test_tz_aware_timestamps_do_not_raise(self, tmp_path):
        csv_path = tmp_path / "tv_tz_aware.csv"
        self._write_tz_aware_csv(
            csv_path,
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )

        df = load_tradingview_csv(path=str(csv_path))
        assert len(df) == 1

    def test_tz_aware_timestamps_converted_to_est(self, tmp_path):
        csv_path = tmp_path / "tv_tz_aware_est.csv"
        self._write_tz_aware_csv(
            csv_path,
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        df = load_tradingview_csv(path=str(csv_path))
        ts = df.index[0]
        assert str(ts.tzinfo) == "America/New_York"
        assert (ts.hour, ts.minute) == (12, 30)

    def test_naive_and_tz_aware_both_produce_est(self, tmp_path):
        naive_path = tmp_path / "naive.csv"
        aware_path = tmp_path / "aware.csv"

        _write_tv_csv(
            str(naive_path),
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )
        self._write_tz_aware_csv(
            aware_path,
            [
                {
                    "datetime": "2025-01-02 09:30:00-08:00",
                    "open": 490.0,
                    "high": 491.0,
                    "low": 489.0,
                    "close": 490.5,
                    "volume": 10000,
                },
            ],
        )

        df_naive = load_tradingview_csv(path=str(naive_path))
        df_aware = load_tradingview_csv(path=str(aware_path))

        assert (df_naive.index[0].hour, df_naive.index[0].minute) == (12, 30)
        assert (df_aware.index[0].hour, df_aware.index[0].minute) == (12, 30)


class TestLoadOptionBarsFreshDownloadTimezone:
    def _make_loader(
        self, mock_db, cache_dir: str, allow_download: bool = True
    ) -> DatabentoOptionsLoader:

        mock_db.Historical.return_value = MagicMock()
        return DatabentoOptionsLoader(
            api_key=mock_db.sentinel,
            cache_dir=cache_dir,
            allow_download=allow_download,
        )

    def test_fresh_download_index_is_est(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "FRESH_SYM"

        utc_ts = pd.Timestamp("2025-01-02 14:30:00", tz="UTC")
        mock_df = pd.DataFrame(
            {"open": [5.0], "close": [5.0]},
            index=pd.DatetimeIndex([utc_ts], name="ts"),
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir)
            loader.client.timeseries.get_range.return_value.to_df.return_value = mock_df
            result = loader.load_option_bars(
                symbol, datetime(2025, 1, 2, 9, 30), datetime(2025, 1, 2, 16, 0)
            )

        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index.tz is not None
        assert str(result.index.tz) in ("America/New_York", "US/Eastern"), (
            f"Expected America/New_York, got {result.index.tz}"
        )

        assert result.index[0].hour == 9
        assert result.index[0].minute == 30

    def test_fresh_download_and_cache_read_return_same_timezone(self, tmp_path):
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir)
        symbol = "SAME_TZ_SYM"

        utc_ts = pd.Timestamp("2025-01-02 14:30:00", tz="UTC")
        mock_df = pd.DataFrame(
            {"open": [5.0], "close": [5.0]},
            index=pd.DatetimeIndex([utc_ts], name="ts"),
        )

        with patch("src.data.databento_loader.db") as mock_db:
            loader = self._make_loader(mock_db, cache_dir)
            loader.client.timeseries.get_range.return_value.to_df.return_value = mock_df
            result_first = loader.load_option_bars(
                symbol, datetime(2025, 1, 2, 9, 30), datetime(2025, 1, 2, 16, 0)
            )

        with patch("src.data.databento_loader.db") as mock_db:
            loader2 = self._make_loader(mock_db, cache_dir)
            result_second = loader2.load_option_bars(
                symbol, datetime(2025, 1, 2, 9, 30), datetime(2025, 1, 2, 16, 0)
            )

        assert str(result_first.index.tz) == str(result_second.index.tz)
        assert result_first.index[0].hour == result_second.index[0].hour
        assert result_first.index[0].minute == result_second.index[0].minute
