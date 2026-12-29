from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.equity_resolver import (
    load_equity_bars,
    load_equity_history,
    parse_range,
    resolve_equity_files,
)

NY = "America/New_York"


def _write_csv(path, session_date="2026-06-10", rows=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(f"{session_date} 09:30", periods=rows, freq="1min", tz=NY)
    df = pd.DataFrame(
        {
            "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S%z"),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
        }
    )
    df.to_csv(path, index=False)


class TestResolveEquityFiles:
    def test_finds_canonical_year_dir_monthly(self, tmp_path):
        csv = tmp_path / "2026" / "QQQ_1min_202606.csv"
        _write_csv(csv)

        result = resolve_equity_files(
            "QQQ", tmp_path, pd.Timestamp("2026-06-10"), lookback_months=1
        )

        assert len(result) == 1
        assert result[0] == csv

    def test_falls_back_to_flat_monthly(self, tmp_path):
        csv = tmp_path / "QQQ_1min_202606.csv"
        _write_csv(csv)

        result = resolve_equity_files(
            "QQQ", tmp_path, pd.Timestamp("2026-06-10"), lookback_months=1
        )

        assert len(result) == 1
        assert result[0] == csv

    def test_prefers_nested_over_flat(self, tmp_path):
        nested = tmp_path / "2026" / "QQQ_1min_202606.csv"
        flat = tmp_path / "QQQ_1min_202606.csv"
        _write_csv(nested)
        _write_csv(flat)

        result = resolve_equity_files(
            "QQQ", tmp_path, pd.Timestamp("2026-06-10"), lookback_months=1
        )

        assert nested in result
        assert flat not in result

    def test_returns_empty_when_nothing_matches(self, tmp_path):
        result = resolve_equity_files(
            "SPY", tmp_path, pd.Timestamp("2026-06-10"), lookback_months=1
        )
        assert result == []

    def test_includes_legacy_range_files_for_qqq(self, tmp_path):
        csv = tmp_path / "QQQ_1min_2026-05-01_to_2026-06-30.csv"
        _write_csv(csv)

        result = resolve_equity_files(
            "QQQ", tmp_path, pd.Timestamp("2026-06-10"), lookback_months=1
        )

        assert csv in result

    def test_works_for_non_qqq_symbol(self, tmp_path):
        csv = tmp_path / "2026" / "SPY_1min_202606.csv"
        _write_csv(csv)

        result = resolve_equity_files(
            "SPY", tmp_path, pd.Timestamp("2026-06-10"), lookback_months=1
        )

        assert len(result) == 1
        assert result[0] == csv


class TestLoadEquityBars:
    def test_reads_and_filters_rth(self, tmp_path):
        csv = tmp_path / "QQQ_1min_202606.csv"
        _write_csv(csv, session_date="2026-06-10", rows=5)

        result = load_equity_bars(
            [csv], pd.Timestamp("2026-06-10"), pd.Timestamp("2026-06-10")
        )

        assert not result.empty
        assert set(result.columns) == {
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
        }

    def test_skips_malformed_file(self, tmp_path):
        bad = tmp_path / "bad.csv"
        bad.write_text("foo,bar\n1,2\n")

        result = load_equity_bars(
            [bad], pd.Timestamp("2026-06-10"), pd.Timestamp("2026-06-10")
        )

        assert result.empty


class TestLoadEquityHistory:
    def test_raises_when_session_not_covered(self, tmp_path):
        csv = tmp_path / "2026" / "QQQ_1min_202606.csv"
        _write_csv(csv, session_date="2026-06-10")

        with pytest.raises(FileNotFoundError, match="unavailable"):
            load_equity_history("QQQ", "2026-07-15", tmp_path)

    def test_returns_frame_for_covered_session(self, tmp_path):
        csv = tmp_path / "2026" / "QQQ_1min_202606.csv"
        _write_csv(csv, session_date="2026-06-10", rows=10)

        result = load_equity_history("QQQ", "2026-06-10", tmp_path)

        assert not result.empty
        assert result["timestamp"].dt.date.iloc[0] == pd.Timestamp("2026-06-10").date()


class TestParseRange:
    def test_parses_valid_range_file(self):
        path = Path(
            "data/DataBento/equities/QQQ/1min/QQQ_1min_2026-05-01_to_2026-06-30.csv"
        )
        result = parse_range(path)
        assert result == (
            pd.Timestamp("2026-05-01"),
            pd.Timestamp("2026-06-30"),
        )

    def test_returns_none_for_monthly_file(self):
        path = Path("data/DataBento/equities/QQQ/1min/2026/QQQ_1min_202606.csv")
        assert parse_range(path) is None

    def test_returns_none_for_arbitrary_filename(self):
        path = Path("some_random_file.csv")
        assert parse_range(path) is None


def test_bars_after_an_early_close_or_on_a_holiday_are_dropped(tmp_path):
    csv = tmp_path / "2025" / "QQQ_1min_202511.csv"
    _write_csv(csv, session_date="2025-11-28", rows=390)
    history = load_equity_history("QQQ", "2025-11-28", tmp_path)
    assert len(history) == 210
    assert history.index.tolist() == list(range(210))
    assert history["timestamp"].iloc[-1].strftime("%H:%M") == "12:59"

    holiday = tmp_path / "holiday.csv"
    _write_csv(holiday, session_date="2025-11-27", rows=5)
    day = pd.Timestamp("2025-11-27")
    assert load_equity_bars([holiday], day, day).empty
