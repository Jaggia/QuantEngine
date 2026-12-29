import os
import tempfile
from unittest.mock import patch, MagicMock
from datetime import datetime

import pandas as pd
import pytest

from src.data.databento_loader import download_databento_equities


def _make_sample_csv(path: str, start: str, end: str, n_bars: int = 10) -> None:
    idx = pd.date_range(start, end, periods=n_bars, tz="America/New_York")
    df = pd.DataFrame(
        {
            "open": [100.0] * n_bars,
            "high": [101.0] * n_bars,
            "low": [99.0] * n_bars,
            "close": [100.5] * n_bars,
            "volume": [1000] * n_bars,
        },
        index=idx,
    )
    df.index.name = "timestamp"
    df.to_csv(path)


class TestCacheDateRangeValidation:
    def test_cache_hit_when_date_range_fully_covered(self, tmp_path):
        cache_dir = str(tmp_path)
        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2025-01-01_to_2025-01-31.csv"),
            start="2025-01-01",
            end="2025-01-31",
            n_bars=20,
        )

        result = download_databento_equities(
            symbol="QQQ",
            start="2025-01-01",
            end="2025-01-31",
            cache_dir=cache_dir,
        )

        assert result.endswith("QQQ_1min_2025-01-01_to_2025-01-31.csv")

    def test_cache_invalidated_when_date_range_too_short(self, tmp_path):
        cache_dir = str(tmp_path)

        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2025-01-01_to_2025-01-31.csv"),
            start="2025-01-01",
            end="2025-01-10",
            n_bars=10,
        )

        with patch("src.data.databento_loader.db.Historical") as mock_hist_cls:
            mock_client = MagicMock()
            mock_hist_cls.return_value = mock_client

            mock_data = MagicMock()

            raw_written = {}

            def _write_raw(raw_path):
                _make_sample_csv(raw_path, "2025-01-01", "2025-01-31", 20)
                raw_written[raw_path] = True

            mock_data.to_csv.side_effect = _write_raw
            mock_client.timeseries.get_range.return_value = mock_data

            with patch.dict(os.environ, {"DATABENTO_API_KEY": str(tmp_path.name)}):
                download_databento_equities(
                    symbol="QQQ",
                    start="2025-01-01",
                    end="2025-01-31",
                    cache_dir=cache_dir,
                )

            mock_client.timeseries.get_range.assert_called_once()

    def test_cache_invalidated_when_start_date_later(self, tmp_path):
        cache_dir = str(tmp_path)

        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2025-01-01_to_2025-01-31.csv"),
            start="2025-01-15",
            end="2025-01-31",
            n_bars=15,
        )

        with patch("src.data.databento_loader.db.Historical") as mock_hist_cls:
            mock_client = MagicMock()
            mock_hist_cls.return_value = mock_client
            mock_data = MagicMock()
            mock_data.to_csv.side_effect = lambda p: _make_sample_csv(
                p, "2025-01-01", "2025-01-31", 20
            )
            mock_client.timeseries.get_range.return_value = mock_data

            with patch.dict(os.environ, {"DATABENTO_API_KEY": str(tmp_path.name)}):
                download_databento_equities(
                    symbol="QQQ",
                    start="2025-01-01",
                    end="2025-01-31",
                    cache_dir=cache_dir,
                )

            mock_client.timeseries.get_range.assert_called_once()

    def test_cache_used_when_range_wider_than_requested(self, tmp_path):
        cache_dir = str(tmp_path)

        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2025-01-01_to_2025-01-31.csv"),
            start="2025-01-01",
            end="2025-02-28",
            n_bars=40,
        )

        result = download_databento_equities(
            symbol="QQQ",
            start="2025-01-01",
            end="2025-01-31",
            cache_dir=cache_dir,
        )

        assert result.endswith("QQQ_1min_2025-01-01_to_2025-01-31.csv")

    def test_empty_cache_triggers_download(self, tmp_path):
        cache_dir = str(tmp_path)
        cache_path = os.path.join(cache_dir, "QQQ_1min_2025-01-01_to_2025-01-31.csv")

        pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], name="timestamp"),
        ).to_csv(cache_path)

        with patch("src.data.databento_loader.db.Historical") as mock_hist_cls:
            mock_client = MagicMock()
            mock_hist_cls.return_value = mock_client
            mock_data = MagicMock()
            mock_data.to_csv.side_effect = lambda p: _make_sample_csv(
                p, "2025-01-01", "2025-01-31", 20
            )
            mock_client.timeseries.get_range.return_value = mock_data

            with patch.dict(os.environ, {"DATABENTO_API_KEY": str(tmp_path.name)}):
                download_databento_equities(
                    symbol="QQQ",
                    start="2025-01-01",
                    end="2025-01-31",
                    cache_dir=cache_dir,
                )

            mock_client.timeseries.get_range.assert_called_once()

    def test_corrupt_cache_triggers_download(self, tmp_path):
        cache_dir = str(tmp_path)
        cache_path = os.path.join(cache_dir, "QQQ_1min_2025-01-01_to_2025-01-31.csv")
        with open(cache_path, "w") as f:
            f.write("this is not a valid csv!!!\n\x00\x00\x00")

        with patch("src.data.databento_loader.db.Historical") as mock_hist_cls:
            mock_client = MagicMock()
            mock_hist_cls.return_value = mock_client
            mock_data = MagicMock()
            mock_data.to_csv.side_effect = lambda p: _make_sample_csv(
                p, "2025-01-01", "2025-01-31", 20
            )
            mock_client.timeseries.get_range.return_value = mock_data

            with patch.dict(os.environ, {"DATABENTO_API_KEY": str(tmp_path.name)}):
                download_databento_equities(
                    symbol="QQQ",
                    start="2025-01-01",
                    end="2025-01-31",
                    cache_dir=cache_dir,
                )

            mock_client.timeseries.get_range.assert_called_once()


class TestOffGridBarQuarantine:
    @staticmethod
    def _frame(times):
        idx = pd.DatetimeIndex(
            [pd.Timestamp(f"2026-06-22 {t}", tz="America/New_York") for t in times]
        )
        return pd.DataFrame(
            {
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": range(len(idx)),
            },
            index=idx,
        )

    def test_on_grid_bars_are_untouched(self):
        from src.data.databento_loader import _quarantine_off_grid_bars

        df = self._frame(["09:30", "09:35", "09:40", "15:55"])
        assert len(_quarantine_off_grid_bars(df, 5)) == 4

    def test_off_grid_bars_are_dropped(self):
        from src.data.databento_loader import _quarantine_off_grid_bars

        df = self._frame(["11:10", "11:15", "11:16", "11:20", "15:54"])

        out = _quarantine_off_grid_bars(df, 5)

        assert [t.strftime("%H:%M") for t in out.index] == ["11:10", "11:15", "11:20"]

    def test_the_enclosing_bucket_survives(self):
        from src.data.databento_loader import _quarantine_off_grid_bars

        df = self._frame(["11:15", "11:16"])

        out = _quarantine_off_grid_bars(df, 5)

        assert len(out) == 1
        assert out.index[0].strftime("%H:%M") == "11:15"

    def test_session_cannot_exceed_78_bars(self):
        from src.data.databento_loader import _quarantine_off_grid_bars

        times = []
        t = pd.Timestamp("2026-06-22 09:30", tz="America/New_York")
        while t < pd.Timestamp("2026-06-22 16:00", tz="America/New_York"):
            times.append(t.strftime("%H:%M"))
            t += pd.Timedelta(minutes=5)
        times += ["11:16", "15:54"]

        df = self._frame(sorted(times))
        out = _quarantine_off_grid_bars(df, 5)

        assert len(df) == 80
        assert len(out) == 78

    def test_empty_frame_is_a_noop(self):
        from src.data.databento_loader import _quarantine_off_grid_bars

        df = self._frame([]).iloc[0:0]
        assert _quarantine_off_grid_bars(df, 5).empty


class TestLayoutAndIntervalHandling:
    @staticmethod
    def _write(path: str, day: str, times) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        idx = pd.DatetimeIndex(
            [pd.Timestamp(f"{day} {t}", tz="America/New_York") for t in times]
        )
        df = pd.DataFrame(
            {
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": range(len(idx)),
            },
            index=idx,
        )
        df.index.name = "timestamp"
        df.to_csv(path)

    def test_top_level_files_are_not_hidden_by_year_dirs(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "5min")
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:35"],
            )
            self._write(
                os.path.join(cache, "QQQ_5min_2026-07-01_to_2026-07-02.csv"),
                "2026-07-01",
                ["09:30", "09:35"],
            )

            out = load_databento_equities(cache)

            days = sorted({str(t.date()) for t in out.index})
            assert days == ["2026-06-22", "2026-07-01"], (
                f"top-level file was hidden by the year dir; got {days}"
            )

    def test_one_minute_directory_keeps_every_minute(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "1min")
            self._write(
                os.path.join(cache, "2026", "QQQ_1min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:31", "09:32", "09:33", "09:34", "09:35"],
            )

            out = load_databento_equities(cache)

            got = [t.strftime("%H:%M") for t in out.index]
            assert got == ["09:30", "09:31", "09:32", "09:33", "09:34", "09:35"], (
                f"1-minute bars were quarantined onto the 5-minute grid; got {got}"
            )

    def test_five_minute_directory_still_quarantines_off_grid(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "5min")
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:31", "09:35"],
            )

            out = load_databento_equities(cache)

            assert [t.strftime("%H:%M") for t in out.index] == ["09:30", "09:35"]

    def test_explicit_interval_overrides_directory_inference(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "1min")
            self._write(
                os.path.join(cache, "2026", "QQQ_1min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:31", "09:35"],
            )

            out = load_databento_equities(cache, interval_minutes=5)

            assert [t.strftime("%H:%M") for t in out.index] == ["09:30", "09:35"]

    def test_duplicate_timestamps_across_layouts_collapse(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "5min")
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:35"],
            )
            self._write(
                os.path.join(cache, "QQQ_5min_overlap.csv"),
                "2026-06-22",
                ["09:35", "09:40"],
            )

            ov = os.path.join(cache, "QQQ_5min_overlap.csv")
            df = pd.read_csv(ov, index_col=0)
            df.loc[df.index[0], "volume"] = 1
            df.to_csv(ov)

            out = load_databento_equities(cache)

            assert [t.strftime("%H:%M") for t in out.index] == [
                "09:30",
                "09:35",
                "09:40",
            ]
            assert not out.index.duplicated().any()

    def test_misfiled_foreign_ticker_files_are_excluded(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:35"],
            )

            foreign = os.path.join(cache, "IWM_5min_2026-06-22_to_2026-06-23.csv")
            self._write(foreign, "2026-06-22", ["09:30", "09:35", "09:40"])
            df = pd.read_csv(foreign, index_col=0)
            df[["open", "high", "low", "close"]] = 289.79
            df.to_csv(foreign)

            out = load_databento_equities(cache)

            assert len(out) == 2, "foreign 09:40 bar leaked into the series"
            assert not (out["close"] == 289.79).any(), "foreign prices leaked in"

    def test_conflicting_duplicate_values_are_reported_not_silently_collapsed(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:35"],
            )
            other = os.path.join(cache, "QQQ_5min_restated.csv")
            self._write(other, "2026-06-22", ["09:30", "09:35"])
            df = pd.read_csv(other, index_col=0)
            df["close"] = 999.0
            df.to_csv(other)

            with pytest.raises(ValueError, match="disagree"):
                load_databento_equities(cache)

    def test_naive_timestamps_survive_as_eastern(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            path = os.path.join(cache, "2026", "QQQ_5min_202606.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            idx = pd.DatetimeIndex(
                [pd.Timestamp("2026-06-22 09:30"), pd.Timestamp("2026-06-22 09:35")]
            )
            pd.DataFrame(
                {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": [1, 2]},
                index=idx,
            ).rename_axis("timestamp").to_csv(path)

            out = load_databento_equities(cache)

            assert len(out) == 2, "naive bars were shifted out of the session"
            assert [t.strftime("%H:%M") for t in out.index] == ["09:30", "09:35"]
            assert str(out.index.tz) == "America/New_York"

    def test_directory_holding_only_a_foreign_ticker_is_rejected(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            self._write(
                os.path.join(cache, "2026", "IWM_5min_202606.csv"),
                "2026-06-22",
                ["09:30", "09:35"],
            )

            with pytest.raises(ValueError, match="IWM"):
                load_databento_equities(cache)

    def test_cadence_mismatch_is_rejected(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "1min")

            times = [
                f"{9 + (30 + i * 5) // 60:02d}:{(30 + i * 5) % 60:02d}"
                for i in range(60)
            ]
            self._write(
                os.path.join(cache, "2026", "QQQ_1min_202606.csv"), "2026-06-22", times
            )

            with pytest.raises(ValueError, match="cadence"):
                load_databento_equities(cache)

    def test_partially_unparseable_timestamps_raise_instead_of_vanishing(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            path = os.path.join(cache, "2026", "QQQ_5min_202606.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                fh.write("timestamp,open,high,low,close,volume\n")
                fh.write("2026-06-22 09:30:00-04:00,1,1,1,1,10\n")
                fh.write("not-a-timestamp,1,1,1,1,20\n")

            with pytest.raises(ValueError, match="timestamp"):
                load_databento_equities(cache)

    def test_finer_data_in_a_coarser_tree_is_rejected(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")

            times = [
                f"{9 + (30 + i) // 60:02d}:{(30 + i) % 60:02d}" for i in range(120)
            ]
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"), "2026-06-22", times
            )

            with pytest.raises(ValueError, match="cadence|mislabeled"):
                load_databento_equities(cache)

    def test_a_few_off_grid_bars_are_still_only_quarantined(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            times = [
                f"{9 + (30 + i * 5) // 60:02d}:{(30 + i * 5) % 60:02d}"
                for i in range(78)
            ]
            times.append("09:31")
            self._write(
                os.path.join(cache, "2026", "QQQ_5min_202606.csv"),
                "2026-06-22",
                sorted(times),
            )

            out = load_databento_equities(cache)

            assert len(out) == 78, "legitimate off-grid noise should just be dropped"

    def test_dst_crossing_mixed_offsets_load_fully(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            path = os.path.join(cache, "2026", "QQQ_5min_202603.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rows = []
            for i in range(30):
                rows.append(
                    f"2026-03-05 {9 + (30 + i * 5) // 60:02d}:"
                    f"{(30 + i * 5) % 60:02d}:00-05:00,1,1,1,1,{i}"
                )
            for i in range(30):
                rows.append(
                    f"2026-03-12 {9 + (30 + i * 5) // 60:02d}:"
                    f"{(30 + i * 5) % 60:02d}:00-04:00,1,1,1,1,{i}"
                )
            with open(path, "w") as fh:
                fh.write("timestamp,open,high,low,close,volume\n")
                fh.write("\n".join(rows) + "\n")

            out = load_databento_equities(cache)

            assert len(out) == 60, f"DST-crossing rows were dropped: got {len(out)}"
            assert str(out.index.tz) == "America/New_York"
            assert out.index.is_monotonic_increasing

    @pytest.mark.parametrize("aware_first", [True, False])
    def test_genuinely_mixed_naive_and_aware_still_raises(self, aware_first):
        from src.data.databento_loader import load_databento_equities

        aware = "2026-06-22 09:30:00-04:00,1,1,1,1,10"
        naive = "2026-06-22 09:35:00,1,1,1,1,20"
        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            path = os.path.join(cache, "2026", "QQQ_5min_202606.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rows = [aware, naive] if aware_first else [naive, aware]
            with open(path, "w") as fh:
                fh.write("timestamp,open,high,low,close,volume\n")
                fh.write("\n".join(rows) + "\n")

            with pytest.raises(ValueError, match="unparseable timestamp"):
                load_databento_equities(cache)

    def test_malformed_timestamp_string_still_raises(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            path = os.path.join(cache, "2026", "QQQ_5min_202606.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                fh.write("timestamp,open,high,low,close,volume\n")
                fh.write("2026-06-22 09:30:00-04:00,1,1,1,1,10\n")
                fh.write("total garbage here,1,1,1,1,20\n")

            with pytest.raises(ValueError, match="unparseable timestamp"):
                load_databento_equities(cache)

    def test_whitespace_padded_timestamps_are_not_treated_as_corrupt(self):
        from src.data.databento_loader import load_databento_equities

        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "QQQ", "5min")
            path = os.path.join(cache, "2026", "QQQ_5min_202606.csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rows = [
                f" 2026-06-22 {9 + (30 + i * 5) // 60:02d}:"
                f"{(30 + i * 5) % 60:02d}:00-04:00,1,1,1,1,{i}"
                for i in range(60)
            ]
            with open(path, "w") as fh:
                fh.write("timestamp,open,high,low,close,volume\n")
                fh.write("\n".join(rows) + "\n")

            out = load_databento_equities(cache)

            assert len(out) == 60, "whitespace-padded timestamps were rejected"


class TestApiRequestEndIsInclusive:
    @staticmethod
    def _run(tmp_path, monkeypatch, dl_end):
        import src.data.databento_loader as dl

        calls = {}

        mock_data = MagicMock()
        mock_data.to_csv.side_effect = lambda p: _make_sample_csv(
            p, "2026-03-30", "2026-03-31", 10
        )
        mock_client = MagicMock()
        mock_client.timeseries.get_range.side_effect = lambda **kw: (
            calls.update(kw),
            mock_data,
        )[1]
        monkeypatch.setattr(dl.db, "Historical", lambda key: mock_client)
        monkeypatch.setenv("DATABENTO_API_KEY", "fake-key")
        dl.download_databento_equities(
            symbol="QQQ", start="2026-03-01", end=dl_end, cache_dir=str(tmp_path)
        )
        return calls["end"]

    def test_bare_date_end_requests_the_next_day(self, tmp_path, monkeypatch):

        got = self._run(tmp_path, monkeypatch, "2026-03-31")
        assert got == "2026-04-01", (
            "bare-date end is exclusive at Databento: 2026-03-31 bars are never "
            "requested"
        )

    def test_midmonth_end_requests_the_next_day(self, tmp_path, monkeypatch):
        got = self._run(tmp_path, monkeypatch, "2026-03-15")
        assert got == "2026-03-16"

    def test_already_timestamped_end_is_passed_through_unchanged(
        self, tmp_path, monkeypatch
    ):

        got = self._run(tmp_path, monkeypatch, "2026-04-01T00:00:00")
        assert got == "2026-04-01T00:00:00"

    def test_lowercase_t_timestamp_is_passed_through_unchanged(
        self, tmp_path, monkeypatch
    ):

        got = self._run(tmp_path, monkeypatch, "2026-03-31t14:30Z")
        assert got == "2026-03-31t14:30Z"


class TestLegacySliceCacheInvalidation:
    @staticmethod
    def _client_factory(monkeypatch):
        import src.data.databento_loader as dl

        calls = {"n": 0}
        mock_data = MagicMock()
        mock_data.to_csv.side_effect = lambda p: _make_sample_csv(
            p, "2026-04-01", "2026-04-30", 20
        )
        mock_client = MagicMock()

        def _get_range(**kw):
            calls["n"] += 1
            return mock_data

        mock_client.timeseries.get_range.side_effect = _get_range
        monkeypatch.setattr(dl.db, "Historical", lambda key: mock_client)
        monkeypatch.setenv("DATABENTO_API_KEY", "fake-key")
        return calls

    def test_pre_fix_slice_missing_the_final_session_is_rejected(
        self, tmp_path, monkeypatch
    ):

        cache_dir = str(tmp_path)
        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2026-04-01_to_2026-04-30.csv"),
            start="2026-04-01",
            end="2026-04-29",
            n_bars=20,
        )
        calls = self._client_factory(monkeypatch)
        download_databento_equities(
            symbol="QQQ", start="2026-04-01", end="2026-04-30", cache_dir=cache_dir
        )
        assert calls["n"] == 1, "stale cache slice was served as a cache hit"

    def test_slice_covering_the_final_session_is_a_cache_hit(
        self, tmp_path, monkeypatch
    ):
        cache_dir = str(tmp_path)
        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2026-04-01_to_2026-04-30.csv"),
            start="2026-04-01",
            end="2026-04-30",
            n_bars=20,
        )
        calls = self._client_factory(monkeypatch)
        result = download_databento_equities(
            symbol="QQQ", start="2026-04-01", end="2026-04-30", cache_dir=cache_dir
        )
        assert calls["n"] == 0, "valid cache was invalidated"
        assert result.endswith("QQQ_1min_2026-04-01_to_2026-04-30.csv")

    def test_month_end_slice_missing_its_session_is_rejected(
        self, tmp_path, monkeypatch
    ):

        cache_dir = str(tmp_path)
        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2026-03-01_to_2026-03-31.csv"),
            start="2026-03-02",
            end="2026-03-30",
            n_bars=20,
        )
        calls = self._client_factory(monkeypatch)
        download_databento_equities(
            symbol="QQQ", start="2026-03-01", end="2026-03-31", cache_dir=cache_dir
        )
        assert calls["n"] == 1

    def test_weekend_end_slice_keeps_the_buffer_only_check(self, tmp_path, monkeypatch):

        cache_dir = str(tmp_path)
        _make_sample_csv(
            os.path.join(cache_dir, "QQQ_1min_2026-04-01_to_2026-04-04.csv"),
            start="2026-04-01",
            end="2026-04-03",
            n_bars=20,
        )
        calls = self._client_factory(monkeypatch)
        result = download_databento_equities(
            symbol="QQQ", start="2026-04-01", end="2026-04-04", cache_dir=cache_dir
        )
        assert calls["n"] == 0, "weekend/holiday end invalidated a valid cache"
        assert result.endswith("QQQ_1min_2026-04-01_to_2026-04-04.csv")
