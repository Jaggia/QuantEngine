import logging

import pandas as pd
import pytest

from src.data.thetadata_loader import ThetaDataOptionsLoader

SYM = "QQQ   240312C00439000"


def _write_csv(cache_dir, symbol, rows):
    df = pd.DataFrame(rows)
    df = df.set_index("timestamp")
    path = cache_dir / (symbol.replace(" ", "_") + ".csv")
    df.to_csv(path)
    return path


def _rows(*minutes, day="2024-03-08"):
    return [
        {
            "timestamp": f"{day} {h:02d}:{m:02d}:00+00:00",
            "open": 1.0,
            "high": 1.1,
            "low": 0.9,
            "close": 1.05,
            "volume": 5,
        }
        for h, m in minutes
    ]


def _write_malformed_csv(path):
    path.write_bytes(
        b"timestamp,open,high,low,close,volume\n2024-03-08 14:30:00+00:00,1\n3,4,5,6,7,8,9\n"
    )


class TestLoadOptionBarsFromDisk:
    def test_returns_parsed_bars(self, tmp_path):
        _write_csv(tmp_path, SYM, _rows((14, 30), (14, 31)))
        ld = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
        df = ld.load_option_bars(SYM, None, None)
        assert len(df) == 2
        assert isinstance(df.index, pd.DatetimeIndex)
        assert str(df.index.tz) == "America/New_York"

    def test_missing_file_returns_empty(self, tmp_path):
        ld = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
        df = ld.load_option_bars(SYM, None, None)
        assert df.empty

    def test_empty_file_returns_empty(self, tmp_path):
        path = tmp_path / (SYM.replace(" ", "_") + ".csv")
        pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        ).to_csv(
            path,
            index=False,
        )
        ld = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
        df = ld.load_option_bars(SYM, None, None)
        assert df.empty

    def test_unreadable_file_returns_empty_and_warns(self, tmp_path, caplog):
        path = tmp_path / (SYM.replace(" ", "_") + ".csv")
        _write_malformed_csv(path)
        ld = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
        with caplog.at_level(logging.WARNING):
            df = ld.load_option_bars(SYM, None, None)
        assert df.empty
        assert "Failed to read" in caplog.text

    def test_window_filtering(self, tmp_path):
        _write_csv(tmp_path, SYM, _rows((14, 30), (14, 31), (14, 32)))
        ld = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
        start = pd.Timestamp("2024-03-08 14:31:00", tz="UTC")
        df = ld.load_option_bars(SYM, start, None)
        assert len(df) == 2

    def test_duplicates_deduped(self, tmp_path):
        rows = _rows((14, 30), (14, 30))
        _write_csv(tmp_path, SYM, rows)
        ld = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
        df = ld.load_option_bars(SYM, None, None)
        assert len(df) == 1


class TestLoadOptionBarsFromMemory:
    def test_preloaded_symbol_skips_disk(self, tmp_path):
        idx = pd.DatetimeIndex(
            pd.to_datetime(["2024-03-08 09:30"]).tz_localize("America/New_York"),
        )
        preloaded_df = pd.DataFrame(
            {
                "open": [1.0],
                "high": [1.1],
                "low": [0.9],
                "close": [1.05],
                "volume": [5],
            },
            index=idx,
        )
        key = SYM.replace(" ", "_")
        ld = ThetaDataOptionsLoader(
            cache_dir=str(tmp_path), preloaded={key: preloaded_df}
        )
        assert ld.preload_count == 1
        df = ld.load_option_bars(SYM, None, None)
        assert len(df) == 1
        assert df["close"].iloc[0] == 1.05


class TestPreloadAllHappyPath:
    def test_loads_all_valid_csvs(self, tmp_path):
        _write_csv(tmp_path, SYM, _rows((14, 30), (14, 31)))
        sym2 = "QQQ   240312P00439000"
        _write_csv(tmp_path, sym2, _rows((14, 30)))
        ld = ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))
        assert ld.preload_count == 2

    def test_no_files_is_a_noop(self, tmp_path):
        ld = ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))
        assert ld.preload_count == 0


class TestPreloadAllErrorHandling:
    def test_empty_file_logged_at_debug_and_counted_separately(self, tmp_path, caplog):
        good_sym = SYM
        _write_csv(tmp_path, good_sym, _rows((14, 30)))
        empty_sym = "QQQ   240312P00439000"
        pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        ).to_csv(
            tmp_path / (empty_sym.replace(" ", "_") + ".csv"),
            index=False,
        )
        with caplog.at_level(logging.DEBUG):
            ld = ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))
        assert ld.preload_count == 1
        debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
        assert any("empty" in r.message for r in debug_records)
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert not warning_records, "An empty file must not be logged as a WARNING"

    def test_parse_error_logged_at_warning_with_filename_and_exception(
        self, tmp_path, caplog
    ):
        good_sym = SYM
        _write_csv(tmp_path, good_sym, _rows((14, 30)))
        bad_sym = "QQQ   240312P00439000"
        bad_path = tmp_path / (bad_sym.replace(" ", "_") + ".csv")
        _write_malformed_csv(bad_path)

        with caplog.at_level(logging.WARNING):
            with pytest.raises(RuntimeError, match="failed to parse"):
                ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any(str(bad_path) in r.message for r in warning_records), (
            "Expected a WARNING log naming the specific failed file"
        )

    def test_parse_error_ratio_under_threshold_does_not_raise(self, tmp_path):
        for i in range(150):
            sym = f"QQQ   2403{i:02d}C00439000"
            _write_csv(tmp_path, sym, _rows((14, 30)))

        bad_path = tmp_path / "QQQ___240399C00999000.csv"
        _write_malformed_csv(bad_path)

        ld = ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))
        assert ld.preload_count == 150

    def test_parse_error_ratio_over_threshold_raises(self, tmp_path):
        _write_csv(tmp_path, SYM, _rows((14, 30)))
        for i in range(5):
            bad_path = tmp_path / f"QQQ___24031{i}P00439000.csv"
            _write_malformed_csv(bad_path)

        with pytest.raises(RuntimeError, match="threshold"):
            ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))

    def test_custom_threshold_is_honored(self, tmp_path):
        _write_csv(tmp_path, SYM, _rows((14, 30)))
        bad_path = tmp_path / "QQQ___240399C00439000.csv"
        _write_malformed_csv(bad_path)

        ld = ThetaDataOptionsLoader.preload_all(
            cache_dir=str(tmp_path),
            max_parse_error_ratio=0.6,
        )
        assert ld.preload_count == 1


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("blank", [float("nan"), 0.0])
def test_minutes_without_a_trade_are_not_prints(tmp_path, preload, blank):
    rows = _rows((14, 30), (14, 31), (14, 32))
    rows[1].update(open=blank, high=blank, low=blank, close=blank, volume=0)
    _write_csv(tmp_path, SYM, rows)
    make = ThetaDataOptionsLoader.preload_all if preload else ThetaDataOptionsLoader
    df = make(cache_dir=str(tmp_path)).load_option_bars(SYM, None, None)
    assert df.index.strftime("%H:%M").tolist() == ["09:30", "09:32"]


def test_contract_that_never_traded_is_empty(tmp_path):
    rows = _rows((14, 30), (14, 31))
    for row in rows:
        row.update(open=None, high=None, low=None, close=None, volume=0)
    _write_csv(tmp_path, SYM, rows)
    assert ThetaDataOptionsLoader(str(tmp_path)).load_option_bars(SYM, None, None).empty
    assert ThetaDataOptionsLoader.preload_all(str(tmp_path)).preload_count == 0


def test_missing_cache_folder_is_an_error_and_is_not_created(tmp_path):
    from src.data.databento_loader import DatabentoOptionsLoader
    from src.data.nbbo_quote_loader import NBBOQuoteOptionsLoader

    missing = tmp_path / "optoins"
    for make in (
        lambda: ThetaDataOptionsLoader(cache_dir=str(missing)),
        lambda: ThetaDataOptionsLoader.preload_all(cache_dir=str(missing)),
        lambda: DatabentoOptionsLoader(None, cache_dir=str(missing)),
        lambda: NBBOQuoteOptionsLoader(cache_dir=str(missing)),
    ):
        with pytest.raises(FileNotFoundError, match="cache not found: .*optoins"):
            make()
    assert not missing.exists()
