import gzip
import logging

import pandas as pd
import pytest

from src.data.nbbo_quote_loader import NBBOQuoteOptionsLoader, MAX_CACHED_SESSIONS

SYM = "QQQ   240102C00439000"


def _write_session_csv(cache_dir, date_str, rows):
    df = pd.DataFrame(rows)
    compact = date_str.replace("-", "")
    path = cache_dir / f"QQQ_{compact}_NBBO_1min.csv.gz"
    with gzip.open(path, "wt") as fh:
        df.to_csv(fh, index=False)
    return path


def _quote(strike, right, ts, bid, ask):
    return {"strike": strike, "right": right, "timestamp": ts, "bid": bid, "ask": ask}


class TestParseOcc:
    def test_space_padded_symbol(self):
        result = NBBOQuoteOptionsLoader.parse_occ("QQQ   240102C00439000")
        assert result == ("2024-01-02", 439.0, "C")

    def test_underscore_padded_symbol(self):
        result = NBBOQuoteOptionsLoader.parse_occ("QQQ___240102P00439500")
        assert result == ("2024-01-02", 439.5, "P")

    def test_unparseable_symbol_returns_none(self):
        assert NBBOQuoteOptionsLoader.parse_occ("garbage") is None

    def test_wrong_option_type_char_returns_none(self):
        assert NBBOQuoteOptionsLoader.parse_occ("QQQ   240102X00439000") is None


class TestSessionPaths:
    def test_session_path_format(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.session_path("2024-01-02") == str(
            tmp_path / "QQQ_20240102_NBBO_1min.csv.gz"
        )

    def test_available_sessions_lists_sorted_dates(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-05",
            [_quote(439.0, "C", "2024-01-05 09:30:00", 1.0, 1.1)],
        )
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [_quote(439.0, "C", "2024-01-02 09:30:00", 1.0, 1.1)],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.available_sessions() == ["2024-01-02", "2024-01-05"]

    def test_available_sessions_empty_dir(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.available_sessions() == []

    def test_get_cache_path_matches_session_path(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.get_cache_path(SYM) == ld.session_path("2024-01-02")

    def test_get_cache_path_unparseable_symbol_returns_empty_string(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.get_cache_path("garbage") == ""


class TestLoadOptionBarsHappyPath:
    def test_returns_ohlc_synthesized_from_mid(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(439.0, "C", "2024-01-02 09:30:00-05:00", 1.00, 1.20),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        df = ld.load_option_bars(SYM, None, None)
        assert len(df) == 1

        row = df.iloc[0]
        assert row["open"] == pytest.approx(1.10)
        assert row["close"] == pytest.approx(1.10)
        assert row["bid"] == pytest.approx(1.00)
        assert row["ask"] == pytest.approx(1.20)
        assert row["volume"] == 0

    def test_multiple_snapshots_in_one_minute_collapse_with_range(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(439.0, "C", "2024-01-02 09:30:05-05:00", 1.00, 1.10),
                _quote(439.0, "C", "2024-01-02 09:30:30-05:00", 1.10, 1.30),
                _quote(439.0, "C", "2024-01-02 09:30:50-05:00", 0.90, 1.00),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        df = ld.load_option_bars(SYM, None, None)
        assert len(df) == 1
        row = df.iloc[0]
        assert row["open"] == pytest.approx(1.05)
        assert row["close"] == pytest.approx(0.95)
        assert row["high"] == pytest.approx(1.20)
        assert row["low"] == pytest.approx(0.95)

    def test_only_requested_contract_is_returned(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(439.0, "C", "2024-01-02 09:30:00-05:00", 1.00, 1.20),
                _quote(440.0, "C", "2024-01-02 09:30:00-05:00", 0.50, 0.70),
                _quote(439.0, "P", "2024-01-02 09:30:00-05:00", 2.00, 2.20),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        df_c439 = ld.load_option_bars(SYM, None, None)
        assert len(df_c439) == 1
        assert df_c439.iloc[0]["open"] == pytest.approx(1.10)

        df_p439 = ld.load_option_bars("QQQ   240102P00439000", None, None)
        assert len(df_p439) == 1
        assert df_p439.iloc[0]["open"] == pytest.approx(2.10)

    def test_start_end_window_filtering(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(439.0, "C", "2024-01-02 09:30:00-05:00", 1.00, 1.20),
                _quote(439.0, "C", "2024-01-02 09:31:00-05:00", 1.10, 1.30),
                _quote(439.0, "C", "2024-01-02 09:32:00-05:00", 1.20, 1.40),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        start = pd.Timestamp("2024-01-02 09:31:00", tz="America/New_York")
        end = pd.Timestamp("2024-01-02 09:31:00", tz="America/New_York")
        df = ld.load_option_bars(SYM, start, end)
        assert len(df) == 1
        assert df.index[0].minute == 31


class TestLoadOptionBarsMisses:
    def test_unparseable_symbol_returns_empty(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.load_option_bars("garbage", None, None).empty

    def test_missing_session_file_returns_empty(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.load_option_bars(SYM, None, None).empty

    def test_contract_not_in_existing_session_returns_empty(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(450.0, "C", "2024-01-02 09:30:00-05:00", 1.00, 1.20),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.load_option_bars(SYM, None, None).empty

    def test_crossed_or_zero_book_quotes_are_dropped(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(439.0, "C", "2024-01-02 09:30:00-05:00", 0.0, 1.20),
                _quote(439.0, "C", "2024-01-02 09:31:00-05:00", 1.20, 1.00),
                _quote(439.0, "C", "2024-01-02 09:32:00-05:00", -0.5, 1.00),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.load_option_bars(SYM, None, None).empty

    def test_corrupt_gzip_file_logs_warning_and_returns_empty(self, tmp_path, caplog):
        path = tmp_path / "QQQ_20240102_NBBO_1min.csv.gz"
        path.write_bytes(b"not a real gzip file at all")
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        with caplog.at_level(logging.WARNING):
            df = ld.load_option_bars(SYM, None, None)
        assert df.empty
        assert "Failed to read NBBO session" in caplog.text

    def test_missing_required_columns_logs_warning_and_returns_empty(
        self, tmp_path, caplog
    ):
        df_bad = pd.DataFrame({"strike": [439.0], "right": ["C"]})
        path = tmp_path / "QQQ_20240102_NBBO_1min.csv.gz"
        with gzip.open(path, "wt") as fh:
            df_bad.to_csv(fh, index=False)
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        with caplog.at_level(logging.WARNING):
            result = ld.load_option_bars(SYM, None, None)
        assert result.empty
        assert "missing columns" in caplog.text

    def test_all_nan_strike_rows_dropped_leaves_empty(self, tmp_path):
        _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                {
                    "strike": "not_a_number",
                    "right": "C",
                    "timestamp": "2024-01-02 09:30:00-05:00",
                    "bid": 1.0,
                    "ask": 1.2,
                },
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.load_option_bars(SYM, None, None).empty


class TestSessionCache:
    def test_repeated_load_uses_cache_not_disk(self, tmp_path):
        path = _write_session_csv(
            tmp_path,
            "2024-01-02",
            [
                _quote(439.0, "C", "2024-01-02 09:30:00-05:00", 1.00, 1.20),
            ],
        )
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        first = ld.load_option_bars(SYM, None, None)
        assert not first.empty

        path.unlink()
        second = ld.load_option_bars(SYM, None, None)
        assert not second.empty
        assert second.iloc[0]["open"] == pytest.approx(first.iloc[0]["open"])

    def test_lru_eviction_beyond_max_cached_sessions(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        for day in range(1, MAX_CACHED_SESSIONS + 2):
            date_str = f"2024-01-{day:02d}"
            _write_session_csv(
                tmp_path,
                date_str,
                [
                    _quote(439.0, "C", f"{date_str} 09:30:00-05:00", 1.00, 1.20),
                ],
            )
            sym = f"QQQ   2401{day:02d}C00439000"
            df = ld.load_option_bars(sym, None, None)
            assert not df.empty

        assert len(ld._sessions) == MAX_CACHED_SESSIONS

        assert "2024-01-01" not in ld._sessions

    def test_missing_session_is_cached_as_empty_dict(self, tmp_path):
        ld = NBBOQuoteOptionsLoader(cache_dir=str(tmp_path))
        assert ld.load_option_bars(SYM, None, None).empty
        assert "2024-01-02" in ld._sessions
        assert ld._sessions["2024-01-02"] == {}


TSYM = "TEST  240102C00439000"
TSYM_LATER = "TEST  240104C00439000"
TSYM_PUT = "TEST  240102P00440000"


def _write_test_session(cache_dir, date_str, rows):
    path = cache_dir / f"TEST_{date_str.replace('-', '')}_NBBO_1min.csv.gz"
    with gzip.open(path, "wt") as fh:
        pd.DataFrame(rows).to_csv(fh, index=False)
    return path


def _loader(cache_dir):
    return NBBOQuoteOptionsLoader(cache_dir=str(cache_dir), underlying="TEST")


def _exp_quote(expiration, strike, right, ts, bid, ask):
    row = _quote(strike, right, ts, bid, ask)
    row["expiration"] = expiration
    return row


class TestExpirationColumn:
    """A session file may carry an ``expiration`` column with several expiries."""

    def test_multi_expiry_file_serves_only_the_requested_expiry(self, tmp_path):
        _write_test_session(
            tmp_path,
            "2024-01-02",
            [
                _exp_quote("2024-01-02", 439.0, "C", "2024-01-02 09:30:00-05:00", 1.0, 1.2),
                _exp_quote("2024-01-02", 439.0, "C", "2024-01-02 09:31:00-05:00", 1.1, 1.3),
                _exp_quote("2024-01-04", 439.0, "C", "2024-01-02 09:30:00-05:00", 5.0, 5.2),
                _exp_quote("2024-01-04", 439.0, "C", "2024-01-02 09:31:00-05:00", 5.1, 5.3),
            ],
        )
        ld = _loader(tmp_path)
        df = ld.load_option_bars(TSYM, None, None)
        assert len(df) == 2
        assert df["open"].tolist() == pytest.approx([1.1, 1.2])
        assert df["high"].tolist() == pytest.approx([1.1, 1.2])
        assert df["low"].tolist() == pytest.approx([1.1, 1.2])
        assert df["bid"].tolist() == pytest.approx([1.0, 1.1])
        assert df["ask"].tolist() == pytest.approx([1.2, 1.3])

    @pytest.mark.parametrize(
        "wanted, other",
        [
            ("2024-01-02", "2024-01-04"),
            (20240102, 20240104),
            ("2024-01-02T00:00:00", "2024-01-04T00:00:00"),
            ("2024-01-02 16:00:00-05:00", "2024-01-04 16:00:00-05:00"),
            ("2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z"),
        ],
    )
    def test_expiration_forms_are_recognised(self, tmp_path, wanted, other):
        _write_test_session(
            tmp_path,
            "2024-01-02",
            [
                _exp_quote(other, 439.0, "C", "2024-01-02 09:30:00-05:00", 5.0, 5.2),
                _exp_quote(wanted, 439.0, "C", "2024-01-02 09:30:00-05:00", 1.0, 1.2),
            ],
        )
        ld = _loader(tmp_path)
        df = ld.load_option_bars(TSYM, None, None)
        assert len(df) == 1
        row = df.iloc[0]
        for col in ("open", "high", "low", "close"):
            assert row[col] == pytest.approx(1.1)
        assert row["bid"] == pytest.approx(1.0)

    def test_unparseable_expiration_raises(self, tmp_path):
        _write_test_session(
            tmp_path,
            "2024-01-02",
            [
                _exp_quote("2024-01-02", 439.0, "C", "2024-01-02 09:30:00-05:00", 1.0, 1.2),
                _exp_quote("next friday", 439.0, "C", "2024-01-02 09:30:00-05:00", 5.0, 5.2),
            ],
        )
        ld = _loader(tmp_path)
        with pytest.raises(ValueError, match="expiration"):
            ld.load_option_bars(TSYM, None, None)

    def test_file_without_the_requested_expiry_returns_empty_and_logs(
        self, tmp_path, caplog
    ):
        _write_test_session(
            tmp_path,
            "2024-01-02",
            [
                _exp_quote("2024-01-04", 439.0, "C", "2024-01-02 09:30:00-05:00", 5.0, 5.2),
            ],
        )
        ld = _loader(tmp_path)
        with caplog.at_level(logging.WARNING):
            df = ld.load_option_bars(TSYM, None, None)
        assert df.empty
        assert ld._sessions["2024-01-02"] == {}
        assert "2024-01-02" in caplog.text
        assert "expiration" in caplog.text

    def test_later_expiry_is_not_served_from_an_earlier_session_file(self, tmp_path):
        _write_test_session(
            tmp_path,
            "2024-01-02",
            [
                _exp_quote("2024-01-04", 439.0, "C", "2024-01-02 09:30:00-05:00", 5.0, 5.2),
            ],
        )
        ld = _loader(tmp_path)
        assert ld.load_option_bars(TSYM_LATER, None, None).empty

    def test_single_matching_expiry_equals_file_without_column(self, tmp_path):
        rows = [
            _quote(439.0, "C", "2024-01-02 09:30:05-05:00", 1.00, 1.10),
            _quote(439.0, "C", "2024-01-02 09:30:40-05:00", 1.10, 1.30),
            _quote(439.0, "C", "2024-01-02 09:31:00-05:00", 1.20, 1.40),
            _quote(440.0, "P", "2024-01-02 09:31:00-05:00", 2.00, 2.20),
        ]
        plain_dir = tmp_path / "plain"
        tagged_dir = tmp_path / "tagged"
        plain_dir.mkdir()
        tagged_dir.mkdir()
        _write_test_session(plain_dir, "2024-01-02", rows)
        _write_test_session(
            tagged_dir, "2024-01-02", [dict(r, expiration="2024-01-02") for r in rows]
        )
        plain = _loader(plain_dir)
        tagged = _loader(tagged_dir)
        for sym in (TSYM, TSYM_PUT):
            pd.testing.assert_frame_equal(
                tagged.load_option_bars(sym, None, None),
                plain.load_option_bars(sym, None, None),
            )
