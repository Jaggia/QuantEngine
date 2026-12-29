import logging
from datetime import datetime

import pandas as pd
import pytest

from src.data.multidte_loader import MultiDteOptionsLoader, sessions_between

SYM = "QQQ   240312C00439000"


def _write(tmp_path, sym=SYM, days=("2024-03-08", "2024-03-11")):
    rows = []
    for d in days:
        for m in range(3):
            rows.append(
                {
                    "timestamp": f"{d} 09:3{m}:00-05:00"
                    if d < "2024-03-10"
                    else f"{d} 09:3{m}:00-04:00",
                    "open": 1.0 + m,
                    "high": 1.1 + m,
                    "low": 0.9 + m,
                    "close": 1.05 + m,
                    "volume": 5,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / (sym.replace(" ", "_") + ".csv"), index=False)


def _window(day, tz_off):
    return pd.Timestamp(f"{day} 09:30{tz_off}"), pd.Timestamp(f"{day} 16:00{tz_off}")


def test_two_session_request_returns_that_days_bars(tmp_path):
    _write(tmp_path)
    ld = MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=2)
    df = ld.load_option_bars(SYM, *_window("2024-03-08", "-05:00"))
    assert len(df) == 3
    assert (df.index.date == pd.Timestamp("2024-03-08").date()).all()
    assert ld.served == 1 and ld.refused_wrong_dte == 0


def test_one_session_request_is_refused_and_counted(tmp_path, caplog):
    _write(tmp_path)
    ld = MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=2)
    with caplog.at_level(logging.WARNING):
        df = ld.load_option_bars(SYM, *_window("2024-03-11", "-04:00"))
    assert df.empty
    assert ld.refused_wrong_dte == 1
    assert "sessions to expiry" in caplog.text


def test_zero_dte_request_is_refused(tmp_path):
    _write(tmp_path, days=("2024-03-12",))
    ld = MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=2)
    assert ld.load_option_bars(SYM, *_window("2024-03-12", "-04:00")).empty
    assert ld.refused_wrong_dte == 1


def test_missing_contract_is_empty_and_counted(tmp_path):
    ld = MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=2)
    assert ld.load_option_bars(SYM, *_window("2024-03-08", "-05:00")).empty
    assert ld.missing == 1


def test_rejects_non_positive_tenor(tmp_path):
    with pytest.raises(ValueError):
        MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=0)


def test_rejects_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        MultiDteOptionsLoader(cache_dir=str(tmp_path / "nope"), target_dte_sessions=2)


def test_unparseable_symbol_raises(tmp_path):
    ld = MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=2)
    with pytest.raises(ValueError):
        ld.load_option_bars("garbage", *_window("2024-03-08", "-05:00"))


class TestSessionsBetweenNewYearsObservance:
    @pytest.mark.parametrize("year", [2010, 2021, 2027])
    def test_dec_31_before_saturday_new_years_counts_as_a_session(self, year):
        assert datetime(year + 1, 1, 1).weekday() == 5
        n = sessions_between(datetime(year, 12, 29), datetime(year + 1, 1, 4))
        assert n == 4, f"Expected 4 sessions (Dec 30, Dec 31, Jan 3, Jan 4), got {n}"


def test_served_contract_stays_available_until_expiry(tmp_path):
    _write(tmp_path, days=("2024-03-08", "2024-03-11", "2024-03-12", "2024-03-13"))
    ld = MultiDteOptionsLoader(cache_dir=str(tmp_path), target_dte_sessions=2)
    assert len(ld.load_option_bars(SYM, *_window("2024-03-08", "-05:00"))) == 3
    assert len(ld.load_option_bars(SYM, *_window("2024-03-11", "-04:00"))) == 3
    assert len(ld.load_option_bars(SYM, *_window("2024-03-12", "-04:00"))) == 3
    assert ld.load_option_bars(SYM, *_window("2024-03-13", "-04:00")).empty
    assert ld.refused_wrong_dte == 1
