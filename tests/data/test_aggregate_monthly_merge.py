import os

import pandas as pd
import pytest

from src.data.databento_loader import aggregate_and_save_monthly


def _make_1m(day: str, minutes: int = 390) -> pd.DataFrame:
    idx = pd.date_range(
        f"{day} 09:30", periods=minutes, freq="1min", tz="America/New_York"
    )
    idx.name = "timestamp"
    close = pd.Series(range(minutes), dtype=float).to_numpy()
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 100,
        },
        index=idx,
    )


@pytest.fixture
def monthly_dir(tmp_path):
    return str(tmp_path / "5min")


def test_fresh_month_writes_all_bars(monthly_dir):
    out = aggregate_and_save_monthly(_make_1m("2026-09-01"), 2026, 9, monthly_dir)
    df = pd.read_csv(out)
    assert len(df) == 78


def test_mid_month_topup_merges_not_replaces(monthly_dir):

    aggregate_and_save_monthly(_make_1m("2026-09-01"), 2026, 9, monthly_dir)

    out = aggregate_and_save_monthly(_make_1m("2026-09-02"), 2026, 9, monthly_dir)
    df = pd.read_csv(out)
    days = df["timestamp"].str[:10].unique()
    assert len(df) == 156
    assert set(days) == {"2026-09-01", "2026-09-02"}


def test_overlapping_topup_dedupes_and_new_wins(monthly_dir):
    aggregate_and_save_monthly(_make_1m("2026-09-01"), 2026, 9, monthly_dir)

    overlap = pd.concat([_make_1m("2026-09-01"), _make_1m("2026-09-02")])
    overlap.loc[overlap.index.strftime("%Y-%m-%d") == "2026-09-01", "close"] = 999.0
    out = aggregate_and_save_monthly(overlap, 2026, 9, monthly_dir)
    df = pd.read_csv(out, parse_dates=["timestamp"])
    assert len(df) == 156
    day1 = df[df["timestamp"].dt.strftime("%Y-%m-%d") == "2026-09-01"]
    assert (day1["close"] == 999.0).all()


def test_bars_outside_requested_month_are_dropped(monthly_dir):

    df = pd.concat([_make_1m("2026-08-31"), _make_1m("2026-09-01")])
    out = aggregate_and_save_monthly(df, 2026, 9, monthly_dir)
    got = pd.read_csv(out)
    assert set(got["timestamp"].str[:10]) == {"2026-09-01"}


def test_out_path_returned(monthly_dir):
    out = aggregate_and_save_monthly(_make_1m("2026-09-01"), 2026, 9, monthly_dir)
    assert os.path.basename(out) == "QQQ_5min_202609.csv"


from src.data.databento_loader import merge_and_save_monthly_1m


@pytest.fixture
def monthly_1m_dir(tmp_path):
    return str(tmp_path / "1min")


def test_1m_fresh_month_writes_all_bars(monthly_1m_dir):
    out = merge_and_save_monthly_1m(_make_1m("2026-09-01"), 2026, 9, monthly_1m_dir)
    assert len(pd.read_csv(out)) == 390


def test_1m_out_path_uses_symbol(monthly_1m_dir):
    out = merge_and_save_monthly_1m(
        _make_1m("2026-09-01"), 2026, 9, monthly_1m_dir, symbol="SPY"
    )
    assert os.path.basename(out) == "SPY_1min_202609.csv"
    assert os.path.basename(os.path.dirname(out)) == "2026"


def test_1m_mid_month_topup_merges_not_replaces(monthly_1m_dir):
    merge_and_save_monthly_1m(_make_1m("2026-09-01"), 2026, 9, monthly_1m_dir)
    out = merge_and_save_monthly_1m(_make_1m("2026-09-02"), 2026, 9, monthly_1m_dir)
    df = pd.read_csv(out)
    assert len(df) == 780
    assert set(df["timestamp"].str[:10]) == {"2026-09-01", "2026-09-02"}


def test_1m_overlapping_topup_dedupes_and_new_wins(monthly_1m_dir):
    merge_and_save_monthly_1m(_make_1m("2026-09-01"), 2026, 9, monthly_1m_dir)
    overlap = pd.concat([_make_1m("2026-09-01"), _make_1m("2026-09-02")])
    overlap.loc[overlap.index.strftime("%Y-%m-%d") == "2026-09-01", "close"] = 999.0
    out = merge_and_save_monthly_1m(overlap, 2026, 9, monthly_1m_dir)
    df = pd.read_csv(out, parse_dates=["timestamp"])
    assert len(df) == 780
    assert not df["timestamp"].duplicated().any()
    day1 = df[df["timestamp"].dt.strftime("%Y-%m-%d") == "2026-09-01"]
    assert (day1["close"] == 999.0).all()


def test_1m_bars_outside_requested_month_are_dropped(monthly_1m_dir):
    df = pd.concat([_make_1m("2026-08-31"), _make_1m("2026-09-01")])
    out = merge_and_save_monthly_1m(df, 2026, 9, monthly_1m_dir)
    assert set(pd.read_csv(out)["timestamp"].str[:10]) == {"2026-09-01"}


def test_1m_result_is_sorted_by_timestamp(monthly_1m_dir):
    merge_and_save_monthly_1m(_make_1m("2026-09-02"), 2026, 9, monthly_1m_dir)
    out = merge_and_save_monthly_1m(_make_1m("2026-09-01"), 2026, 9, monthly_1m_dir)
    ts = pd.read_csv(out, parse_dates=["timestamp"])["timestamp"]
    assert ts.is_monotonic_increasing


def test_existing_utc_stamped_file_stays_utc_on_merge(monthly_dir):
    os.makedirs(monthly_dir + "/2026", exist_ok=True)
    path = os.path.join(monthly_dir, "2026", "QQQ_5min_202609.csv")
    seed = aggregate_and_save_monthly(_make_1m("2026-09-01"), 2026, 9, monthly_dir)

    utc = pd.read_csv(seed, index_col=0)
    utc.index = pd.to_datetime(utc.index, utc=True)
    utc.index.name = "timestamp"
    utc.to_csv(path)

    aggregate_and_save_monthly(_make_1m("2026-09-02"), 2026, 9, monthly_dir)

    stamps = pd.read_csv(path)["timestamp"]
    assert stamps.str.endswith("+00:00").all()
    assert len(stamps) == 156
