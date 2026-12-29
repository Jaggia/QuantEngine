import numpy as np
import pandas as pd
import pytest

from src.data.aggregator import aggregate_1m_to_5m, aggregate_to_Nmin


def _make_1m(
    start: str, periods: int, tz: str = "America/New_York", **kwargs
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="1min", tz=tz)
    n = len(idx)
    data = {
        "open": np.broadcast_to(kwargs.get("open", 100.0), n).copy().astype(float),
        "high": np.broadcast_to(kwargs.get("high", 101.0), n).copy().astype(float),
        "low": np.broadcast_to(kwargs.get("low", 99.0), n).copy().astype(float),
        "close": np.broadcast_to(kwargs.get("close", 100.0), n).copy().astype(float),
        "volume": np.broadcast_to(kwargs.get("volume", 1000.0), n).copy().astype(float),
    }
    return pd.DataFrame(data, index=idx)


class TestOHLCVAggregation:
    def test_open_is_first(self):
        opens = [10.0, 20.0, 30.0, 40.0, 50.0]
        df = _make_1m("2025-01-02 09:30", 5, open=opens)
        result = aggregate_1m_to_5m(df)
        assert result["open"].iloc[0] == pytest.approx(10.0)

    def test_high_is_max(self):
        highs = [101.0, 105.0, 102.0, 103.0, 100.0]
        df = _make_1m("2025-01-02 09:30", 5, high=highs)
        result = aggregate_1m_to_5m(df)
        assert result["high"].iloc[0] == pytest.approx(105.0)

    def test_low_is_min(self):
        lows = [99.0, 96.0, 98.0, 97.0, 99.0]
        df = _make_1m("2025-01-02 09:30", 5, low=lows)
        result = aggregate_1m_to_5m(df)
        assert result["low"].iloc[0] == pytest.approx(96.0)

    def test_close_is_last(self):
        closes = [100.0, 101.0, 102.0, 103.0, 104.0]
        df = _make_1m("2025-01-02 09:30", 5, close=closes)
        result = aggregate_1m_to_5m(df)
        assert result["close"].iloc[0] == pytest.approx(104.0)

    def test_volume_is_sum(self):
        vols = [100.0, 200.0, 300.0, 400.0, 500.0]
        df = _make_1m("2025-01-02 09:30", 5, volume=vols)
        result = aggregate_1m_to_5m(df)
        assert result["volume"].iloc[0] == pytest.approx(1500.0)

    def test_bar_labeled_with_window_start(self):
        df = _make_1m("2025-01-02 09:30", 5)
        result = aggregate_1m_to_5m(df)
        ts = result.index[0]
        assert (ts.hour, ts.minute) == (9, 30)

    def test_ten_bars_produce_two_windows(self):
        df = _make_1m("2025-01-02 09:30", 10)
        result = aggregate_1m_to_5m(df)
        assert len(result) == 2


class TestTimeFilter:
    def test_premarket_bucket_excluded(self):

        df = _make_1m("2025-01-02 09:25", 10)
        result = aggregate_1m_to_5m(df)
        assert len(result) == 1
        assert (result.index[0].hour, result.index[0].minute) == (9, 30)

    def test_post_market_bucket_excluded(self):

        df = _make_1m("2025-01-02 15:50", 15)
        result = aggregate_1m_to_5m(df)
        bar_times = {(t.hour, t.minute) for t in result.index}
        assert (16, 0) not in bar_times
        assert (15, 55) in bar_times

    def test_all_bars_within_rth(self):

        df = _make_1m("2025-01-02 09:30", 395)
        result = aggregate_1m_to_5m(df)
        for ts in result.index:
            assert (ts.hour * 60 + ts.minute) >= (9 * 60 + 30)
            assert (ts.hour * 60 + ts.minute) <= (15 * 60 + 55)


class TestWeekdayFilter:
    def test_saturday_excluded(self):

        df = _make_1m("2025-01-04 09:30", 5)
        result = aggregate_1m_to_5m(df)
        assert len(result) == 0

    def test_sunday_excluded(self):

        df = _make_1m("2025-01-05 09:30", 5)
        result = aggregate_1m_to_5m(df)
        assert len(result) == 0

    def test_weekday_kept(self):

        df = _make_1m("2025-01-06 09:30", 5)
        result = aggregate_1m_to_5m(df)
        assert len(result) == 1


class TestOptionalColumns:
    def test_symbol_carried_forward(self):
        df = _make_1m("2025-01-02 09:30", 5)
        df["symbol"] = "QQQ"
        result = aggregate_1m_to_5m(df)
        assert "symbol" in result.columns
        assert result["symbol"].iloc[0] == "QQQ"

    def test_trade_count_summed(self):
        df = _make_1m("2025-01-02 09:30", 5)
        df["trade_count"] = 10
        result = aggregate_1m_to_5m(df)
        assert "trade_count" in result.columns
        assert result["trade_count"].iloc[0] == pytest.approx(50.0)

    def test_vwap_dropped(self):
        df = _make_1m("2025-01-02 09:30", 5)
        df["vwap"] = 100.0
        result = aggregate_1m_to_5m(df)
        assert "vwap" not in result.columns

    def test_missing_optional_columns_no_error(self):
        df = _make_1m("2025-01-02 09:30", 5)
        result = aggregate_1m_to_5m(df)
        assert set(result.columns) == {"open", "high", "low", "close", "volume"}


class TestNaNHandling:
    def test_empty_windows_dropped(self):

        cluster_a = _make_1m("2025-01-02 09:30", 5)
        cluster_b = _make_1m("2025-01-02 09:40", 5)
        df = pd.concat([cluster_a, cluster_b]).sort_index()

        result = aggregate_1m_to_5m(df)

        bar_minutes = [t.minute for t in result.index]
        assert 35 not in bar_minutes
        assert 30 in bar_minutes
        assert 40 in bar_minutes


def _make_5m(
    start: str, periods: int, tz: str = "America/New_York", **kwargs
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="5min", tz=tz)
    n = len(idx)
    data = {
        "open": np.broadcast_to(kwargs.get("open", 100.0), n).copy().astype(float),
        "high": np.broadcast_to(kwargs.get("high", 101.0), n).copy().astype(float),
        "low": np.broadcast_to(kwargs.get("low", 99.0), n).copy().astype(float),
        "close": np.broadcast_to(kwargs.get("close", 100.0), n).copy().astype(float),
        "volume": np.broadcast_to(kwargs.get("volume", 1000.0), n).copy().astype(float),
    }
    return pd.DataFrame(data, index=idx)


class TestAggregateToNmin:
    def test_5m_to_15m_three_bars_collapse(self):
        df = _make_5m("2025-01-02 09:30", 3)
        result = aggregate_to_Nmin(df, 15)
        assert len(result) == 1

    def test_5m_to_15m_ohlcv_rules(self):
        opens = [10.0, 20.0, 30.0]
        highs = [15.0, 25.0, 35.0]
        lows = [5.0, 15.0, 25.0]
        closes = [12.0, 22.0, 32.0]
        vols = [100.0, 200.0, 300.0]
        df = _make_5m(
            "2025-01-02 09:30",
            3,
            open=opens,
            high=highs,
            low=lows,
            close=closes,
            volume=vols,
        )
        result = aggregate_to_Nmin(df, 15)
        assert result["open"].iloc[0] == pytest.approx(10.0)
        assert result["high"].iloc[0] == pytest.approx(35.0)
        assert result["low"].iloc[0] == pytest.approx(5.0)
        assert result["close"].iloc[0] == pytest.approx(32.0)
        assert result["volume"].iloc[0] == pytest.approx(600.0)

    def test_partial_candle_kept_by_default(self):

        df = _make_5m("2025-01-02 09:30", 4)
        result = aggregate_to_Nmin(df, 15)
        assert len(result) == 2

    def test_partial_candle_dropped_when_requested(self):
        df = _make_5m("2025-01-02 09:30", 4)
        result = aggregate_to_Nmin(df, 15, drop_incomplete=True)
        assert len(result) == 1
        assert result.index[0].minute == 30

    def test_dropping_incomplete_keeps_full_buckets_intact(self):
        df = _make_5m("2025-01-02 09:30", 6)
        kept = aggregate_to_Nmin(df, 15, drop_incomplete=True)
        assert len(kept) == 2

    def test_partial_bucket_understates_volume(self):
        df = _make_5m("2025-01-02 09:30", 4, volume=[100.0, 100.0, 100.0, 100.0])
        result = aggregate_to_Nmin(df, 15)
        full_bucket_volume = result["volume"].iloc[0]
        partial_bucket_volume = result["volume"].iloc[1]
        assert full_bucket_volume == pytest.approx(300.0)
        assert partial_bucket_volume == pytest.approx(100.0)
        assert partial_bucket_volume < full_bucket_volume

    def test_empty_gap_window_dropped(self):

        cluster_a = _make_5m("2025-01-02 09:30", 3)
        cluster_b = _make_5m("2025-01-02 10:00", 3)
        df = pd.concat([cluster_a, cluster_b]).sort_index()
        result = aggregate_to_Nmin(df, 15)
        bar_minutes = [t.minute for t in result.index]
        assert 45 not in bar_minutes
        assert 30 in bar_minutes
        assert 0 in bar_minutes

    def test_no_time_filter_applied(self):

        df = _make_5m("2025-01-02 08:00", 6)
        result = aggregate_to_Nmin(df, 15)
        assert len(result) == 2

        assert result.index[0].hour == 8

    def test_n5_on_1m_matches_aggregate_1m_to_5m_core(self):
        df_1m = _make_1m(
            "2025-01-02 09:30",
            10,
            open=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            high=[20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
            low=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            close=[15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            volume=[100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        )
        result_generic = aggregate_to_Nmin(df_1m, 5)
        result_specific = aggregate_1m_to_5m(df_1m)

        assert len(result_generic) == len(result_specific)
        for col in ["open", "high", "low", "close", "volume"]:
            np.testing.assert_allclose(
                result_generic[col].values, result_specific[col].values
            )


def test_utc_minutes_are_filtered_by_new_york_session():
    df = _make_1m("2025-01-02 09:30", 390)
    expected = aggregate_1m_to_5m(df)
    result = aggregate_1m_to_5m(df.tz_convert("UTC"))
    pd.testing.assert_frame_equal(result, expected)
    assert len(result) == 78


def test_naive_minutes_are_read_as_new_york_time():
    df = _make_1m("2025-01-02 09:30", 390)
    result = aggregate_1m_to_5m(df.tz_localize(None))
    pd.testing.assert_frame_equal(result, aggregate_1m_to_5m(df))


def test_naive_minutes_across_a_clock_change():
    idx = pd.date_range("2025-10-31 00:00", "2025-11-03 23:59", freq="1min")
    df = pd.DataFrame(
        dict(open=1.0, high=1.0, low=1.0, close=1.0, volume=1), index=idx
    )
    assert len(aggregate_1m_to_5m(df)) == 156


class TestLateFirstPrint:
    """A 5-minute bar whose first minute is missing is marked, not dropped."""

    @staticmethod
    def _minutes(drop=()):
        idx = pd.date_range("2025-01-02 09:30", periods=15, freq="1min", tz="America/New_York")
        df = pd.DataFrame({c: np.arange(100.0, 115.0) for c in ("open", "high", "low", "close")},
                          index=idx).assign(volume=10)
        return df.drop([idx[i] for i in drop])

    def test_a_bar_without_its_first_minutes_is_marked(self):
        out = aggregate_1m_to_5m(self._minutes(drop=(5, 6, 7)))
        assert out["open_is_late"].tolist() == [False, True, False]
        assert out["open"].tolist() == [100.0, 108.0, 110.0]

    def test_a_missing_later_minute_is_not_marked(self):
        assert "open_is_late" not in aggregate_1m_to_5m(self._minutes(drop=(6, 9)))

    def test_complete_bars_are_unchanged(self):
        out = aggregate_1m_to_5m(self._minutes())
        assert list(out.columns) == ["open", "high", "low", "close", "volume"]
        assert len(out) == 3

    def test_the_mark_survives_the_monthly_cache(self, tmp_path):
        from src.data.databento_loader import aggregate_and_save_monthly, load_databento_equities

        cache = tmp_path / "QQQ" / "5min"
        aggregate_and_save_monthly(self._minutes(), 2025, 1, str(cache))  # older, complete slice
        later = self._minutes(drop=(5,))
        later.index += pd.Timedelta(days=1)
        aggregate_and_save_monthly(later, 2025, 1, str(cache))

        out = load_databento_equities(str(cache))

        assert out["open_is_late"].dtype == bool
        assert list(out.index[out["open_is_late"]]) == [
            pd.Timestamp("2025-01-03 09:35", tz="America/New_York")]

    def test_an_unmarked_copy_of_the_same_bar_is_not_a_conflict(self, tmp_path):
        from src.data.databento_loader import load_databento_equities

        cache = tmp_path / "QQQ" / "5min"
        (cache / "2025").mkdir(parents=True)
        bars = aggregate_1m_to_5m(self._minutes(drop=(5,)))
        bars.drop(columns="open_is_late").to_csv(cache / "QQQ_5min_a.csv")
        bars.to_csv(cache / "2025" / "QQQ_5min_202501.csv")

        assert load_databento_equities(str(cache))["open_is_late"].tolist() == [False, True, False]
