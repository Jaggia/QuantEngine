import pytest

import pandas as pd


from src.data.provider import DataProviderProtocol, create_provider


def _make_config(source: str, **overrides) -> dict:
    cfg = {"data": {"data_source": source}}
    cfg["data"].update(overrides)
    return cfg


def _mock_dataframe() -> pd.DataFrame:
    idx = pd.date_range(
        "2026-01-02 09:30", periods=3, freq="5min", tz="America/New_York"
    )
    return pd.DataFrame(
        {
            "open": [1.0, 2.0, 3.0],
            "high": [1.5, 2.5, 3.5],
            "low": [0.5, 1.5, 2.5],
            "close": [1.2, 2.2, 3.2],
            "volume": [100, 200, 300],
        },
        index=idx,
    )


class TestProtocolCompliance:
    def test_databento_is_protocol(self):
        provider = create_provider(_make_config("databento"))
        assert isinstance(provider, DataProviderProtocol)

    def test_alpaca_is_protocol(self):
        provider = create_provider(_make_config("alpaca"))
        assert isinstance(provider, DataProviderProtocol)

    def test_tv_is_protocol(self):
        provider = create_provider(_make_config("tv"))
        assert isinstance(provider, DataProviderProtocol)

    def test_tradingview_alias(self):
        provider = create_provider(_make_config("tradingview"))
        assert isinstance(provider, DataProviderProtocol)

    def test_db_alias(self):
        provider = create_provider(_make_config("db"))
        assert isinstance(provider, DataProviderProtocol)


class TestFactory:
    def test_unknown_source_raises(self):
        with pytest.raises(ValueError, match="Unknown data source"):
            create_provider(_make_config("nonexistent"))

    def test_missing_source_key_raises(self):
        with pytest.raises((KeyError, ValueError)):
            create_provider({})


class TestSourceName:
    def test_databento_name(self):
        provider = create_provider(_make_config("databento"))
        assert provider.get_source_name() == "databento"

    def test_alpaca_name(self):
        provider = create_provider(_make_config("alpaca"))
        assert provider.get_source_name() == "alpaca"

    def test_tv_name(self):
        provider = create_provider(_make_config("tv"))
        assert provider.get_source_name() == "tv"


class TestShouldTrimEnd:
    def test_databento_trims(self):
        provider = create_provider(_make_config("databento"))
        assert provider.should_trim_end() is True

    def test_alpaca_trims(self):
        provider = create_provider(_make_config("alpaca"))
        assert provider.should_trim_end() is True

    def test_tv_does_not_trim(self):
        provider = create_provider(_make_config("tv"))
        assert provider.should_trim_end() is False


class TestLoadEquityData:
    def test_databento_delegates_to_load_databento_equities(self, monkeypatch):
        df = _mock_dataframe()
        monkeypatch.setattr(
            "src.data.provider.load_databento_equities", lambda *a, **k: df
        )
        provider = create_provider(
            _make_config("databento", databento_equities_dir="/tmp/db5m")
        )
        result = provider.load_equity_data("2026-01-02", "2026-02-01")
        assert result.equals(df)

    def test_alpaca_delegates_to_load_cached_csvs(self, monkeypatch):
        df = _mock_dataframe()
        monkeypatch.setattr("src.data.provider.load_cached_csvs", lambda *a, **k: df)
        provider = create_provider(_make_config("alpaca", equities_dir="/tmp/alp5m"))
        result = provider.load_equity_data("2026-01-02", "2026-02-01")
        assert result.equals(df)

    def test_tv_delegates_to_load_tradingview_csv(self, monkeypatch):
        df = _mock_dataframe()
        monkeypatch.setattr(
            "src.data.provider.load_tradingview_csv", lambda *a, **k: df
        )
        provider = create_provider(_make_config("tv", tv_equities_dir="/tmp/tv5m"))
        result = provider.load_equity_data("2026-01-02", "2026-02-01")
        assert result.equals(df)


class TestThetaDataProvider:
    def test_load_equity_data_raises_not_implemented(self):
        provider = create_provider(_make_config("thetadata"))
        with pytest.raises(NotImplementedError, match="ThetaData equities"):
            provider.load_equity_data("2026-01-02", "2026-02-01")

    def test_ensure_data_raises_not_implemented(self):
        provider = create_provider(_make_config("thetadata"))
        with pytest.raises(NotImplementedError, match="ThetaData equities"):
            provider.ensure_data("2026-01-02", "2026-02-01", warmup_months=3)

    def test_theta_alias_also_raises(self):
        provider = create_provider(_make_config("theta"))
        with pytest.raises(NotImplementedError):
            provider.load_equity_data(None, None)

    def test_source_name_and_trim_still_work(self):
        provider = create_provider(_make_config("thetadata"))
        assert provider.get_source_name() == "thetadata"
        assert provider.should_trim_end() is True

    def test_is_still_protocol_compliant(self):
        provider = create_provider(_make_config("thetadata"))
        assert isinstance(provider, DataProviderProtocol)


class TestEnsureData:
    def test_databento_calls_ensure_equity_data(self, monkeypatch):
        called = {}

        def fake_ensure(output_dir, start, end, warmup_months, **kwargs):
            called.update(
                output_dir=output_dir, start=start, end=end, warmup_months=warmup_months
            )

        monkeypatch.setattr("src.data.provider.ensure_equity_data", fake_ensure)
        provider = create_provider(
            _make_config("databento", databento_equities_dir="/tmp/db5m")
        )
        provider.ensure_data("2026-01-02", "2026-02-01", warmup_months=3)
        assert called["start"] == "2026-01-02"
        assert called["end"] == "2026-02-01"
        assert called["warmup_months"] == 3

    def test_alpaca_ensure_is_noop(self):
        provider = create_provider(_make_config("alpaca"))

        provider.ensure_data("2026-01-02", "2026-02-01", warmup_months=3)

    def test_tv_ensure_is_noop(self):
        provider = create_provider(_make_config("tv"))
        provider.ensure_data("2026-01-02", "2026-02-01", warmup_months=3)
