import logging

import numpy as np
import pandas as pd
import pytest

import src.afml.fractional_diff as fractional_diff


def _long_series():
    index = pd.date_range("2020-01-01", periods=140, freq="D")
    return pd.Series(np.linspace(100.0, 120.0, len(index)), index=index)


def test_find_min_d_runs_real_adf_for_d1_fallback(monkeypatch):
    pvalues = iter([0.50, 0.123])

    def fake_adf(*args, **kwargs):
        return (0.0, next(pvalues), 1, 100, {}, 0.0)

    monkeypatch.setattr(fractional_diff, "adfuller", fake_adf)

    d, pvalue, result = fractional_diff.find_min_d(
        _long_series(), d_range=np.array([0.0]), significance=0.01
    )

    assert d == 1.0
    assert pvalue == 0.123
    assert not result.empty


def test_find_min_d_propagates_adf_failure(monkeypatch, caplog):
    def fail_adf(*args, **kwargs):
        raise RuntimeError("ADF failed")

    monkeypatch.setattr(fractional_diff, "adfuller", fail_adf)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError, match="ADF failed"):
            fractional_diff.find_min_d(_long_series(), d_range=np.array([0.0]))

    assert "ADF failed" in caplog.text


def test_build_fold_fracdiff_features_fits_d_on_training_rows_only(monkeypatch):
    close = _long_series()
    train_index = close.index[:120]
    output_index = close.index[115:]
    captured = {}

    def fake_find_min_d(series, **kwargs):
        captured["fit_index"] = series.index
        return 1.0, 0.001, series.diff().dropna()

    monkeypatch.setattr(fractional_diff, "find_min_d", fake_find_min_d)

    features, d, pvalue = fractional_diff.build_fold_fracdiff_features(
        close, train_index, output_index, lags=(1, 2)
    )

    assert captured["fit_index"].max() <= train_index.max()
    assert close.index[-1] not in captured["fit_index"]
    assert list(features.columns) == ["fracdiff", "fracdiff_lag1", "fracdiff_lag2"]
    assert features.index.equals(output_index)
    assert d == 1.0
    assert pvalue == 0.001
