import logging
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.backtest.engine import BacktestEngine
from src.utils.config_schema import ConfigSchema, PositionSection
from tests.conftest import MockStrategy

logger = logging.getLogger(__name__)


def bars(n=78):
    idx = pd.date_range(
        "2024-01-03 09:30", periods=n, freq="5min", tz="America/New_York"
    )
    return pd.DataFrame(
        dict(open=400.0, high=401.0, low=399.0, close=400.0, volume=1000), index=idx
    )


def config(mode="vol_regime", **sizing):
    sizing = (
        dict(
            window=6,
            min_prior=4,
            min_contracts=1,
            max_contracts=5,
            low_contracts=4,
            mid_contracts=2,
            high_contracts=1,
        )
        | sizing
    )
    return dict(
        strategy=dict(trade_mode="options"),
        options=dict(target_dte=0),
        exits=dict(
            profit_target_pct=17.0,
            stop_loss_pct=12.0,
            eod_close=False,
            opposite_signal=False,
        ),
        costs=dict(commission_per_contract=0.0, slippage_pct_of_premium=0.0),
        position=dict(
            sizing_mode=mode,
            contracts_per_trade=2,
            **({"vol_regime": sizing} if mode == "vol_regime" else {}),
        ),
    )


def engine(cfg=None, frame=None, signal_at=None):
    frame = bars() if frame is None else frame.copy()
    signals = pd.Series(0, index=frame.index)
    if signal_at is not None:
        signals.iloc[signal_at] = 1
    return BacktestEngine(
        cfg or config(),
        frame,
        strategy=MockStrategy(frame, signals),
        options_loader=Mock(),
    )


@pytest.mark.parametrize("regime, expected", [("LOW", 4), ("MID", 2), ("HIGH", 1)])
def test_regime_allocation(regime, expected):
    eng = engine()
    eng._sizing_regimes = pd.Series([regime], index=[eng.data.index[5]])
    assert eng._compute_shares(400.0, eng.data.index[5]) == expected


@pytest.mark.parametrize("state", [None, np.nan])
def test_missing_regime_falls_back_with_clamp_and_log(state, caplog):
    eng = engine(config(min_contracts=1, max_contracts=1))
    eng._sizing_regimes = pd.Series([state], index=[eng.data.index[5]])
    with caplog.at_level(logging.WARNING):
        assert eng._compute_shares(400.0, eng.data.index[5]) == 1
    assert "fallback" in caplog.text.lower()


def test_allocations_clamped():
    eng = engine(config(low_contracts=0, mid_contracts=20, high_contracts=2))
    eng._sizing_regimes = pd.Series(["LOW", "MID"], index=eng.data.index[:2])
    assert eng._compute_shares(400.0, eng.data.index[0]) == 1
    assert eng._compute_shares(400.0, eng.data.index[1]) == 5


def test_fixed_mode_characterization_and_default():
    cfg = config("fixed")
    for mode in ["fixed", None]:
        current = deepcopy(cfg)
        if mode is None:
            current["position"].pop("sizing_mode")
        eng = engine(current)
        assert eng._compute_shares(400.0) == 2
        eng.trade_mode = "equities"
        assert eng._compute_shares(400.0) == 2.0


def test_factory_warmup_and_session_reset():
    frame = pd.concat([bars(), bars().set_axis(bars().index + pd.Timedelta(days=1))])
    eng = engine(frame=frame)
    assert eng._sizing_regimes.iloc[:9].isna().all()
    assert eng._sizing_regimes.iloc[9] == "MID"
    assert eng._sizing_regimes.iloc[78:87].isna().all()


def test_prefix_invariance_and_premarket_exclusion():
    frame = bars()
    prefix = engine(frame=frame.iloc[:55])._sizing_regimes
    frame.iloc[55:, frame.columns.get_loc("high")] = 450.0
    full = engine(frame=frame)._sizing_regimes
    pd.testing.assert_series_equal(prefix, full.iloc[:55])
    pre = bars().set_axis(
        pd.date_range("2024-01-03 03:00", periods=78, freq="5min", tz=frame.index.tz)
    )
    eng = engine(frame=pd.concat([pre.iloc[:60], frame]))
    assert eng._sizing_regimes.reindex(frame.index).iloc[:9].isna().all()


def test_engine_uses_signal_bar_not_uncompleted_fill_bar(monkeypatch):
    eng = engine(signal_at=50)
    eng._sizing_regimes = pd.Series("LOW", index=eng.data.index)
    eng._sizing_regimes.iloc[50] = "MID"
    eng._sizing_regimes.iloc[51] = "HIGH"
    received = []

    def capture(signal, bar, contracts, *args):
        received.append((bar.timestamp, contracts))
        return []

    monkeypatch.setattr("src.backtest.engine.build_tranche_entries", capture)
    monkeypatch.setattr(eng, "_entry_rejected_by_zero_dte_guard", lambda *args: False)
    eng.run()
    assert received == [(eng.data.index[51], 2)]


@pytest.mark.parametrize(
    "sizing",
    [
        dict(min_contracts=4, max_contracts=3),
        dict(window=1),
        dict(min_prior=0),
        dict(low_contracts=-1),
        dict(mid_contracts=1.5),
    ],
)
def test_invalid_settings_rejected_by_schema_and_engine(sizing):
    with pytest.raises((ValidationError, ValueError)):
        PositionSection.model_validate(config(**sizing)["position"])
    with pytest.raises((ValidationError, ValueError)):
        engine(config(**sizing))


@pytest.mark.parametrize("change", ["equities", "scale_out"])
def test_unsupported_combinations_rejected(change):
    cfg = config()
    if change == "equities":
        cfg["strategy"]["trade_mode"] = "equities"
    else:
        cfg["scale_out"] = dict(enabled=True)
    with pytest.raises(ValueError, match="vol_regime"):
        ConfigSchema.model_validate(cfg)
    with pytest.raises(ValueError, match="vol_regime"):
        engine(cfg)


def test_fixed_and_default_and_warmup_fallback_have_identical_trade_logs():
    logs = []
    for mode in ["fixed", None, "vol_regime"]:
        cfg = config(mode)
        if mode is None:
            cfg["position"].pop("sizing_mode")
        eng = engine(cfg, frame=bars(8), signal_at=1)
        eng._price_fn = lambda *args, **kwargs: 1.0
        eng._load_option_day_bars = lambda *args, **kwargs: None
        logs.append(eng.run().get_trade_log())
    assert not logs[0].empty
    pd.testing.assert_frame_equal(logs[0], logs[1], check_exact=True)
    pd.testing.assert_frame_equal(logs[0], logs[2], check_exact=True)


@pytest.mark.parametrize("kind", ["reversed", "duplicate"])
def test_invalid_bar_order_rejected(kind):
    frame = bars()
    if kind == "reversed":
        frame = frame.iloc[::-1]
    else:
        frame = pd.concat([frame.iloc[:1], frame])
    with pytest.raises(ValueError, match="sorted, unique"):
        engine(frame=frame)
