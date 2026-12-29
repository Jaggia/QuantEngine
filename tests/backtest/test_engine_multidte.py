import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine
from src.data.multidte_loader import MultiDteOptionsLoader
from tests.conftest import MockStrategy

NY = "America/New_York"


def _bars(day="2024-03-08", n=12, px=440.2):
    idx = pd.date_range(f"{day} 09:30", periods=n, freq="5min", tz=NY)
    return pd.DataFrame(
        {
            "open": px,
            "high": px * 1.0005,
            "low": px * 0.9995,
            "close": px,
            "volume": 1_000_000,
        },
        index=idx,
    )


def _cfg(tmp_path, rule="trading_sessions", dte=2, source="thetadata_multidte"):
    return {
        "strategy": {"trade_mode": "options", "initial_capital": 100_000},
        "exits": {
            "profit_target_pct": 50.0,
            "stop_loss_pct": 50.0,
            "eod_close": False,
            "opposite_signal": False,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct_of_premium": 0.0},
        "options": {
            "target_dte": dte,
            "strike_selection": "1_OTM",
            "sigma": 0.18,
            "expiry_rule": rule,
        },
        "data": {
            "options_loader_source": source,
            "thetadata_multidte_dir": str(tmp_path),
            "thetadata_options_dir": str(tmp_path),
        },
    }


def _write_contract(tmp_path, sym, day="2024-03-08", px=2.0):
    idx = pd.date_range(f"{day} 09:30", periods=70, freq="1min", tz=NY)
    pd.DataFrame(
        {"timestamp": idx, "open": px, "high": px, "low": px, "close": px, "volume": 3}
    ).to_csv(tmp_path / (sym.replace(" ", "_") + ".csv"), index=False)


def _engine(cfg, df):
    sig = pd.Series(0, index=df.index)
    sig.iloc[1] = 1
    return BacktestEngine(config=cfg, equity_data=df, strategy=MockStrategy(df, sig))


class TestLoaderSelection:
    def test_multidte_source_builds_multidte_loader(self, tmp_path):
        eng = _engine(_cfg(tmp_path), _bars())
        ld = eng.options_loader
        assert isinstance(ld, MultiDteOptionsLoader)
        assert ld.target_dte_sessions == 2

    def test_multidte_source_requires_session_rule(self, tmp_path):
        eng = _engine(_cfg(tmp_path, rule="calendar_days"), _bars())
        with pytest.raises(ValueError, match="trading_sessions"):
            _ = eng.options_loader

    def test_multidte_source_rejects_zero_dte(self, tmp_path):
        eng = _engine(_cfg(tmp_path, dte=0), _bars())
        with pytest.raises(ValueError, match="target_dte"):
            _ = eng.options_loader

    def test_session_rule_with_0dte_cache_loader_is_refused(self, tmp_path):

        eng = _engine(_cfg(tmp_path, source="thetadata"), _bars())
        with pytest.raises(ValueError, match="thetadata_multidte"):
            _ = eng.options_loader


class TestTwoDteRun:
    def test_friday_signal_buys_tuesday_contract(self, tmp_path):
        _write_contract(tmp_path, "QQQ   240312C00441000")
        eng = _engine(_cfg(tmp_path), _bars())
        tl = eng.run().get_trade_log()
        assert len(tl) == 1, "expected the 2-DTE entry to fill"
        row = tl.iloc[0]
        assert pd.Timestamp(row["expiry"]).date() == pd.Timestamp("2024-03-12").date()
        assert row["strike"] == 441.0 and row["entry_price"] == 2.0
        assert eng.entries_skipped_no_price == 0

    def test_missing_2dte_contract_is_a_counted_skip_not_a_0dte_fallback(
        self, tmp_path
    ):

        _write_contract(tmp_path, "QQQ   240308C00441000")
        _write_contract(tmp_path, "QQQ   240311C00441000")
        eng = _engine(_cfg(tmp_path), _bars())
        pf = eng.run()
        assert not pf.positions and not pf.closed_trades
        assert eng.entries_skipped_no_price == 1

    def test_contract_held_overnight_keeps_its_prices(self, tmp_path):
        days = ["2024-03-08", "2024-03-11", "2024-03-12"]
        bars = pd.concat([_bars(day, n=78) for day in days])
        minutes = pd.DatetimeIndex(
            [
                ts
                for day in days
                for ts in pd.date_range(f"{day} 09:30", periods=390, freq="1min", tz=NY)
            ]
        )
        jump = pd.Timestamp("2024-03-11 10:00", tz=NY)
        price = [3.5 if ts >= jump else 2.0 for ts in minutes]
        pd.DataFrame(
            {
                "timestamp": minutes, "open": price, "high": price,
                "low": price, "close": price, "volume": 3,
            }
        ).to_csv(tmp_path / "QQQ___240312C00441000.csv", index=False)

        engine = _engine(_cfg(tmp_path), bars)
        portfolio = engine.run()

        trade = portfolio.get_trade_log().iloc[0]
        assert trade["exit_reason"] == "profit_target"
        assert pd.Timestamp(trade["exit_time"]) == jump
        assert trade["pnl"] == pytest.approx(150.0)
        assert engine.options_loader.refused_wrong_dte == 0


class QuotesUntil:
    """Flat premiums, optionally with bogus prints after the contract expired."""

    def __init__(self, last_day, later=None):
        self.last_day, self.later = pd.Timestamp(last_day).date(), later

    def load_option_bars(self, symbol, start, end):
        times = pd.date_range(start, end, freq="min")
        price = [2.0 if ts.date() <= self.last_day else self.later for ts in times]
        frame = pd.DataFrame(
            dict(open=price, high=price, low=price, close=price, volume=3), index=times
        )
        return frame.dropna().astype(float)


@pytest.mark.parametrize("later", [None, 2.0, 9.0])
@pytest.mark.parametrize("safeguard", [True, False])
@pytest.mark.parametrize("intrabar", [True, False])
@pytest.mark.parametrize(
    "expiry_close, intrinsic, next_signal", [(100.0, 0.0, 0), (103.0, 3.0, -1)]
)
def test_expired_option_settles_at_intrinsic_on_the_next_session(
    later, safeguard, intrabar, expiry_close, intrinsic, next_signal
):
    first = _bars("2024-01-03", n=78, px=100.0)
    if safeguard:  # an expiry day that ends before the cutoff leaves it open too
        first = first.iloc[:60]
    first.iloc[-1, first.columns.get_loc("close")] = expiry_close
    first["high"] = first[["high", "close"]].max(axis=1)
    bars = pd.concat([first, _bars("2024-01-04", n=78, px=110.0)])
    signal = pd.Series(0, index=bars.index)
    signal.iloc[6] = 1
    signal.iloc[len(first)] = next_signal
    config = {
        "strategy": {"trade_mode": "options"},
        "exits": {
            "profit_target_pct": 300,
            "stop_loss_pct": 99,
            "eod_close": False,
            "zero_dte_safeguard": safeguard,
            "min_hold_minutes": 5000,
        },
        "options": {"target_dte": 0, "strike_selection": "ATM"},
        "backtest": {"intrabar_1min": intrabar},
    }
    engine = BacktestEngine(
        config,
        bars,
        strategy=MockStrategy(bars, signal),
        options_loader=QuotesUntil("2024-01-03", later),
    )
    trade = engine.run().get_trade_log().iloc[0]

    assert trade["exit_reason"] == "expiration"
    assert trade["exit_price"] == intrinsic
    assert trade["pnl"] == pytest.approx((intrinsic - 2.0) * 100)
    assert pd.Timestamp(trade["exit_time"]) == bars.index[len(first)]
    assert engine.expiry_intrinsic_settlements == 1


def test_custom_exit_rule_cannot_hold_an_expired_option():
    bars = pd.concat([_bars(day, n=78, px=100.0) for day in ("2024-01-03", "2024-01-04")])
    signal = pd.Series(0, index=bars.index)
    signal.iloc[6] = 1
    config = {
        "strategy": {"trade_mode": "options"},
        "exits": {"profit_target_pct": 300, "stop_loss_pct": 99, "eod_close": False},
        "options": {"target_dte": 0, "strike_selection": "ATM"},
    }
    trades = BacktestEngine(
        config,
        bars,
        strategy=MockStrategy(bars, signal),
        options_loader=QuotesUntil("2024-01-03"),
        exit_rule=lambda *args, **kwargs: None,
        intrabar_rule=lambda *args: None,
    ).run().get_trade_log()
    assert trades.exit_reason.tolist() == ["expiration"]
    assert trades.pnl.tolist() == [-200.0]
