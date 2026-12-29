import logging

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine
from tests.conftest import MockStrategy

NY = "America/New_York"


def _bars(day: str, start="09:30", end="15:55", px=500.2, spread=0.1):
    idx = pd.date_range(f"{day} {start}", f"{day} {end}", freq="5min", tz=NY)
    return pd.DataFrame(
        {
            "open": px,
            "high": px + spread,
            "low": px - spread,
            "close": px,
            "volume": 1e6,
        },
        index=idx,
    )


def _write_option(
    tmp_path, symbol, day, prices, start="09:30", end="15:59", lows=None, drop=None
):
    idx = pd.date_range(f"{day} {start}", f"{day} {end}", freq="1min", tz=NY)
    p = (
        np.full(len(idx), float(prices))
        if np.isscalar(prices)
        else np.asarray(prices, float)
    )
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "open": p,
            "high": p,
            "low": p.copy(),
            "close": p,
            "volume": 5,
        }
    )
    for hhmm, low in (lows or {}).items():
        ts = pd.Timestamp(f"{day} {hhmm}", tz=NY)
        df.loc[df["timestamp"] == ts, "low"] = low
    if drop is not None:
        a, b = (pd.Timestamp(f"{day} {x}", tz=NY) for x in drop)
        df = df[(df["timestamp"] < a) | (df["timestamp"] > b)]
    df.to_csv(tmp_path / f"{symbol}.csv", index=False)


def _cfg(tmp_path, **over):
    cfg = {
        "strategy": {"trade_mode": "options", "initial_capital": 10_000},
        "backtest": {"intrabar_1min": True},
        "exits": {
            "profit_target_pct": 500.0,
            "stop_loss_pct": 18.0,
            "eod_close": True,
            "eod_cutoff_time": "15:35",
            "zero_dte_cutoff_time": "15:35",
            "opposite_signal": False,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct_of_premium": 0.0},
        "options": {"target_dte": 0, "strike_selection": "1_OTM", "sigma": 0.18},
        "data": {
            "options_loader_source": "thetadata",
            "thetadata_options_dir": str(tmp_path),
        },
    }
    for path, val in over.items():
        sec, key = path.split("__")
        cfg.setdefault(sec, {})[key] = val
    return cfg


def _run(cfg, df, sig):
    eng = BacktestEngine(config=cfg, equity_data=df, strategy=MockStrategy(df, sig))
    pf = eng.run()
    return eng, pf, pf.get_trade_log()


def _signal_at(df, *stamps_and_values):
    sig = pd.Series(0, index=df.index)
    for hhmm_day, v in stamps_and_values:
        sig.loc[pd.Timestamp(hhmm_day, tz=NY)] = v
    return sig


CALL = "QQQ___241126C00501000"
DAY = "2024-11-26"


class TestEntryBarHold:
    def _scenario(self, tmp_path, min_hold, extra_lows=None):
        df = _bars(DAY)
        lows = {"09:46": 1.0}
        lows.update(extra_lows or {})
        _write_option(tmp_path, CALL, DAY, 2.0, lows=lows)
        cfg = _cfg(tmp_path, exits__min_hold_minutes=min_hold)
        sig = _signal_at(df, (f"{DAY} 09:40", 1))
        return _run(cfg, df, sig)

    def test_no_hold_stop_fires_inside_entry_bar(self, tmp_path):
        _, _, tl = self._scenario(tmp_path, 0.0)
        assert len(tl) == 1
        t = tl.iloc[0]
        assert t.exit_reason == "stop_loss"

        assert pd.Timestamp(t.exit_time) == pd.Timestamp(f"{DAY} 09:46", tz=NY)
        assert t.exit_price == pytest.approx(1.64)

    def test_hold_15_ignores_dip_inside_hold(self, tmp_path):
        _, _, tl = self._scenario(tmp_path, 15.0)
        assert len(tl) == 1
        assert tl.iloc[0].exit_reason == "eod_close"

    def test_hold_15_stop_fires_after_hold_expires(self, tmp_path):

        _, _, tl = self._scenario(tmp_path, 15.0, extra_lows={"10:00": 1.0})
        t = tl.iloc[0]
        assert t.exit_reason == "stop_loss"
        assert pd.Timestamp(t.exit_time) == pd.Timestamp(f"{DAY} 10:00", tz=NY)

    def test_hold_15_dip_one_minute_before_expiry_ignored(self, tmp_path):
        _, _, tl = self._scenario(tmp_path, 15.0, extra_lows={"09:59": 1.0})
        assert tl.iloc[0].exit_reason == "eod_close"


class TestStopSpreadNotDoubleCharged:
    def test_trigger_stop_pays_spread_only_on_entry(self, tmp_path):
        df = _bars(DAY)

        _write_option(tmp_path, CALL, DAY, 2.0, lows={"10:01": 1.0})
        cfg = _cfg(tmp_path, costs__slippage_pct_of_premium=2.0)
        _, _, tl = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", 1)))
        t = tl.iloc[0]
        assert t.exit_reason == "stop_loss"
        assert t.exit_price == pytest.approx(1.64)
        entry_cost = 2.0 * 100 * 0.02

        assert t.pnl == pytest.approx(-36.0 - entry_cost)

    def test_profit_target_unchanged(self, tmp_path):
        df = _bars(DAY)
        idx = pd.date_range(f"{DAY} 09:30", f"{DAY} 15:59", freq="1min", tz=NY)
        p = np.full(len(idx), 2.0)
        _write_option(tmp_path, CALL, DAY, p)
        csv = tmp_path / f"{CALL}.csv"
        d = pd.read_csv(csv)
        d.loc[d.timestamp.str.startswith(f"{DAY} 10:01"), "high"] = 3.0
        d.to_csv(csv, index=False)
        cfg = _cfg(
            tmp_path, costs__slippage_pct_of_premium=2.0, exits__profit_target_pct=14.0
        )
        _, _, tl = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", 1)))
        t = tl.iloc[0]
        assert t.exit_reason == "profit_target"
        assert t.exit_price == pytest.approx(2.28)
        assert t.pnl == pytest.approx(28.0 - 2.0 * 100 * 0.02)


class TestMultiDteGuard:
    @pytest.mark.parametrize("source", ["thetadata", "nbbo_quotes"])
    def test_calendar_days_dte_ge_1_from_0dte_cache_raises(self, tmp_path, source):
        df = _bars(DAY)
        cfg = _cfg(tmp_path, options__target_dte=1, data__options_loader_source=source)
        eng = BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        with pytest.raises(ValueError, match="0-DTE"):
            _ = eng.options_loader

    def test_zero_dte_thetadata_still_allowed(self, tmp_path):
        df = _bars(DAY)
        eng = BacktestEngine(
            config=_cfg(tmp_path),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        assert eng.options_loader is not None


class TestHalfDayAndExpirySettlement:
    def test_half_day_position_closed_before_early_close(self, tmp_path):
        half = "2024-11-29"
        d1 = _bars(half, end="12:55")
        d2 = _bars("2024-12-02", end="10:00")
        df = pd.concat([d1, d2])
        p = np.linspace(
            1.0, 0.5, len(pd.date_range(f"{half} 09:30", f"{half} 12:59", freq="1min"))
        )
        _write_option(tmp_path, "QQQ___241129C00501000", half, p, end="12:59")
        cfg = _cfg(tmp_path, exits__stop_loss_pct=90.0)
        _, _, tl = _run(cfg, df, _signal_at(df, (f"{half} 09:40", 1)))
        t = tl.iloc[0]

        assert t.exit_reason == "eod_close"
        assert pd.Timestamp(t.exit_time) == pd.Timestamp(f"{half} 12:40", tz=NY)

    def test_half_day_blocks_entries_after_early_cutoff(self, tmp_path):
        half = "2024-11-29"
        df = _bars(half, end="12:55")
        _write_option(tmp_path, "QQQ___241129C00501000", half, 1.0, end="12:59")
        cfg = _cfg(tmp_path, options__dte_buffer_minutes=0)
        _, _, tl = _run(cfg, df, _signal_at(df, (f"{half} 12:40", 1)))
        assert tl.empty

    def test_expired_contract_without_print_settles_at_intrinsic(self, tmp_path):

        d1 = _bars(DAY, end="12:55", px=500.2)
        d1.loc[d1.index[-1], ["close"]] = 503.0
        d2 = _bars("2024-11-27", end="10:00", px=503.0)
        df = pd.concat([d1, d2])
        _write_option(tmp_path, CALL, DAY, 0.5, end="12:59")
        cfg = _cfg(tmp_path, exits__stop_loss_pct=90.0, exits__eod_close=False)
        eng, _, tl = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", 1)))
        t = tl.iloc[0]
        assert t.exit_reason == "expiration"

        assert t.exit_price == pytest.approx(2.0)
        assert eng.expiry_intrinsic_settlements == 1


class TestStaleFallbacks:
    def _engine(self, tmp_path, **over):
        df = _bars(DAY)
        return BacktestEngine(
            config=_cfg(tmp_path, **over),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_open_fallback_refuses_stale_bar(self, tmp_path, caplog):
        _write_option(tmp_path, CALL, DAY, 2.0, end="10:00")
        eng = self._engine(tmp_path)
        with caplog.at_level(logging.WARNING):
            px = eng._get_option_price(
                0.0,
                501,
                0.0,
                "C",
                CALL,
                pd.Timestamp(f"{DAY} 11:00", tz=NY),
                field="open",
            )
        assert px is None
        assert "stale" in caplog.text.lower()

    def test_open_fallback_uses_recent_close(self, tmp_path):
        idx = pd.date_range(f"{DAY} 09:30", f"{DAY} 10:02", freq="1min", tz=NY)
        p = np.linspace(2.0, 3.0, len(idx))
        _write_option(tmp_path, CALL, DAY, p, end="10:02")
        eng = self._engine(tmp_path)
        px = eng._get_option_price(
            0.0, 501, 0.0, "C", CALL, pd.Timestamp(f"{DAY} 10:05", tz=NY), field="open"
        )

        assert px == pytest.approx(3.0)

    def test_opposite_exit_deferred_on_stale_mark(self, tmp_path, caplog):
        df = _bars(DAY)
        _write_option(tmp_path, CALL, DAY, 2.0, drop=("10:30", "12:00"))
        cfg = _cfg(tmp_path, exits__opposite_signal=True)
        sig = _signal_at(df, (f"{DAY} 09:40", 1), (f"{DAY} 11:30", -1))
        with caplog.at_level(logging.WARNING):
            eng, _, tl = _run(cfg, df, sig)
        t = tl.iloc[0]

        assert t.exit_reason != "opposite_signal"
        assert eng.stale_mark_exits_deferred == 1
        assert "stale mark" in caplog.text

    def test_eod_exit_on_stale_mark_is_logged_and_counted(self, tmp_path, caplog):
        df = _bars(DAY)
        _write_option(tmp_path, CALL, DAY, 2.0, end="14:00")
        cfg = _cfg(tmp_path)
        with caplog.at_level(logging.WARNING):
            eng, _, tl = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", 1)))
        t = tl.iloc[0]
        assert t.exit_reason == "eod_close"
        assert t.exit_price == pytest.approx(2.0)
        assert eng.stale_mark_exits == 1
        assert "stale mark" in caplog.text


def test_zero_dte_entry_guard_does_not_skip_exits_or_mtm(tmp_path):
    df = _bars(DAY)

    _write_option(tmp_path, CALL, DAY, 2.0, lows={"14:46": 1.0})
    cfg = _cfg(tmp_path, position__max_concurrent_positions=2)
    sig = _signal_at(df, (f"{DAY} 09:40", 1), (f"{DAY} 14:40", 1))
    eng, pf, tl = _run(cfg, df, sig)
    assert eng.entries_skipped_entry_guard == 1
    t = tl.iloc[0]
    assert t.exit_reason == "stop_loss"
    assert pd.Timestamp(t.exit_time) == pd.Timestamp(f"{DAY} 14:46", tz=NY)
    eq = pf.get_equity_df()
    assert pd.Timestamp(f"{DAY} 14:45", tz=NY) in set(pd.to_datetime(eq.index))


def test_opposite_signal_exits_without_reversing(tmp_path):
    df = _bars(DAY)
    _write_option(tmp_path, CALL, DAY, 2.0)
    _write_option(tmp_path, "QQQ___241126P00499000", DAY, 2.0)
    cfg = _cfg(tmp_path, exits__opposite_signal=True)
    sig = _signal_at(df, (f"{DAY} 09:40", 1), (f"{DAY} 10:30", -1))
    _, _, tl = _run(cfg, df, sig)
    assert len(tl) == 1
    assert tl.iloc[0].exit_reason == "opposite_signal"


def test_opposite_signal_equities_no_reentry():
    df = _bars(DAY, px=400.0)
    cfg = {
        "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
        "exits": {
            "profit_target_pct": 17.0,
            "stop_loss_pct": 12.0,
            "eod_close": True,
            "eod_cutoff_time": "15:35",
            "opposite_signal": True,
        },
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
    }
    sig = _signal_at(df, (f"{DAY} 09:40", 1), (f"{DAY} 10:30", -1))
    _, _, tl = _run(cfg, df, sig)
    assert list(tl.exit_reason) == ["opposite_signal"]


def test_sparse_option_print_cannot_backdate_entry(tmp_path):
    df = _bars(DAY)
    _write_option(tmp_path, CALL, DAY, 2.0, drop=("09:45", "09:48"), lows={"09:49": 1.0})
    cfg = _cfg(tmp_path, exits__min_hold_minutes=3)
    engine, _, trades = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", 1)))
    assert trades.empty
    assert engine.entries_skipped_no_price == 1


class TestEntryPriceHintIsALimit:
    """A hinted entry is a one-bar limit order, never a hindsight price."""

    def _entry(self, side, hint, **bar):
        df = _bars(DAY, px=100.0, spread=0.2)
        df["entry_price_hint"] = np.nan
        signal_ts, fill_ts = (pd.Timestamp(f"{DAY} {t}", tz=NY) for t in ("09:40", "09:45"))
        df.loc[signal_ts, "entry_price_hint"] = hint
        for column, value in bar.items():
            df.loc[fill_ts, column] = value
        cfg = {
            "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
            "exits": {"profit_target_pct": 17.0, "stop_loss_pct": 12.0, "eod_close": True,
                      "eod_cutoff_time": "15:35", "opposite_signal": True},
            "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
        }
        _, _, trades = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", side)))
        if trades.empty:
            return None
        assert pd.Timestamp(trades.entry_time.iloc[0]) == fill_ts
        return trades.entry_price.iloc[0]

    @pytest.mark.parametrize("side,hint,extreme", [(1, 101.0, "high"), (-1, 99.0, "low")])
    def test_marketable_limit_fills_at_open_whatever_the_later_range(self, side, hint, extreme):
        beyond = {"high": 101.5, "low": 98.5}[extreme]
        assert self._entry(side, hint) == pytest.approx(100.0)
        assert self._entry(side, hint, **{extreme: beyond}) == pytest.approx(100.0)

    @pytest.mark.parametrize("side,hint,bar", [(1, 99.5, {"low": 99.4}), (-1, 100.5, {"high": 100.6})])
    def test_unmarketable_limit_fills_at_limit_when_traded_through(self, side, hint, bar):
        assert self._entry(side, hint, **bar) == pytest.approx(hint)

    @pytest.mark.parametrize("side,hint,later", [(1, 99.5, {"low": 99.0}), (-1, 100.5, {"high": 101.0})])
    def test_unreached_limit_expires_after_one_bar(self, side, hint, later):
        df = _bars(DAY, px=100.0, spread=0.2)
        df["entry_price_hint"] = np.nan
        df.loc[pd.Timestamp(f"{DAY} 09:40", tz=NY), "entry_price_hint"] = hint
        for column, value in later.items():  # reachable only on the bar after
            df.loc[pd.Timestamp(f"{DAY} 09:50", tz=NY), column] = value
        cfg = {
            "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
            "exits": {"profit_target_pct": 17.0, "stop_loss_pct": 12.0, "eod_close": True,
                      "eod_cutoff_time": "15:35"},
        }
        _, _, trades = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", side)))
        assert trades.empty

    @pytest.mark.parametrize("side,hint,bar,target_hit", [
        # The favourable extreme may precede the touch; only the close follows it.
        (1, 99.5, {"low": 99.4, "high": 101.0, "close": 100.0}, False),
        (1, 99.5, {"low": 99.4, "high": 101.0, "close": 100.8}, True),
        (-1, 100.5, {"high": 100.6, "low": 99.0, "close": 100.0}, False),
        (-1, 100.5, {"high": 100.6, "low": 99.0, "close": 99.2}, True),
    ])
    def test_entry_bar_target_ignores_prices_before_the_touch(self, side, hint, bar, target_hit):
        df = _bars(DAY, px=100.0, spread=0.0)
        df["entry_price_hint"] = np.nan
        df.loc[pd.Timestamp(f"{DAY} 09:40", tz=NY), "entry_price_hint"] = hint
        fill_ts = pd.Timestamp(f"{DAY} 09:45", tz=NY)
        for column, value in bar.items():
            df.loc[fill_ts, column] = value
        cfg = {
            "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
            "exits": {"profit_target_pct": 1.0, "stop_loss_pct": 12.0, "eod_close": True,
                      "eod_cutoff_time": "15:35"},
            "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
        }
        _, _, trades = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", side)))
        assert trades.entry_price.iloc[0] == pytest.approx(hint)
        same_bar = pd.Timestamp(trades.exit_time.iloc[0]) == fill_ts
        assert same_bar is target_hit
        if target_hit:
            assert trades.exit_price.iloc[0] == pytest.approx(hint * (1 + side * 0.01))

    @pytest.mark.parametrize("low", [499.0, 500.1])
    def test_option_is_never_bought_at_a_premium_older_than_the_touch(self, tmp_path, low):
        df = _bars(DAY)
        df["entry_price_hint"] = np.nan
        df.loc[pd.Timestamp(f"{DAY} 09:40", tz=NY), "entry_price_hint"] = 499.5
        df.loc[pd.Timestamp(f"{DAY} 09:45", tz=NY), "low"] = low
        _write_option(tmp_path, CALL, DAY, 1.0)
        engine, _, trades = _run(_cfg(tmp_path), df, _signal_at(df, (f"{DAY} 09:40", 1)))
        assert trades.empty
        assert engine.option_hints_untimed == int(low < 499.5)

    def test_option_hint_marketable_at_the_open_fills_there(self, tmp_path):
        df = _bars(DAY)
        df["entry_price_hint"] = np.nan
        df.loc[pd.Timestamp(f"{DAY} 09:40", tz=NY), "entry_price_hint"] = 501.0
        _write_option(tmp_path, CALL, DAY, 1.0)
        engine, _, trades = _run(_cfg(tmp_path), df, _signal_at(df, (f"{DAY} 09:40", 1)))
        assert pd.Timestamp(trades.entry_time.iloc[0]) == pd.Timestamp(f"{DAY} 09:45", tz=NY)
        assert engine.option_hints_untimed == 0


@pytest.mark.parametrize("side", [1, -1])
def test_last_tier_ratchet_mirrors_for_equity_shorts(side):
    """One tier is reached, then price reverses through it: the surviving leg
    exits at that tier whichever way the position faces."""
    df = _bars(DAY, px=100.0, spread=0.0)
    reached = pd.Timestamp(f"{DAY} 09:50", tz=NY)
    df.loc[reached, ["open", "high", "low", "close"]] = 100.0 + side * 1.5
    after = pd.Timestamp(f"{DAY} 09:55", tz=NY)
    df.loc[after, ["open", "high", "low", "close"]] = 100.0 + side * 1.5
    df.loc[after, ["low" if side == 1 else "high", "close"]] = 100.0
    cfg = {
        "strategy": {"trade_mode": "equities", "initial_capital": 100_000},
        "position": {"contracts_per_trade": 2},
        "exits": {"profit_target_pct": 1.0, "stop_loss_pct": 5.0, "eod_close": True,
                  "eod_cutoff_time": "15:35"},
        "scale_out": {"enabled": True, "tp_ladder": [1.0, 2.0], "ratchet_mode": "last_tier"},
        "costs": {"commission_per_contract": 0.0, "slippage_pct": 0.0},
    }
    _, _, trades = _run(cfg, df, _signal_at(df, (f"{DAY} 09:40", side)))

    assert list(trades.exit_reason) == ["profit_target", "stop_loss"]
    assert trades.exit_price.iloc[1] == pytest.approx(100.0 + side)


class _MinuteQuotes:
    """Premium 2.00, a stop print at ``trigger``, then ``next_open``."""

    def __init__(self, trigger, next_open):
        self.trigger, self.next_open = trigger, next_open

    def load_option_bars(self, _symbol, start, end):
        idx = pd.date_range(start, end, freq="1min")
        df = pd.DataFrame({"open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "volume": 100},
                          index=idx)
        hit = pd.Timestamp(f"{DAY} {self.trigger}", tz=NY)
        df.loc[hit, ["low", "close"]] = [1.6, 1.7]
        df.loc[df.index > hit, ["open", "high", "low", "close"]] = self.next_open
        return df


def _delayed_exit(trigger, next_open):
    from main_runner.offline import example_bars, example_config

    cfg = example_config("options")
    cfg["backtest"] = {"fill_model": "next_1min_open", "intrabar_1min": True}
    bars = example_bars().iloc[:4].copy()
    bars.index = pd.date_range(f"{DAY} 09:30", periods=4, freq="5min", tz=NY)
    bars["signal"] = [1, 0, 0, 0]
    portfolio = BacktestEngine(
        cfg, bars, options_loader=_MinuteQuotes(trigger, next_open)).run()
    return portfolio, portfolio.get_equity_df()


def test_exit_filled_in_the_next_bar_leaves_this_bars_equity_untouched():
    rows = {}
    for next_open in (1.6, 1.8):
        portfolio, equity = _delayed_exit("09:39", next_open)
        trade = portfolio.closed_trades[0]
        assert trade["exit_time"] == pd.Timestamp(f"{DAY} 09:40", tz=NY)
        rows[next_open] = equity.loc[pd.Timestamp(f"{DAY} 09:35", tz=NY)]
        settled = equity.loc[pd.Timestamp(f"{DAY} 09:40", tz=NY)]
        assert settled.equity == settled.cash == pytest.approx(portfolio.cash)

    assert rows[1.6].equals(rows[1.8])
    # Still held at the 09:39 close, so equity is cash plus a 1.70 premium.
    assert rows[1.6].equity - rows[1.6].cash == pytest.approx(170.0 * trade["contracts"])


def test_exit_filled_within_the_bar_settles_in_that_bar():
    portfolio, equity = _delayed_exit("09:37", 1.8)
    row = equity.loc[pd.Timestamp(f"{DAY} 09:35", tz=NY)]
    assert portfolio.closed_trades[0]["exit_time"] == pd.Timestamp(f"{DAY} 09:38", tz=NY)
    assert row.equity == row.cash == pytest.approx(portfolio.cash)
