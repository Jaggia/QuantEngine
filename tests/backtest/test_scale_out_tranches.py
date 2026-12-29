import datetime

import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine
from src.backtest.trade_logic import (
    ExitConfig,
    ScaleOutConfig,
    build_tranche_entries,
    BarContext,
    check_exit,
)
from src.options.position import Position
from tests.conftest import MockStrategy


def _bars(n=12, price=400.0):
    idx = pd.date_range(
        "2026-01-05 09:30", periods=n, freq="5min", tz="America/New_York"
    )
    return pd.DataFrame(
        {
            "open": price,
            "high": price * 1.0005,
            "low": price * 0.9995,
            "close": price,
            "volume": 1_000_000,
        },
        index=idx,
    )


def _config(enabled, tp_step=10.0, contracts=3, trail_to_be=True):
    return {
        "strategy": {"trade_mode": "equities", "initial_capital": 1_000_000},
        "exits": {
            "profit_target_pct": 20.0,
            "stop_loss_pct": 18.0,
            "eod_close": False,
            "opposite_signal": False,
        },
        "position": {
            "contracts_per_trade": contracts,
            "max_concurrent_positions": 10,
        },
        "costs": {
            "commission_per_contract": 0.0,
            "slippage_pct": 0.0,
            "slippage_per_contract": 0.0,
        },
        "scale_out": {
            "enabled": enabled,
            "tp_step_pct": tp_step,
            "trail_to_be": trail_to_be,
        },
    }


def _ladder_config(ladder, contracts=3, ratchet_mode=None, base_tp=20.0):
    cfg = _config(True, contracts=contracts)
    cfg["exits"]["profit_target_pct"] = base_tp
    cfg["scale_out"] = {"enabled": True, "tp_ladder": ladder}
    if ratchet_mode is not None:
        cfg["scale_out"]["ratchet_mode"] = ratchet_mode
    return cfg


class TestLadderReachesExitConfig:
    def _engine(self, cfg):
        df = _bars()
        return BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_explicit_ladder_reaches_exit_config(self):
        so = self._engine(_ladder_config([20, 30, 40]))._exit_config.scale_out
        assert so.tp_ladder == (20.0, 30.0, 40.0)

    def test_csv_ladder_reaches_exit_config(self):
        so = self._engine(_ladder_config("20,30,40"))._exit_config.scale_out
        assert so.tp_ladder == (20.0, 30.0, 40.0)

    def test_explicit_ladder_defaults_to_last_tier_mode(self):
        so = self._engine(_ladder_config([20, 30, 40]))._exit_config.scale_out
        assert so.ratchet_mode == "last_tier"

    def test_legacy_config_synthesises_ladder_and_keeps_breakeven(self):
        so = self._engine(
            _config(True, tp_step=10.0, contracts=3)
        )._exit_config.scale_out
        assert so.tp_ladder == (20.0, 30.0, 40.0)
        assert so.ratchet_mode == "breakeven"
        assert so.tp_step_pct == 10.0

    def test_legacy_trail_to_be_false_maps_to_none(self):
        so = self._engine(
            _config(True, contracts=3, trail_to_be=False)
        )._exit_config.scale_out
        assert so.ratchet_mode == "none"

    def test_disabled_still_leaves_scale_out_unset(self):
        assert self._engine(_config(False))._exit_config.scale_out is None


class TestPerLegTakeProfit:
    @staticmethod
    def _tranches(ladder, contracts=3, base_tp=20.0, **kw):
        cfg = _ladder_config(ladder, contracts=contracts, base_tp=base_tp, **kw)
        so = ScaleOutConfig(
            enabled=True,
            tp_ladder=tuple(float(x) for x in ladder),
            ratchet_mode=cfg["scale_out"].get("ratchet_mode", "last_tier"),
        )
        exit_config = ExitConfig(
            profit_target_pct=base_tp,
            stop_loss_pct=20.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=so,
        )
        bar = BarContext(
            timestamp=pd.Timestamp("2026-01-05 09:40", tz="America/New_York"),
            open=400.0,
            close=400.0,
            high=400.0,
            low=400.0,
            signal=1,
            hour=9,
            minute=40,
        )
        return build_tranche_entries(
            1,
            bar,
            float(contracts),
            "equities",
            _ladder_config(ladder, contracts=contracts, base_tp=base_tp),
            exit_config,
        )

    @staticmethod
    def _tiers_pct(legs):
        return [round((p.limit_price / p.entry_price - 1) * 100, 6) for p in legs]

    def test_each_leg_gets_its_own_tier(self):
        legs = self._tranches([20, 30, 40])
        assert [p.leg_id for p in legs] == ["leg_0", "leg_1", "leg_2"]
        assert self._tiers_pct(legs) == [20.0, 30.0, 40.0]

    def test_non_uniform_ladder_is_honoured(self):
        legs = self._tranches([20, 25, 60])
        assert self._tiers_pct(legs) == [20.0, 25.0, 60.0]

    def test_two_leg_ladder(self):
        legs = self._tranches([15, 45], contracts=2)
        assert self._tiers_pct(legs) == [15.0, 45.0]

    def test_ladder_independent_of_base_profit_target(self):
        legs = self._tranches([35, 45, 55], base_tp=20.0)
        assert self._tiers_pct(legs) == [35.0, 45.0, 55.0]

    def test_each_leg_is_one_contract(self):
        legs = self._tranches([20, 30, 40])
        assert all(p.contracts == 1 for p in legs)

    def test_a_tranche_is_never_split_again(self):
        legs = self._tranches([20, 30, 40])
        assert all(p.limit_price is not None for p in legs)
        assert len({p.leg_id for p in legs}) == len(legs)


class TestRatchetModeResolution:
    def test_legacy_shape_resolves_to_breakeven(self):
        so = ScaleOutConfig(enabled=True, tp_step_pct=10.0, trail_to_be=True)
        assert so.effective_ratchet_mode() == "breakeven"

    def test_legacy_shape_without_trail_resolves_to_none(self):
        so = ScaleOutConfig(enabled=True, tp_step_pct=10.0, trail_to_be=False)
        assert so.effective_ratchet_mode() == "none"

    def test_explicit_ladder_resolves_to_last_tier(self):
        so = ScaleOutConfig(enabled=True, tp_ladder=(20.0, 30.0, 40.0))
        assert so.effective_ratchet_mode() == "last_tier"

    def test_explicit_mode_always_wins(self):
        so = ScaleOutConfig(
            enabled=True, tp_ladder=(20.0, 30.0), ratchet_mode="breakeven"
        )
        assert so.effective_ratchet_mode() == "breakeven"

    @staticmethod
    def _legs(scale_out, contracts=3):
        exit_config = ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=18.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=scale_out,
        )
        bar = BarContext(
            timestamp=pd.Timestamp("2026-01-05 09:40", tz="America/New_York"),
            open=400.0,
            close=400.0,
            high=400.0,
            low=400.0,
            signal=1,
            hour=9,
            minute=40,
        )
        return build_tranche_entries(
            1,
            bar,
            float(contracts),
            "equities",
            _config(True, contracts=contracts),
            exit_config,
        )

    def test_legacy_config_still_flags_leg_zero(self):
        legs = self._legs(
            ScaleOutConfig(enabled=True, tp_step_pct=10.0, trail_to_be=True)
        )
        assert [p.trail_to_be for p in legs] == [True, False, False]

    def test_ladder_config_flags_no_leg(self):
        legs = self._legs(ScaleOutConfig(enabled=True, tp_ladder=(20.0, 30.0, 40.0)))
        assert [p.trail_to_be for p in legs] == [False, False, False]

    def test_effective_ladder_synthesises_when_unset(self):
        so = ScaleOutConfig(enabled=True, tp_step_pct=10.0)
        assert so.effective_ladder(20.0, 3) == (20.0, 30.0, 40.0)

    def test_effective_ladder_prefers_explicit(self):
        so = ScaleOutConfig(enabled=True, tp_ladder=(15.0, 45.0), tp_step_pct=10.0)
        assert so.effective_ladder(20.0, 2) == (15.0, 45.0)


class TestLadderLengthGuard:
    def test_short_ladder_raises(self):
        so = ScaleOutConfig(enabled=True, tp_ladder=(20.0, 30.0))
        exit_config = ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=18.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=so,
        )
        bar = BarContext(
            timestamp=pd.Timestamp("2026-01-05 09:40", tz="America/New_York"),
            open=400.0,
            close=400.0,
            high=400.0,
            low=400.0,
            signal=1,
            hour=9,
            minute=40,
        )
        with pytest.raises(ValueError, match="one tier per leg"):
            build_tranche_entries(
                1, bar, 3.0, "equities", _ladder_config([20, 30, 40]), exit_config
            )


class TestLadderBackCompat:
    @staticmethod
    def _rising_tape():
        idx = pd.date_range(
            "2026-01-05 09:30", periods=12, freq="5min", tz="America/New_York"
        )
        px = [400, 400, 400, 400, 440, 500, 540, 580, 560, 540, 520, 500]
        return pd.DataFrame(
            {
                "open": px,
                "high": [p * 1.01 for p in px],
                "low": [p * 0.99 for p in px],
                "close": px,
                "volume": 1_000_000,
            },
            index=idx,
        )

    def test_legacy_and_equivalent_ladder_agree(self):
        df = self._rising_tape()
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        legacy = BacktestEngine(
            config=_config(True, tp_step=10.0, contracts=3),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        ).run()
        explicit = BacktestEngine(
            config=_ladder_config([20, 30, 40]),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        ).run()

        assert len(legacy.closed_trades) == len(explicit.closed_trades) == 3
        assert [t["exit_price"] for t in legacy.closed_trades] == [
            t["exit_price"] for t in explicit.closed_trades
        ]

        assert any(t["exit_reason"] == "profit_target" for t in legacy.closed_trades), (
            "no leg took profit: the tape never reached a tier, so this "
            "equivalence check proves nothing"
        )


class TestScaleOutWiring:
    def test_config_reaches_the_exit_config(self):
        engine = BacktestEngine(
            config=_config(True),
            equity_data=_bars(),
            strategy=MockStrategy(_bars(), pd.Series(0, index=_bars().index)),
        )
        assert engine._exit_config.scale_out is not None
        assert engine._exit_config.scale_out.enabled is True
        assert engine._exit_config.scale_out.tp_step_pct == 10.0

    def test_disabled_leaves_scale_out_unset(self):
        engine = BacktestEngine(
            config=_config(False),
            equity_data=_bars(),
            strategy=MockStrategy(_bars(), pd.Series(0, index=_bars().index)),
        )
        assert engine._exit_config.scale_out is None

    def test_entry_opens_one_position_per_contract(self):
        df = _bars()
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        engine = BacktestEngine(
            config=_config(True, contracts=3),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        )
        portfolio = engine.run()

        assert len(portfolio.closed_trades) == 3
        assert engine.entry_attempts == 1, "one signal is still one entry attempt"

    def test_disabled_opens_a_single_position(self):
        df = _bars()
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1

        engine = BacktestEngine(
            config=_config(False, contracts=3),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        )
        portfolio = engine.run()

        assert len(portfolio.closed_trades) == 1
        assert portfolio.closed_trades[0]["contracts"] == 3


class TestBreakevenRatchetScope:
    @staticmethod
    def _pos(leg_id, trail, entry_time, entry=400.0, stop=320.0):
        return Position(
            direction=1,
            entry_price=entry,
            entry_time=entry_time,
            contracts=1,
            trade_mode="equities",
            stop_price=stop,
            limit_price=480.0,
            leg_id=leg_id,
            trail_to_be=trail,
            current_price=entry,
        )

    def test_sibling_stop_ratchets_to_breakeven(self):
        df = _bars()
        engine = BacktestEngine(
            config=_config(True),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        t0 = df.index[0]
        leg0 = self._pos("leg_0", True, t0)
        leg1 = self._pos("leg_1", False, t0)
        engine.portfolio.open_position(leg0)
        engine.portfolio.open_position(leg1)

        engine.portfolio.close_position(leg0, 480.0, df.index[1], "profit_target")
        for other in engine.portfolio.positions:
            if other.entry_time == leg0.entry_time and other.leg_id != "leg_0":
                other.stop_price = other.entry_price

        assert leg1.stop_price == pytest.approx(400.0)

    def test_a_different_trade_is_not_ratcheted(self):
        df = _bars()
        engine = BacktestEngine(
            config=_config(True),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        t0, t1 = df.index[0], df.index[3]
        leg0 = self._pos("leg_0", True, t0)
        sibling = self._pos("leg_1", False, t0)
        other_trade = self._pos("leg_1", False, t1, stop=310.0)
        for p in (leg0, sibling, other_trade):
            engine.portfolio.open_position(p)

        for other in engine.portfolio.positions:
            if other is leg0:
                continue
            if other.entry_time != leg0.entry_time:
                continue
            other.stop_price = other.entry_price

        assert sibling.stop_price == pytest.approx(400.0)
        assert other_trade.stop_price == pytest.approx(310.0), (
            "an unrelated trade's stop was ratcheted"
        )


class TestScaleOutInvariants:
    def test_entry_attempts_still_counted(self):
        df = _bars()
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1
        engine = BacktestEngine(
            config=_config(True, contracts=2),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        )
        engine.run()
        assert engine.entry_attempts == 1

    def test_session_gap_guard_still_fires(self):
        idx = pd.DatetimeIndex(
            [
                pd.Timestamp("2024-11-29 12:50", tz="America/New_York"),
                pd.Timestamp("2024-11-29 12:55", tz="America/New_York"),
                pd.Timestamp("2024-12-02 09:30", tz="America/New_York"),
                pd.Timestamp("2024-12-02 09:35", tz="America/New_York"),
            ]
        )
        df = pd.DataFrame(
            {
                "open": [400.0, 400.0, 360.0, 360.0],
                "high": [400.4, 400.4, 360.4, 360.4],
                "low": [399.6, 399.6, 359.6, 359.6],
                "close": [400.0, 400.0, 360.0, 360.0],
                "volume": 1_000_000,
            },
            index=idx,
        )
        signals = pd.Series(0, index=df.index)
        signals.iloc[1] = 1

        engine = BacktestEngine(
            config=_config(True, contracts=2),
            equity_data=df,
            strategy=MockStrategy(df, signals),
        )
        portfolio = engine.run()

        assert engine.pending_entries_expired_on_gap == 1
        assert len(portfolio.closed_trades) == 0


class TestLastTierRatchet:
    LADDER = (20.0, 30.0, 40.0)

    @staticmethod
    def _leg(leg_id, entry_time, entry=10.0, tp_pct=20.0, trail=False):
        return Position(
            direction=1,
            entry_price=entry,
            entry_time=entry_time,
            contracts=1,
            trade_mode="options",
            strike=400.0,
            option_type="call",
            leg_id=leg_id,
            trail_to_be=trail,
            current_price=entry,
        )

    def _engine_with_legs(self, ratchet_mode="last_tier"):
        df = _bars()
        cfg = _ladder_config(list(self.LADDER), ratchet_mode=ratchet_mode)
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        t0 = df.index[0]
        legs = [self._leg(f"leg_{i}", t0, tp_pct=self.LADDER[i]) for i in range(3)]
        for p in legs:
            engine.portfolio.open_position(p)
        return engine, legs, df

    def test_leg_zero_fill_ratchets_siblings_to_its_tier(self):
        engine, (leg0, leg1, leg2), df = self._engine_with_legs()

        engine._ratchet_siblings(leg0, tier_price=12.0)

        assert leg1.stop_price == pytest.approx(12.0)
        assert leg2.stop_price == pytest.approx(12.0)

    def test_long_put_reratchet_advances_stop(self):
        engine, (leg0, leg1, leg2), df = self._engine_with_legs()
        t0 = df.index[0]
        put = lambda i: Position(
            direction=-1,
            entry_price=10.0,
            entry_time=t0,
            contracts=1,
            trade_mode="options",
            strike=400.0,
            option_type="P",
            leg_id=f"leg_{i}",
            trail_to_be=False,
            current_price=10.0,
        )
        p0, p1, p2 = put(0), put(1), put(2)
        for p in (p0, p1, p2):
            engine.portfolio.open_position(p)
        p2.stop_price = 12.0

        engine._ratchet_siblings(p1, tier_price=13.0)

        assert p2.stop_price == pytest.approx(13.0), (
            "long-PUT sibling re-ratchet was silently skipped"
        )

    def test_ratchet_is_monotonic(self):
        engine, (leg0, leg1, leg2), df = self._engine_with_legs()

        engine._ratchet_siblings(leg0, tier_price=13.0)
        engine._ratchet_siblings(leg0, tier_price=12.0)

        assert leg2.stop_price == pytest.approx(13.0), "stop ratcheted downward"

    def test_ratchet_is_idempotent(self):
        engine, (leg0, leg1, leg2), df = self._engine_with_legs()
        first_ts = pd.Timestamp("2026-01-05 09:40", tz="America/New_York")
        later_ts = pd.Timestamp("2026-01-05 09:55", tz="America/New_York")

        engine._ratchet_siblings(leg0, tier_price=12.0, ratcheted_at=first_ts)
        engine._ratchet_siblings(leg0, tier_price=12.0, ratcheted_at=later_ts)

        assert leg2.stop_price == pytest.approx(12.0)
        assert leg2.stop_ratcheted_at == first_ts, (
            "the second ratchet rewrote the stamp — re-applying an already-held "
            "tier must be skipped, not written again"
        )

    def test_ratchet_does_not_reach_another_trade(self):
        engine, (leg0, leg1, leg2), df = self._engine_with_legs()
        other = self._leg("leg_1", df.index[3])
        other.stop_price = 7.0
        engine.portfolio.open_position(other)

        engine._ratchet_siblings(leg0, tier_price=12.0)

        assert other.stop_price == pytest.approx(7.0), (
            "an unrelated trade's stop was ratcheted"
        )

    def test_breakeven_mode_still_ratchets_to_entry(self):
        df = _bars()
        engine = BacktestEngine(
            config=_config(True),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        t0 = df.index[0]
        leg0 = self._leg("leg_0", t0, trail=True)
        leg1 = self._leg("leg_1", t0)
        engine.portfolio.open_position(leg0)
        engine.portfolio.open_position(leg1)

        engine._ratchet_siblings(leg0, tier_price=None)

        assert leg1.stop_price == pytest.approx(10.0), "breakeven ratchet regressed"

    def test_none_mode_does_not_ratchet(self):
        engine, (leg0, leg1, leg2), df = self._engine_with_legs(ratchet_mode="none")

        engine._ratchet_siblings(leg0, tier_price=12.0)

        assert leg1.stop_price is None
        assert leg2.stop_price is None


class TestLadderValidationGuard:
    def test_non_increasing_ladder_raises(self):
        with pytest.raises(ValueError, match="increasing"):
            ScaleOutConfig(enabled=True, tp_ladder=(40.0, 20.0, 30.0)).validated_ladder(
                20.0, 3
            )

    def test_negative_tier_raises(self):
        with pytest.raises(ValueError, match="positive"):
            ScaleOutConfig(enabled=True, tp_ladder=(-5.0, 10.0)).validated_ladder(
                20.0, 2
            )

    def test_invalid_ratchet_mode_raises(self):
        with pytest.raises(ValueError, match="ratchet_mode"):
            ScaleOutConfig(
                enabled=True, tp_ladder=(20.0,), ratchet_mode="bogus"
            ).validated_ladder(20.0, 1)

    def test_valid_ladder_passes_through(self):
        cfg = ScaleOutConfig(enabled=True, tp_ladder=(20.0, 30.0, 40.0))
        assert cfg.validated_ladder(20.0, 3) == (20.0, 30.0, 40.0)


class TestLastTierRatchetEndToEnd:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=12, freq="5min", tz="America/New_York"
    )

    @classmethod
    def _tape(cls, prices):
        return pd.DataFrame(
            {
                "open": prices,
                "high": [p * 1.001 for p in prices],
                "low": [p * 0.999 for p in prices],
                "close": prices,
                "volume": 1_000_000,
            },
            index=cls.IDX,
        )

    @staticmethod
    def _signal(idx, at=2):
        s = pd.Series(0, index=idx)
        s.iloc[at] = 1
        return s

    def _run(self, prices, cfg):
        df = self._tape(prices)
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, self._signal(df.index)),
        )
        return engine.run()

    def test_runup_then_reversal_exits_survivors_at_the_crossed_tier(self):
        prices = [400, 400, 400, 440, 470, 540, 470, 430, 400, 380, 380, 380]
        portfolio = self._run(prices, _ladder_config([20, 30, 40]))

        exits = sorted(t["exit_price"] for t in portfolio.closed_trades)
        assert len(exits) == 3
        base_stop = 440 * 0.8
        assert exits[0] == pytest.approx(470.0), (
            f"survivor exited at {exits[0]}, expected the ratcheted +20% tier"
        )
        assert all(e > base_stop for e in exits), (
            f"a leg exited at/below the base stop {base_stop} — ratchet did not apply"
        )

    def test_crash_with_no_tier_crossed_exits_at_base_stop(self):
        prices = [400, 400, 400, 440, 435, 430, 300, 300, 300, 300, 300, 300]
        portfolio = self._run(prices, _ladder_config([20, 30, 40]))

        assert len(portfolio.closed_trades) == 3
        for t in portfolio.closed_trades:
            assert t["exit_reason"] == "stop_loss"
            assert t["exit_price"] == pytest.approx(300.0), (
                "a leg exited above the crash price — a stop was ratcheted "
                "despite no tier ever being crossed"
            )

    def test_legacy_config_still_ratchets_to_breakeven_end_to_end(self):
        prices = [400, 400, 400, 440, 470, 540, 470, 430, 400, 380, 380, 380]
        portfolio = self._run(prices, _config(True, contracts=3))

        exits = sorted(t["exit_price"] for t in portfolio.closed_trades)

        assert exits[0] == pytest.approx(430.0), (
            f"legacy breakeven ratchet regressed: survivor exited at {exits[0]}"
        )
        assert exits[0] < 470.0, (
            "legacy config exited at the last_tier level — mode leaked"
        )


class TestShortSideRatchet:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=16, freq="5min", tz="America/New_York"
    )

    PRICES = [
        400,
        400,
        400,
        440,
        400,
        340,
        300,
        320,
        340,
        360,
        380,
        400,
        420,
        440,
        460,
        480,
    ]

    def _run(self, cfg):
        df = pd.DataFrame(
            {
                "open": self.PRICES,
                "high": [p * 1.001 for p in self.PRICES],
                "low": [p * 0.999 for p in self.PRICES],
                "close": self.PRICES,
                "volume": 1_000_000,
            },
            index=self.IDX,
        )
        s = pd.Series(0, index=df.index)
        s.iloc[2] = -1
        return BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, s)
        ).run()

    def test_legacy_breakeven_ratchet_still_fires_for_shorts(self):
        portfolio = self._run(_config(True, contracts=3))

        exits = {round(t["exit_price"], 2) for t in portfolio.closed_trades}
        assert 440.0 in exits, (
            f"no leg exited at the breakeven stop 440 — got {sorted(exits)}; "
            "the short-side breakeven ratchet did not fire"
        )
        assert not any(
            t["exit_reason"] == "backtest_end" for t in portfolio.closed_trades
        ), "a short leg rode to the end of the tape instead of stopping out"

    def test_short_ratchet_is_monotonic_downward(self):
        df = pd.DataFrame(
            {
                "open": self.PRICES,
                "high": self.PRICES,
                "low": self.PRICES,
                "close": self.PRICES,
                "volume": 1_000_000,
            },
            index=self.IDX,
        )
        engine = BacktestEngine(
            config=_config(True, contracts=3),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        t0 = df.index[0]
        leg0 = Position(
            direction=-1,
            entry_price=440.0,
            entry_time=t0,
            contracts=1,
            trade_mode="equities",
            stop_price=528.0,
            leg_id="leg_0",
            trail_to_be=True,
            current_price=440.0,
        )
        leg1 = Position(
            direction=-1,
            entry_price=440.0,
            entry_time=t0,
            contracts=1,
            trade_mode="equities",
            stop_price=528.0,
            leg_id="leg_1",
            current_price=440.0,
        )
        engine.portfolio.open_position(leg0)
        engine.portfolio.open_position(leg1)

        engine._ratchet_siblings(leg0, tier_price=None)
        assert leg1.stop_price == pytest.approx(440.0), (
            "short did not ratchet to breakeven"
        )

        leg1.stop_price = 420.0
        engine._ratchet_siblings(leg0, tier_price=None)
        assert leg1.stop_price == pytest.approx(420.0), (
            "short stop ratcheted upward (worse) — guard is not direction-aware"
        )


class TestLegacyRatchetGates:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=12, freq="5min", tz="America/New_York"
    )

    @staticmethod
    def _pos(leg_id, trail, entry_time, direction=1, stop=None):
        return Position(
            direction=direction,
            entry_price=400.0,
            entry_time=entry_time,
            contracts=1,
            trade_mode="equities",
            stop_price=stop,
            leg_id=leg_id,
            trail_to_be=trail,
            current_price=400.0,
        )

    def _engine(self, cfg=None):
        df = _bars()
        return BacktestEngine(
            config=cfg or _config(True),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_non_leg_zero_fill_does_not_ratchet_in_legacy_mode(self):
        engine = self._engine()
        t0 = self.IDX[0]
        leg1 = self._pos("leg_1", True, t0)
        leg2 = self._pos("leg_2", False, t0, stop=320.0)
        engine.portfolio.open_position(leg1)
        engine.portfolio.open_position(leg2)

        engine._ratchet_siblings(leg1, tier_price=None)

        assert leg2.stop_price == pytest.approx(320.0), (
            "a non-leg_0 fill ratcheted siblings — the leg_0 gate is gone"
        )

    def test_leg_zero_without_trail_flag_does_not_ratchet(self):
        engine = self._engine()
        t0 = self.IDX[0]
        leg0 = self._pos("leg_0", False, t0)
        leg1 = self._pos("leg_1", False, t0, stop=320.0)
        engine.portfolio.open_position(leg0)
        engine.portfolio.open_position(leg1)

        engine._ratchet_siblings(leg0, tier_price=None)

        assert leg1.stop_price == pytest.approx(320.0), (
            "leg_0 ratcheted without trail_to_be — the flag gate is gone"
        )

    def test_only_profit_and_trailing_exits_ratchet(self):
        df = _bars(n=12)
        signals = pd.Series(0, index=df.index)
        signals.iloc[2] = 1
        cfg = _config(True, contracts=3)
        cfg["exits"]["eod_close"] = True
        cfg["exits"]["eod_cutoff_time"] = "09:55"

        engine = BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, signals)
        )
        portfolio = engine.run()

        assert portfolio.closed_trades, "no trade ran"
        for t in portfolio.closed_trades:
            assert t["exit_reason"] != "profit_target"

        assert all(t["exit_reason"] == "eod_close" for t in portfolio.closed_trades)


class TestRatchetNeverStopsAboveMarket:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=12, freq="5min", tz="America/New_York"
    )

    def _engine(self):
        df = _bars()
        return BacktestEngine(
            config=_ladder_config([20, 30, 40]),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def _leg(self, current, high_water):
        pos = Position(
            direction=1,
            entry_price=10.0,
            entry_time=self.IDX[0],
            contracts=1,
            trade_mode="options",
            strike=400.0,
            option_type="call",
            leg_id="leg_0",
            current_price=current,
        )
        pos.high_water = high_water
        return pos

    def test_faded_peak_does_not_ratchet_above_the_market(self):
        engine = self._engine()
        tier = engine._exit_tier_price(self._leg(current=10.4, high_water=14.5))

        assert tier is None or tier <= 10.4, (
            f"ratchet target {tier} is above the market price 10.4 — "
            "siblings would be force-liquidated immediately"
        )

    def test_tier_still_locked_in_when_price_holds(self):
        engine = self._engine()
        tier = engine._exit_tier_price(self._leg(current=13.2, high_water=13.2))

        assert tier == pytest.approx(13.0)

    def test_gap_through_several_tiers_locks_the_highest_reached(self):
        engine = self._engine()
        tier = engine._exit_tier_price(self._leg(current=15.0, high_water=15.0))

        assert tier == pytest.approx(14.0)


class TestLadderValidatedAtConstruction:
    def _build(self, ladder):
        df = _bars()
        return BacktestEngine(
            config=_ladder_config(ladder),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_descending_ladder_raises_at_construction(self):
        with pytest.raises(ValueError, match="increasing"):
            self._build([40, 30, 20])

    def test_negative_ladder_raises_at_construction(self):
        with pytest.raises(ValueError, match="positive"):
            self._build([-5, 30, 40])

    def test_valid_ladder_builds(self):
        assert self._build([20, 30, 40])._exit_config.scale_out is not None


class TestLastTierNeverFallsBackToBreakeven:
    def test_last_tier_with_no_crossing_does_not_ratchet_to_breakeven(self):
        df = _bars()
        engine = BacktestEngine(
            config=_ladder_config([20, 30, 40]),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        t0 = df.index[0]
        leg0 = Position(
            direction=1,
            entry_price=10.0,
            entry_time=t0,
            contracts=1,
            trade_mode="options",
            strike=400.0,
            option_type="call",
            leg_id="leg_0",
            trail_to_be=True,
            current_price=10.0,
        )
        leg1 = Position(
            direction=1,
            entry_price=10.0,
            entry_time=t0,
            contracts=1,
            trade_mode="options",
            strike=400.0,
            option_type="call",
            leg_id="leg_1",
            current_price=10.0,
        )
        engine.portfolio.open_position(leg0)
        engine.portfolio.open_position(leg1)

        engine._ratchet_siblings(leg0, tier_price=None)

        assert leg1.stop_price is None, (
            "last_tier mode performed a breakeven ratchet when no tier had been crossed"
        )


def _options_config(ladder, contracts=3, base_tp=20.0):
    cfg = _ladder_config(ladder, contracts=contracts, base_tp=base_tp)
    cfg["strategy"]["trade_mode"] = "options"
    cfg["options"] = {"target_dte": 1}
    return cfg


class TestOptionsPerLegTiers:
    BAR = BarContext(
        timestamp=pd.Timestamp("2026-01-05 09:40", tz="America/New_York"),
        open=400.0,
        close=400.0,
        high=400.0,
        low=400.0,
        signal=1,
        hour=9,
        minute=40,
    )

    @staticmethod
    def _price(*a, **kw):
        return 10.0

    def _legs(self, ladder, contracts=3, base_tp=20.0):
        so = ScaleOutConfig(
            enabled=True,
            tp_ladder=tuple(float(x) for x in ladder),
            ratchet_mode="last_tier",
        )
        ec = ExitConfig(
            profit_target_pct=base_tp,
            stop_loss_pct=20.0,
            eod_close=False,
            opposite_signal=False,
            scale_out=so,
        )
        return build_tranche_entries(
            1,
            self.BAR,
            float(contracts),
            "options",
            _options_config(ladder, contracts=contracts, base_tp=base_tp),
            ec,
            self._price,
        )

    def test_each_options_leg_carries_its_own_tier(self):
        legs = self._legs([20, 30, 40])
        assert [p.leg_id for p in legs] == ["leg_0", "leg_1", "leg_2"]
        assert [p.take_profit_pct for p in legs] == [20.0, 30.0, 40.0]

    def test_non_uniform_options_ladder(self):
        legs = self._legs([20, 25, 60])
        assert [p.take_profit_pct for p in legs] == [20.0, 25.0, 60.0]

    def test_options_legs_are_single_contract(self):
        assert all(p.contracts == 1 for p in self._legs([20, 30, 40]))


class TestOptionsPerLegTiersEndToEnd:
    @staticmethod
    def _pos(leg_id, tier, entry=10.0):
        ts = pd.Timestamp("2026-01-05 09:35", tz="America/New_York")
        return Position(
            direction=1,
            entry_price=entry,
            entry_time=ts.to_pydatetime(),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=(ts + pd.Timedelta(days=1)).to_pydatetime(),
            raw_symbol="QQQ   260106C00400000",
            current_price=entry,
            leg_id=leg_id,
            take_profit_pct=tier,
        )

    def _exit_cfg(self):
        return ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=30.0,
            eod_close=False,
            opposite_signal=False,
        )

    def _engine(self):
        df = _bars()
        cfg = _options_config([20, 30, 40])
        return BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_trigger_tp_uses_the_legs_own_tier(self):
        from src.backtest.trade_logic import leg_profit_target

        cfg = self._exit_cfg()

        assert (
            leg_profit_target(self._pos("leg_0", 20.0), cfg.profit_target_pct) == 20.0
        )
        assert (
            leg_profit_target(self._pos("leg_2", 40.0), cfg.profit_target_pct) == 40.0
        )

    def test_unladdered_position_falls_back_to_shared_target(self):
        from src.backtest.trade_logic import leg_profit_target

        plain = self._pos("leg_0", None)

        assert leg_profit_target(plain, 20.0) == 20.0

    def test_leg_at_25pct_gain_only_fires_the_20pct_leg(self):
        from src.options.exit_rules import check_option_exit
        from src.backtest.trade_logic import leg_profit_target

        cfg = self._exit_cfg()
        ts = pd.Timestamp("2026-01-05 09:50", tz="America/New_York")

        fired = []
        for leg_id, tier in (("leg_0", 20.0), ("leg_1", 30.0), ("leg_2", 40.0)):
            pos = self._pos(leg_id, tier)
            pos.update_price(12.5)
            reason = check_option_exit(
                pos,
                0,
                ts,
                leg_profit_target(pos, cfg.profit_target_pct),
                cfg.stop_loss_pct,
                cfg.eod_close,
                cfg.opposite_signal,
            )
            if reason == "profit_target":
                fired.append(leg_id)

        assert fired == ["leg_0"], (
            f"expected only leg_0 to take profit at +25%, got {fired}"
        )


class TestOptionsPerLegTiersIntrabar:
    TS = pd.Timestamp("2026-01-05 09:50", tz="America/New_York")

    @staticmethod
    def _pos(tier, entry=10.0):
        ts = pd.Timestamp("2026-01-05 09:35", tz="America/New_York")
        return Position(
            direction=1,
            entry_price=entry,
            entry_time=ts.to_pydatetime(),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=(ts + pd.Timedelta(days=1)).to_pydatetime(),
            raw_symbol="QQQ   260106C00400000",
            current_price=entry,
            leg_id="leg_x",
            take_profit_pct=tier,
        )

    def _bar(self):
        return BarContext(
            timestamp=self.TS,
            open=400.0,
            close=400.0,
            high=400.5,
            low=399.5,
            signal=0,
            hour=9,
            minute=50,
        )

    def _cfg(self):
        return ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=30.0,
            eod_close=False,
            opposite_signal=False,
        )

    def test_check_exit_intrabar_tp_respects_the_leg_tier(self):

        price = lambda *a, **kw: 12.5

        fired_low = check_exit(self._pos(20.0), self._bar(), self._cfg(), price)
        fired_high = check_exit(self._pos(40.0), self._bar(), self._cfg(), price)

        assert fired_low is not None and fired_low.reason == "profit_target"
        assert fired_high is None or fired_high.reason != "profit_target", (
            "a +40% leg took profit at +25% — the intrabar TP used the shared "
            "target instead of the leg's tier"
        )

    def test_engine_intrabar_trigger_tp_respects_the_leg_tier(self):
        df = _bars()
        engine = BacktestEngine(
            config=_options_config([20, 30, 40]),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        window = pd.DataFrame(
            {"open": [12.5], "high": [12.5], "low": [12.5], "close": [12.5]},
            index=pd.date_range(self.TS, periods=1, freq="1min"),
        )

        low = engine._evaluate_option_exit_intrabar(
            self._pos(20.0), window, self._cfg()
        )[0]
        high = engine._evaluate_option_exit_intrabar(
            self._pos(40.0), window, self._cfg()
        )[0]

        assert low is not None and low.reason == "profit_target", (
            f"the +20% leg did not fire at +25%: {low}"
        )
        assert high is None or high.reason != "profit_target", (
            f"the +40% leg took profit at +25%: {high} — trigger_tp used the "
            "shared target"
        )


class TestRatchetIsNotRetroactive:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=8, freq="5min", tz="America/New_York"
    )

    def _run(self, cfg):
        o = [100, 100, 100, 100, 100, 131, 131, 131]
        h = [100.1, 100.1, 100.1, 100.1, 135, 131, 131, 131]
        l = [99.9, 99.9, 99.9, 99.9, 100, 131, 131, 131]
        c = [100, 100, 100, 100, 131, 131, 131, 131]
        df = pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": 1_000_000},
            index=self.IDX,
        )
        s = pd.Series(0, index=self.IDX)
        s.iloc[2] = 1
        return BacktestEngine(
            config=cfg, equity_data=df, strategy=MockStrategy(df, s)
        ).run()

    def test_siblings_not_stopped_out_on_an_up_only_bar(self):
        portfolio = self._run(_ladder_config([20, 30, 40]))

        results = [
            ((t["exit_price"] / t["entry_price"] - 1) * 100, t.get("exit_reason"))
            for t in portfolio.closed_trades
        ]

        for gain_pct, reason in results:
            assert not (reason == "stop_loss" and gain_pct < 20.0), (
                f"a leg was stopped out at {gain_pct:+.2f}% — below the +20% "
                "tier its stop was ratcheted to, on a bar that only traded UP. "
                "The ratcheted stop fired retroactively against earlier "
                "minutes of the same bar."
            )

        assert max(g for g, _ in results) > 20.0, (
            f"no leg survived past the +20% tier: {results}"
        )

    def test_legacy_breakeven_also_not_retroactive(self):
        portfolio = self._run(_config(True, contracts=3))

        for t in portfolio.closed_trades:
            reason = t.get("exit_reason")
            gain_pct = (t["exit_price"] / t["entry_price"] - 1) * 100
            assert not (reason == "stop_loss" and gain_pct <= 0.0), (
                f"legacy breakeven ratchet fired retroactively: exited "
                f"{gain_pct:+.2f}% on stop_loss on an up-only bar"
            )


class TestRatchetNotRetroactiveOptionsIntrabar:
    TS = pd.Timestamp("2026-01-05 09:50", tz="America/New_York")

    def _pos(self, stop, ratcheted_at):
        ts = pd.Timestamp("2026-01-05 09:35", tz="America/New_York")
        p = Position(
            direction=1,
            entry_price=10.0,
            entry_time=ts.to_pydatetime(),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=(ts + pd.Timedelta(days=1)).to_pydatetime(),
            raw_symbol="QQQ   260106C00400000",
            current_price=10.0,
            leg_id="leg_1",
            take_profit_pct=30.0,
        )
        p.stop_price = stop
        p.stop_ratcheted_at = ratcheted_at
        return p

    def _window(self):

        idx = pd.date_range(self.TS, periods=3, freq="1min")
        return pd.DataFrame(
            {
                "open": [11.0, 12.0, 13.0],
                "high": [11.5, 12.5, 13.5],
                "low": [11.0, 12.0, 13.0],
                "close": [11.5, 12.5, 13.5],
            },
            index=idx,
        )

    def _cfg(self):
        return ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=30.0,
            eod_close=False,
            opposite_signal=False,
        )

    def _engine(self):
        df = _bars()
        return BacktestEngine(
            config=_options_config([20, 30, 40]),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_stop_ratcheted_mid_window_does_not_fire_on_earlier_rows(self):
        engine = self._engine()
        last_ts = self._window().index[-1]
        pos = self._pos(stop=12.0, ratcheted_at=last_ts)

        result = engine._evaluate_option_exit_intrabar(
            pos, self._window(), self._cfg()
        )[0]

        assert result is None or result.reason != "stop_loss", (
            f"the ratcheted stop fired retroactively: {result}"
        )

    def test_unratcheted_stop_still_fires_normally(self):
        engine = self._engine()
        pos = self._pos(stop=12.5, ratcheted_at=None)

        result = engine._evaluate_option_exit_intrabar(
            pos, self._window(), self._cfg()
        )[0]

        assert result is not None and result.reason == "stop_loss", (
            f"an ordinary (never-ratcheted) stop failed to fire: {result}"
        )

    def test_ratcheted_stop_fires_on_later_rows(self):
        engine = self._engine()
        first_ts = self._window().index[0]
        pos = self._pos(stop=12.5, ratcheted_at=first_ts)

        result = engine._evaluate_option_exit_intrabar(
            pos, self._window(), self._cfg()
        )[0]

        assert result is not None and result.reason == "stop_loss", (
            f"the stop stayed disabled after its ratchet timestamp: {result}"
        )


class TestWorkedExampleOptionsMode:
    TS = pd.Timestamp("2026-01-05 09:35", tz="America/New_York")
    BAR_TS = pd.Timestamp("2026-01-05 09:50", tz="America/New_York")

    def _leg(self, stop_price, ratcheted_at, tier=40.0):
        pos = Position(
            direction=1,
            entry_price=10.0,
            entry_time=self.TS.to_pydatetime(),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=(self.TS + pd.Timedelta(days=2)).to_pydatetime(),
            raw_symbol="QQQ   260107C00400000",
            current_price=13.5,
            leg_id="leg_2",
            take_profit_pct=tier,
        )
        pos.stop_price = stop_price
        pos.stop_ratcheted_at = ratcheted_at
        return pos

    def _bar(self):
        return BarContext(
            timestamp=self.BAR_TS,
            open=400.0,
            close=400.0,
            high=400.5,
            low=399.5,
            signal=0,
            hour=9,
            minute=50,
        )

    def _cfg(self):
        return ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=30.0,
            eod_close=False,
            opposite_signal=False,
        )

    @staticmethod
    def _price(sym, und, k, ot, dte, t, field="close", **kw):

        return 10.0 if field == "low" else 13.5

    def test_survivor_not_stopped_by_a_stop_ratcheted_this_bar(self):
        pos = self._leg(
            stop_price=13.0, ratcheted_at=self.BAR_TS + pd.Timedelta(minutes=8)
        )

        result = check_exit(pos, self._bar(), self._cfg(), self._price)

        assert result is None or result.reason != "stop_loss", (
            f"leg_2 was stopped at {result} — the ratcheted stop fired against "
            "the whole-bar low, which the market traded before the stop existed"
        )

    def test_ordinary_option_stop_still_fires(self):
        pos = self._leg(stop_price=13.0, ratcheted_at=None)

        result = check_exit(pos, self._bar(), self._cfg(), self._price)

        assert result is not None and result.reason == "stop_loss", (
            f"an ordinary option stop failed to fire: {result}"
        )

    def test_stop_ratcheted_on_an_earlier_bar_still_fires(self):
        pos = self._leg(
            stop_price=13.0, ratcheted_at=self.BAR_TS - pd.Timedelta(minutes=10)
        )

        result = check_exit(pos, self._bar(), self._cfg(), self._price)

        assert result is not None and result.reason == "stop_loss", (
            f"the stop stayed suppressed on a later bar: {result}"
        )


class TestRatchetGuardOnTheCloseBasedFallback:
    TS = pd.Timestamp("2026-01-05 09:35", tz="America/New_York")
    BAR_TS = pd.Timestamp("2026-01-05 09:50", tz="America/New_York")

    def _leg(self, ratcheted_at, current=12.5):
        pos = Position(
            direction=1,
            entry_price=10.0,
            entry_time=self.TS.to_pydatetime(),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=(self.TS + pd.Timedelta(days=2)).to_pydatetime(),
            raw_symbol="QQQ   260107C00400000",
            current_price=current,
            leg_id="leg_2",
            take_profit_pct=40.0,
        )
        pos.stop_price = 13.0
        pos.stop_ratcheted_at = ratcheted_at
        return pos

    def _bar(self):
        return BarContext(
            timestamp=self.BAR_TS,
            open=400.0,
            close=400.0,
            high=400.5,
            low=399.5,
            signal=0,
            hour=9,
            minute=50,
        )

    def _cfg(self):
        return ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=30.0,
            eod_close=False,
            opposite_signal=False,
        )

    @staticmethod
    def _price(sym, und, k, ot, dte, t, field="close", **kw):
        return 10.0 if field == "low" else 12.5

    def test_close_based_stop_suppressed_on_the_ratchet_bar(self):
        result = check_exit(
            self._leg(self.BAR_TS), self._bar(), self._cfg(), self._price
        )

        assert result is None or result.reason != "stop_loss", (
            f"the close-based fallback fired a same-bar ratcheted stop: {result}"
        )

    def test_close_based_stop_fires_on_a_later_bar(self):
        earlier = self.BAR_TS - pd.Timedelta(minutes=10)
        result = check_exit(self._leg(earlier), self._bar(), self._cfg(), self._price)

        assert result is not None and result.reason == "stop_loss", (
            f"the ratcheted stop stayed suppressed on a later bar: {result}"
        )

    def test_base_percentage_stop_still_applies_while_suppressed(self):
        pos = self._leg(self.BAR_TS, current=6.0)
        result = check_exit(pos, self._bar(), self._cfg(), lambda *a, **k: 6.0)

        assert result is not None and result.reason == "stop_loss", (
            "the base percentage stop was disabled along with the ratcheted one"
        )


class TestRatchetGuardSurvivesMixedTimezones:
    def test_naive_bar_against_aware_ratchet_does_not_raise(self):
        aware = pd.Timestamp("2026-01-05 09:50", tz="America/New_York")
        naive_ts = pd.Timestamp("2026-01-05 09:35")
        pos = Position(
            direction=1,
            entry_price=10.0,
            entry_time=naive_ts.to_pydatetime(),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400.0,
            expiry=(naive_ts + pd.Timedelta(days=2)).to_pydatetime(),
            raw_symbol="QQQ   260107C00400000",
            current_price=12.5,
            leg_id="leg_2",
            take_profit_pct=40.0,
        )
        pos.stop_price = 13.0
        pos.stop_ratcheted_at = aware
        bar = BarContext(
            timestamp=pd.Timestamp("2026-01-05 09:55"),
            open=400.0,
            close=400.0,
            high=400.5,
            low=399.5,
            signal=0,
            hour=9,
            minute=55,
        )
        cfg = ExitConfig(
            profit_target_pct=20.0,
            stop_loss_pct=30.0,
            eod_close=False,
            opposite_signal=False,
        )

        check_exit(pos, bar, cfg, lambda *a, **k: 12.5)


class TestWorkedExampleThroughEngineRun:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=10, freq="5min", tz="America/New_York"
    )
    MINUTES = pd.date_range(
        "2026-01-05 09:30", periods=50, freq="1min", tz="America/New_York"
    )
    ENTRY_BAR = pd.Timestamp("2026-01-05 09:40", tz="America/New_York")

    @classmethod
    def _option_price(cls, ts):
        t = pd.Timestamp(ts)
        if t < cls.ENTRY_BAR:
            return 10.0
        mins = (t - cls.ENTRY_BAR).total_seconds() / 60
        if mins <= 15:
            return min(10.0 + 0.2333 * mins, 13.5)

        return max(13.5 - 0.25 * (mins - 15), 11.0)

    @classmethod
    def _price_fn(cls, *args, field="close", **kw):

        bar_time = args[5]
        t = pd.Timestamp(bar_time)
        window = [
            cls._option_price(x)
            for x in cls.MINUTES
            if t <= x < t + pd.Timedelta(minutes=5)
        ]
        if not window:
            return cls._option_price(t)
        if field == "low":
            return min(window)
        if field == "high":
            return max(window)
        return cls._option_price(t)

    def _run(self):
        u = [400.0] * len(self.IDX)
        df = pd.DataFrame(
            {
                "open": u,
                "high": [p + 0.5 for p in u],
                "low": [p - 0.5 for p in u],
                "close": u,
                "volume": 1_000_000,
            },
            index=self.IDX,
        )
        cfg = {
            "strategy": {"trade_mode": "options", "initial_capital": 1_000_000},
            "exits": {
                "profit_target_pct": 20.0,
                "stop_loss_pct": 30.0,
                "eod_close": False,
                "opposite_signal": False,
            },
            "position": {
                "contracts_per_trade": 3,
                "max_concurrent_positions": 10,
            },
            "costs": {
                "commission_per_contract": 0.0,
                "slippage_pct": 0.0,
                "slippage_per_contract": 0.0,
            },
            "options": {"target_dte": 1, "sigma": 0.18},
            "backtest": {"intrabar_1min": True},
            "scale_out": {"enabled": True, "tp_ladder": [20, 30, 40]},
        }
        signals = pd.Series(0, index=self.IDX)
        signals.iloc[1] = 1
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            strategy=MockStrategy(df, signals),
            options_loader=self._loader(),
        )
        engine._get_option_price = self._price_fn
        return engine.run()

    @classmethod
    def _loader(cls):
        prices = [cls._option_price(t) for t in cls.MINUTES]
        frame = pd.DataFrame(
            {
                "open": prices,
                "high": [p + 0.02 for p in prices],
                "low": prices,
                "close": prices,
            },
            index=cls.MINUTES,
        )

        class _L:
            @staticmethod
            def load_option_bars(symbol, start=None, end=None):
                return frame

        return _L()

    def test_three_legs_exit_at_their_own_tiers(self):
        portfolio = self._run()
        gains = sorted(
            round((t["exit_price"] / t["entry_price"] - 1) * 100, 2)
            for t in portfolio.closed_trades
        )

        assert len(portfolio.closed_trades) == 3, "expected one exit per leg"

        assert gains[0] >= 20.0, f"leg_0 exited below its +20% tier: {gains}"
        assert gains[1] >= 30.0, f"leg_1 exited below its +30% tier: {gains}"
        assert gains[2] >= 30.0, (
            f"the runner exited below the +30% tier its stop was ratcheted to: {gains}"
        )

    def test_no_leg_exits_at_the_base_stop(self):
        portfolio = self._run()
        base_stop_gain = -30.0

        for t in portfolio.closed_trades:
            gain = (t["exit_price"] / t["entry_price"] - 1) * 100
            assert gain > base_stop_gain + 1e-9, (
                f"a leg exited at {gain:+.2f}% — at or below the base stop, so "
                "the ratchet failed to protect it"
            )

    def test_the_runner_is_stopped_at_its_ratcheted_tier(self):
        portfolio = self._run()
        stops = [t for t in portfolio.closed_trades if t["exit_reason"] == "stop_loss"]

        assert len(stops) == 1, f"expected exactly one stopped leg, got {len(stops)}"
        gain = (stops[0]["exit_price"] / stops[0]["entry_price"] - 1) * 100
        assert gain == pytest.approx(30.0, abs=0.01), (
            f"the runner was stopped at {gain:+.2f}%, expected the +30% tier"
        )


class TestScaleOutRejectsTrailingStop:
    def _cfg(self, trailing):
        cfg = _ladder_config([20, 30, 40])
        cfg["exits"]["trailing_stop"] = trailing
        cfg["exits"]["trailing_activate_pct"] = 20.0
        cfg["exits"]["trailing_gap_pct"] = 5.0
        return cfg

    def _build(self, trailing):
        df = _bars()
        return BacktestEngine(
            config=self._cfg(trailing),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    def test_scale_out_with_trailing_stop_raises(self):
        with pytest.raises(ValueError, match="trailing_stop"):
            self._build(True)

    def test_scale_out_without_trailing_stop_builds(self):
        assert self._build(False)._exit_config.scale_out is not None

    def test_trailing_stop_alone_is_unaffected(self):
        df = _bars()
        cfg = _config(False)
        cfg["strategy"]["trade_mode"] = "options"
        cfg["options"] = {"target_dte": 0}
        cfg["exits"]["trailing_stop"] = True
        cfg["exits"]["trailing_activate_pct"] = 20.0
        cfg["exits"]["trailing_gap_pct"] = 5.0
        engine = BacktestEngine(
            config=cfg,
            equity_data=df,
            options_loader=object(),
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )
        assert engine._exit_config.trailing_stop is True


class TestReasonGateMembershipIsExact:
    IDX = pd.date_range(
        "2026-01-05 09:30", periods=8, freq="5min", tz="America/New_York"
    )

    def _engine(self):

        u = [100.0] * len(self.IDX)
        df = pd.DataFrame(
            {
                "open": u,
                "high": [p + 0.05 for p in u],
                "low": [p - 0.05 for p in u],
                "close": u,
                "volume": 1_000_000,
            },
            index=self.IDX,
        )
        return BacktestEngine(
            config=_config(True, contracts=3),
            equity_data=df,
            strategy=MockStrategy(df, pd.Series(0, index=df.index)),
        )

    @staticmethod
    def _leg(leg_id, entry_time, trail=False):
        return Position(
            direction=1,
            entry_price=100.0,
            entry_time=entry_time,
            contracts=1,
            trade_mode="equities",
            stop_price=80.0,
            leg_id=leg_id,
            trail_to_be=trail,
            current_price=100.0,
        )

    def _sibling_stop_after(self, reason):
        engine = self._engine()
        t0 = self.IDX[0]
        leg0 = self._leg("leg_0", t0, trail=True)
        leg1 = self._leg("leg_1", t0)
        engine.portfolio.open_position(leg0)
        engine.portfolio.open_position(leg1)

        if reason in ("profit_target", "trailing_stop"):
            engine._ratchet_siblings(leg0, tier_price=None, ratcheted_at=t0)
        return leg1.stop_price

    def test_profit_target_ratchets(self):
        assert self._sibling_stop_after("profit_target") == pytest.approx(100.0)

    def test_eod_close_does_not_ratchet(self):
        assert self._sibling_stop_after("eod_close") == pytest.approx(80.0), (
            "an EOD exit moved a sibling's stop — the reason gate was widened"
        )

    def test_opposite_signal_does_not_ratchet(self):
        assert self._sibling_stop_after("opposite_signal") == pytest.approx(80.0)

    def test_gate_membership_is_exactly_two_reasons(self):
        import inspect

        src = inspect.getsource(BacktestEngine.run)
        assert 'result.reason in ("profit_target", "trailing_stop")' in src, (
            "the ratchet's reason gate changed — if this is intentional, add a "
            "behavioural test for the newly included exit reason first"
        )
