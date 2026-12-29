import pytest
from datetime import datetime

from src.options.position import Position
from src.backtest.portfolio import Portfolio


@pytest.fixture
def config():
    return {
        "costs": {
            "commission_per_contract": 0.65,
            "slippage_pct": 0.1,
            "slippage_per_contract": 0.10,
        },
        "exits": {
            "profit_target_pct": 17.0,
            "stop_loss_pct": 12.0,
            "eod_close": True,
            "opposite_signal": True,
        },
        "position": {"max_concurrent_positions": 1},
    }


class TestPosition:
    def test_equity_pnl(self):
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pos.update_price(405.0)
        assert pos.unrealized_pnl() == 500.0

    def test_option_pnl(self):
        pos = Position(
            direction=1,
            entry_price=3.00,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400,
            expiry=datetime(2023, 1, 10),
        )
        pos.update_price(4.50)

        assert pos.unrealized_pnl() == 150.0

    def test_pnl_pct(self):
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pos.update_price(420.0)
        assert pos.pnl_pct() == pytest.approx(5.0)

    def test_pnl_pct_short_equity(self):
        pos = Position(
            direction=-1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pos.update_price(380.0)

        assert pos.pnl_pct() == pytest.approx(5.0)

    def test_pnl_pct_short_equity_loss(self):
        pos = Position(
            direction=-1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pos.update_price(420.0)

        assert pos.pnl_pct() == pytest.approx(-5.0)


class TestPortfolio:
    def test_open_and_close_equity(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pf.open_position(pos)

        assert pf.cash == pytest.approx(59_895.0, abs=0.01)
        assert len(pf.positions) == 1

        pf.close_position(
            pos,
            exit_price=410.0,
            exit_time=datetime(2023, 1, 3, 12, 0),
            reason="profit_target",
        )
        assert len(pf.positions) == 0
        assert len(pf.closed_trades) == 1
        assert pf.closed_trades[0]["exit_reason"] == "profit_target"

    def test_can_open_respects_max(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        assert pf.can_open()
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pf.open_position(pos)
        assert not pf.can_open()

    def test_mark_to_market(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pf.open_position(pos)
        pos.update_price(410.0)
        pf.mark_to_market(datetime(2023, 1, 3, 10, 5))
        assert len(pf.equity_curve) == 1

        assert pf.equity_curve[0]["equity"] == pytest.approx(100_895.0, abs=0.01)

    def test_close_position_pnl_correctness(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pf.open_position(pos)
        pf.close_position(
            pos,
            exit_price=410.0,
            exit_time=datetime(2023, 1, 3, 12, 0),
            reason="profit_target",
        )

        assert pf.closed_trades[0]["pnl"] == pytest.approx(789.0, abs=0.01)

    def test_options_position_cash_flow(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=1,
            entry_price=5.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400,
            expiry=datetime(2023, 1, 10),
        )
        pf.open_position(pos)

        cash_after_open = pf.cash
        assert cash_after_open == pytest.approx(100_000 - 500.75, abs=0.01)
        pf.close_position(
            pos,
            exit_price=7.0,
            exit_time=datetime(2023, 1, 3, 12, 0),
            reason="profit_target",
        )

        assert pf.cash == pytest.approx(cash_after_open + 700 - 0.75, abs=0.01)

        assert pf.closed_trades[0]["pnl"] == pytest.approx(198.50, abs=0.01)

    def test_short_equity_open_cash_flow(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=-1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pf.open_position(pos)

        assert pf.cash == pytest.approx(139_895.0, abs=0.01)

    def test_short_equity_close_pnl(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=-1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pf.open_position(pos)
        pf.close_position(
            pos,
            exit_price=390.0,
            exit_time=datetime(2023, 1, 3, 12, 0),
            reason="profit_target",
        )

        assert pf.closed_trades[0]["pnl"] == pytest.approx(791.0, abs=0.01)
        assert pf.closed_trades[0]["direction"] == "short"

    def test_short_equity_loss_when_price_rises(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=-1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=100,
            trade_mode="equities",
        )
        pf.open_position(pos)
        pf.close_position(
            pos,
            exit_price=410.0,
            exit_time=datetime(2023, 1, 3, 12, 0),
            reason="stop_loss",
        )

        assert pf.closed_trades[0]["pnl"] == pytest.approx(-1_211.0, abs=0.01)

    def test_transaction_costs_deducted(self, config):
        pf = Portfolio(initial_cash=100_000, config=config)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pf.open_position(pos)

        expected_cost = pos.contracts * (400.0 + 0.65 + 400.0 * 0.001)
        assert pf.cash == pytest.approx(100_000 - expected_cost, abs=0.01)


class TestOptionsSlippageCostModel:
    def test_options_use_only_slippage_per_contract(self):
        cfg = {
            "costs": {
                "commission_per_contract": 0.65,
                "slippage_pct": 1.0,
                "slippage_per_contract": 0.10,
            },
        }
        pf = Portfolio(initial_cash=100_000, config=cfg)
        pos = Position(
            direction=1,
            entry_price=5.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400,
            expiry=datetime(2023, 1, 10),
        )
        pf.open_position(pos)

        assert pf.cash == pytest.approx(99_499.25, abs=0.01), (
            "Options slippage must use only slippage_per_contract, not slippage_pct"
        )

    def test_equities_use_only_slippage_pct(self):
        cfg = {
            "costs": {
                "commission_per_contract": 0.65,
                "slippage_pct": 0.1,
                "slippage_per_contract": 0.10,
            },
        }
        pf = Portfolio(initial_cash=100_000, config=cfg)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pf.open_position(pos)

        assert pf.cash == pytest.approx(99_598.95, abs=0.01), (
            "Equity slippage must use only slippage_pct, not slippage_per_contract"
        )

    def test_options_transaction_cost_two_contracts(self):
        cfg = {
            "costs": {
                "commission_per_contract": 0.65,
                "slippage_pct": 1.0,
                "slippage_per_contract": 0.10,
            },
        }
        pf = Portfolio(initial_cash=100_000, config=cfg)
        pos = Position(
            direction=1,
            entry_price=5.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=2,
            trade_mode="options",
            option_type="C",
            strike=400,
            expiry=datetime(2023, 1, 10),
        )
        pf.open_position(pos)

        assert pf.cash == pytest.approx(98_998.50, abs=0.01)

    def test_options_slippage_extreme_pct_ignored(self):
        cfg = {
            "costs": {
                "commission_per_contract": 0.65,
                "slippage_pct": 99.0,
                "slippage_per_contract": 0.05,
            },
        }
        pf = Portfolio(initial_cash=100_000, config=cfg)
        pos = Position(
            direction=1,
            entry_price=5.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400,
            expiry=datetime(2023, 1, 10),
        )
        pf.open_position(pos)

        assert pf.cash == pytest.approx(99_499.30, abs=0.01), (
            "slippage_pct=99.0 must not affect options pricing"
        )


class TestPortfolioInsufficientFunds:
    def test_long_equity_raises_when_cash_too_low(self, config):

        pf = Portfolio(initial_cash=4_000.0, config=config)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=10,
            trade_mode="equities",
        )
        cash_before = pf.cash
        with pytest.raises(ValueError, match="Insufficient funds"):
            pf.open_position(pos)

        assert pf.cash == cash_before
        assert len(pf.positions) == 0

    def test_options_raises_when_cash_too_low(self, config):

        pf = Portfolio(initial_cash=400.0, config=config)
        pos = Position(
            direction=1,
            entry_price=5.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="options",
            option_type="C",
            strike=400,
            expiry=datetime(2023, 1, 10),
        )
        cash_before = pf.cash
        with pytest.raises(ValueError, match="Insufficient funds"):
            pf.open_position(pos)
        assert pf.cash == cash_before
        assert len(pf.positions) == 0

    def test_short_equity_raises_when_cash_too_low(self, config):
        pf = Portfolio(initial_cash=1.0, config=config)
        pos = Position(
            direction=-1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=10,
            trade_mode="equities",
        )
        cash_before = pf.cash
        with pytest.raises(ValueError, match="Insufficient funds"):
            pf.open_position(pos)
        assert pf.cash == cash_before
        assert len(pf.positions) == 0

    def test_long_equity_succeeds_with_exact_funds(self, config):

        pf = Portfolio(initial_cash=401.05, config=config)
        pos = Position(
            direction=1,
            entry_price=400.0,
            entry_time=datetime(2023, 1, 3, 10, 0),
            contracts=1,
            trade_mode="equities",
        )
        pf.open_position(pos)
        assert len(pf.positions) == 1
        assert pf.cash == pytest.approx(0.0, abs=0.01)


class TestOptionsSlippage:
    @staticmethod
    def _portfolio(**costs):
        base = {
            "commission_per_contract": 0.0,
            "commission_min_per_order": 0.0,
            "slippage_per_contract": 0.0,
            "slippage_pct_of_premium": 0.0,
        }
        base.update(costs)
        return Portfolio(initial_cash=1_000_000, config={"costs": base})

    @pytest.mark.parametrize("premium", [0.20, 0.50, 1.20, 3.00])
    def test_pct_of_premium_is_scale_invariant(self, premium):
        p = self._portfolio(slippage_pct_of_premium=0.87)
        cost = p._transaction_cost(premium, 1, "options")
        notional = premium * 100
        assert cost / notional * 100 == pytest.approx(0.87, rel=1e-9)

    def test_round_trip_matches_the_measured_spread(self):
        p = self._portfolio(slippage_pct_of_premium=0.87)
        one_leg = p._transaction_cost(1.20, 1, "options")
        notional = 1.20 * 100
        assert 2 * one_leg / notional * 100 == pytest.approx(1.74, rel=1e-9)

    def test_flat_per_contract_still_works(self):
        p = self._portfolio(slippage_per_contract=0.10)
        assert p._transaction_cost(1.20, 3, "options") == pytest.approx(0.30)

    def test_both_forms_sum(self):
        p = self._portfolio(slippage_per_contract=0.10, slippage_pct_of_premium=1.0)

        assert p._transaction_cost(1.00, 2, "options") == pytest.approx(0.20 + 2.0)

    def test_scales_with_contract_count(self):
        p = self._portfolio(slippage_pct_of_premium=0.87)
        one = p._transaction_cost(1.20, 1, "options")
        ten = p._transaction_cost(1.20, 10, "options")
        assert ten == pytest.approx(one * 10)

    def test_not_applied_to_equities(self):
        p = self._portfolio(slippage_pct_of_premium=0.87)
        assert p._transaction_cost(400.0, 10, "equities") == pytest.approx(0.0)

    def test_zero_by_default(self):
        p = self._portfolio()
        assert p._transaction_cost(1.20, 1, "options") == pytest.approx(0.0)
