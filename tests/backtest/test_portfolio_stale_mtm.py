import pandas as pd
import pytest

from src.backtest.portfolio import Portfolio
from src.options.position import Position


def _opt(price=2.0, contracts=5):
    return Position(
        direction=1,
        entry_price=price,
        entry_time=pd.Timestamp("2024-11-26 10:00"),
        contracts=contracts,
        trade_mode="options",
        option_type="C",
        strike=501.0,
    )


def _pf():
    return Portfolio(
        initial_cash=10_000, config={"costs": {"commission_per_contract": 0.0}}
    )


def test_stale_position_keeps_last_known_value():
    pf = _pf()
    pos = _opt()
    pf.open_position(pos)
    pos.update_price(2.4)
    pos.price_is_stale = True
    assert pf.get_equity() == pytest.approx(10_000 - 1_000 + 2.4 * 100 * 5)


def test_mark_to_market_no_phantom_drawdown_on_stale_bar():
    pf = _pf()
    pos = _opt()
    pf.open_position(pos)
    pf.mark_to_market(pd.Timestamp("2024-11-26 10:05"))
    pos.price_is_stale = True
    pf.mark_to_market(pd.Timestamp("2024-11-26 10:10"))
    eq = pf.get_equity_df()["equity"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2])
    assert eq.iloc[-1] == pytest.approx(10_000)


def test_missing_mark_falls_back_to_entry_price():
    pf = _pf()
    pos = _opt()
    pf.open_position(pos)
    pos.current_price = None
    assert pf.get_equity() == pytest.approx(10_000)
