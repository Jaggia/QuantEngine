import pytest
from src.data.order_book_verifier import (
    evaluate_quote_liquidity,
    LiquidityEvaluation,
)


def test_high_liquidity_tier():
    eval_res = evaluate_quote_liquidity(
        bid_price=2.50,
        bid_size=10.0,
        trade_volume_1s=5,
        required_contracts=1,
    )
    assert eval_res.tier == 1
    assert eval_res.tier_name == "HIGH"
    assert eval_res.slippage_penalty == 0.0
    assert eval_res.is_phantom_quote is False
    assert eval_res.recommended_action == "market_fill"


def test_medium_liquidity_tier_no_volume():
    eval_res = evaluate_quote_liquidity(
        bid_price=2.50,
        bid_size=5.0,
        trade_volume_1s=0,
        required_contracts=1,
    )
    assert eval_res.tier == 2
    assert eval_res.tier_name == "MEDIUM"
    assert eval_res.slippage_penalty == 0.01
    assert eval_res.is_phantom_quote is False
    assert eval_res.recommended_action == "slippage_fill"


def test_medium_liquidity_tier_partial_size():
    eval_res = evaluate_quote_liquidity(
        bid_price=2.50,
        bid_size=1.0,
        trade_volume_1s=10,
        required_contracts=5,
    )
    assert eval_res.tier == 2
    assert eval_res.tier_name == "MEDIUM"
    assert eval_res.slippage_penalty == 0.01


def test_phantom_liquidity_tier_zero_bid_size():
    eval_res = evaluate_quote_liquidity(
        bid_price=2.50,
        bid_size=0.0,
        trade_volume_1s=0,
        required_contracts=1,
    )
    assert eval_res.tier == 3
    assert eval_res.tier_name == "PHANTOM"
    assert eval_res.slippage_penalty == 0.02
    assert eval_res.is_phantom_quote is True
    assert eval_res.recommended_action == "limit_peg_fallback"


def test_phantom_liquidity_tier_zero_bid_price():
    eval_res = evaluate_quote_liquidity(
        bid_price=0.0,
        bid_size=100.0,
        trade_volume_1s=0,
        required_contracts=1,
    )
    assert eval_res.tier == 3
    assert eval_res.tier_name == "PHANTOM"
    assert eval_res.is_phantom_quote is True
