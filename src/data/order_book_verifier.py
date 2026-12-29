"""Order Book & Quote Liquidity Verifier

Evaluates top-of-book quote sizes and trade volumes to classify option execution liquidity into tiers:
- Tier 1 (HIGH): bid_size >= required_contracts and trade_volume_1s > 0 -> Full market execution at bid ($0.00 penalty)
- Tier 2 (MEDIUM): 0 < bid_size < required_contracts or trade_volume_1s == 0 -> Partial liquidity / 1-tick slippage penalty ($0.01)
- Tier 3 (LOW/PHANTOM): bid_size == 0 or bid_price == 0 -> Phantom liquidity / 2-tick slippage penalty ($0.02)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LiquidityEvaluation:
    tier: int
    tier_name: str
    bid_size: float
    trade_volume_1s: int
    slippage_penalty: float
    is_phantom_quote: bool
    recommended_action: str


def evaluate_quote_liquidity(
    bid_price: float,
    bid_size: float,
    trade_volume_1s: int = 0,
    required_contracts: int = 1,
    tick_size: float = 0.01,
) -> LiquidityEvaluation:
    """Classify quote liquidity tier and calculate fill price adjustment.

    Parameters
    ----------
    bid_price : float
        Current top-of-book bid price.
    bid_size : float
        Number of contracts available at top-of-book bid.
    trade_volume_1s : int, optional
        Trade volume executed during the current 1s tick, by default 0.
    required_contracts : int, optional
        Contracts to sell, by default 1.
    tick_size : float, optional
        Minimum price tick increment, by default 0.01.

    Returns
    -------
    LiquidityEvaluation.
        Dataclass containing liquidity tier and fill adjustment details.
    """
    if bid_price <= 0 or bid_size <= 0:
        return LiquidityEvaluation(
            tier=3,
            tier_name="PHANTOM",
            bid_size=0.0,
            trade_volume_1s=trade_volume_1s,
            slippage_penalty=2 * tick_size,
            is_phantom_quote=True,
            recommended_action="limit_peg_fallback",
        )

    if bid_size >= required_contracts and trade_volume_1s > 0:
        return LiquidityEvaluation(
            tier=1,
            tier_name="HIGH",
            bid_size=bid_size,
            trade_volume_1s=trade_volume_1s,
            slippage_penalty=0.0,
            is_phantom_quote=False,
            recommended_action="market_fill",
        )

    if bid_size >= required_contracts:
        return LiquidityEvaluation(
            tier=2,
            tier_name="MEDIUM",
            bid_size=bid_size,
            trade_volume_1s=trade_volume_1s,
            slippage_penalty=tick_size,
            is_phantom_quote=False,
            recommended_action="slippage_fill",
        )

    return LiquidityEvaluation(
        tier=2,
        tier_name="MEDIUM",
        bid_size=bid_size,
        trade_volume_1s=trade_volume_1s,
        slippage_penalty=tick_size,
        is_phantom_quote=False,
        recommended_action="slippage_fill",
    )
