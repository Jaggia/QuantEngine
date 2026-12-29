import logging
import math
from datetime import datetime
from typing import List, Optional

import pandas as pd

from src.constants import OPTIONS_MULTIPLIER
from src.options.position import Position

logger = logging.getLogger(__name__)


class Portfolio:
    """Tracks cash, open positions, closed trades, and equity curve."""

    def __init__(self, initial_cash: float = 100_000.0, config: dict = None):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.config = config or {}
        self.positions: List[Position] = []
        self.closed_trades: List[dict] = []
        self.equity_curve: List[dict] = []

    @staticmethod
    def _notional(price: float, contracts: int, trade_mode: str) -> float:
        """Compute notional value, applying 100x multiplier for options."""
        n = price * contracts
        if trade_mode == "options":
            n *= 100
        return n

    def _positions_value(self) -> float:
        """Sum marked-to-market value of all open positions."""
        value = 0.0
        for pos in self.positions:
            price = pos.current_price
            if price is None:
                price = pos.entry_price
            if price is None:
                continue
            if pos.trade_mode == "options":
                value += self._notional(price, pos.contracts, pos.trade_mode)
            else:
                value += pos.direction * self._notional(
                    price, pos.contracts, pos.trade_mode
                )
        return value

    @property
    def costs(self):
        return self.config.get("costs", {})

    def _transaction_cost(
        self,
        price: float,
        contracts: int,
        mode: str,
        charge_premium_spread: bool = True,
        order_contracts: Optional[float] = None,
    ) -> float:
        """Calculate commission + slippage for a trade.

        Two slippage parameters exist, each intended for a different trade mode:

        - ``slippage_pct`` (percentage of premium): models the bid-ask spread as a
          fraction of the share price.  Applied to **equities only**.
          Formula: price * (slippage_pct / 100) * contracts
          The 100× options multiplier is *not* applied here; equity notional is
          already price × contracts.

        - ``slippage_per_contract`` (flat dollar per contract): models the half
          bid-ask spread on an option (e.g. $0.10 per contract).  Applied to
          **options only**.  The 100× contract multiplier is already priced into
          this dollar figure, so no additional scaling is needed.
          Formula: slippage_per_contract * contracts

        - ``slippage_pct_of_premium`` (percent of premium notional): the same
          half-spread expressed as a share of mid, which is how it is actually
          measured.  Applied to **options only**, summed with
          ``slippage_per_contract`` so either form can be used alone.
          Formula: price * contracts * 100 * pct / 100

        ``slippage_pct`` and the options parameters are **mode-specific
        alternatives**, not additive.  Applying both to the same trade would
        double-count slippage.

        ``order_contracts`` is the size of the whole order when ``contracts``
        is one leg of it: the per-order minimum applies once and each leg
        carries its share.
        """
        order = order_contracts or contracts
        commission = max(
            self.costs.get("commission_per_contract", 0.0) * order,
            self.costs.get("commission_min_per_order", 0.0),
        )
        if order != contracts:
            commission *= contracts / order
        if mode == "options":
            slippage = (self.costs.get("slippage_per_contract") or 0.0) * contracts

            if charge_premium_spread:
                pct_of_premium = self.costs.get("slippage_pct_of_premium", 0.0) / 100.0
                if pct_of_premium:
                    slippage += price * contracts * OPTIONS_MULTIPLIER * pct_of_premium
        else:
            slippage_pct = self.costs.get("slippage_pct", 0.0) / 100.0
            slippage = price * slippage_pct * contracts
        return commission + slippage

    def affordable_shares(self, cash: float, price: float) -> float:
        """Most shares whose notional plus entry costs fit within ``cash``."""
        per_share = price * (1 + self.costs.get("slippage_pct", 0.0) / 100.0)
        commission = self.costs.get("commission_per_contract", 0.0)
        minimum = self.costs.get("commission_min_per_order", 0.0)
        shares = min(cash / (per_share + commission), (cash - minimum) / per_share)
        # Stay a hair inside so float rounding cannot push the order over.
        return shares * (1 - 1e-12)

    def _entry_cost(self, position: Position) -> float:
        return self._transaction_cost(
            position.entry_price,
            position.contracts,
            position.trade_mode,
            order_contracts=position.order_contracts,
        )

    def open_order(self, legs: List[Position]) -> int:
        """Open the legs of one entry order and return how many were opened.

        When cash cannot cover the whole order it shrinks from the last leg.
        Commission is charged on the size actually opened.
        """
        size = math.fsum(leg.contracts for leg in legs)
        for count in range(len(legs), 0, -1):
            order = legs[:count]
            price, mode = order[0].entry_price, order[0].trade_mode
            # Priced as one order: adding up the legs' shares of its commission
            # would leave a rounding error that could cost the last leg.
            required = self._notional(price, size, mode) + self._transaction_cost(
                price, size, mode
            )
            if self._available_cash() >= required * (1 - 1e-12):
                for leg in order:
                    leg.order_contracts = size
                    self._book(leg)
                return count
            size -= order[-1].contracts
        return 0

    def _available_cash(self) -> float:
        """Cash not reserved to buy back open shorts."""
        return self.cash - sum(
            2.0 * p.entry_price * p.contracts
            for p in self.positions
            if p.trade_mode != "options" and p.direction == -1
        )

    def open_position(self, position: Position):
        """Open a new position, adjusting cash.

        All positions require sufficient cash (notional + costs) to open.
        No margin — shorts are cash-secured: you must have the capital to back
        the short even though the accounting credits proceeds to cash.

        Equities long:  cash -= notional + costs  (buy shares)
        Equities short: cash += notional - costs  (receive short-sale proceeds)
        Options:        cash -= notional + costs  (always pay premium)
        """
        notional = self._notional(
            position.entry_price, position.contracts, position.trade_mode
        )
        txn_cost = self._entry_cost(position)

        available_cash = self._available_cash()
        required = notional + txn_cost
        if available_cash < required:
            mode_label = (
                f"{position.option_type} option"
                if position.trade_mode == "options"
                else ("long" if position.direction == 1 else "short") + " equity"
            )
            logger.warning(
                "Insufficient funds to open %s position: need $%.2f, have $%.2f available",
                mode_label,
                required,
                available_cash,
            )
            raise ValueError(
                f"Insufficient funds: need ${required:.2f}, have ${available_cash:.2f}"
            )

        self._book(position)

    def _book(self, position: Position):
        """Record a position the caller has checked the cash for."""
        notional = self._notional(
            position.entry_price, position.contracts, position.trade_mode
        )
        txn_cost = self._entry_cost(position)
        required = notional + txn_cost
        if position.trade_mode == "options":
            self.cash -= required
        else:
            if position.direction == 1:
                self.cash -= required
            else:
                self.cash += notional - txn_cost

        position.current_price = position.entry_price
        position.high_water = position.entry_price
        self.positions.append(position)

    def close_position(
        self,
        position: Position,
        exit_price: float,
        exit_time: datetime,
        reason: str,
        charge_premium_spread: Optional[bool] = None,
    ):
        position.update_price(exit_price)

        if charge_premium_spread is None:
            charge_premium_spread = reason != "profit_target"
        txn_cost = self._transaction_cost(
            exit_price,
            position.contracts,
            position.trade_mode,
            charge_premium_spread=charge_premium_spread,
        )

        notional = self._notional(exit_price, position.contracts, position.trade_mode)

        if position.trade_mode == "options":
            self.cash += notional - txn_cost
        else:
            self.cash += position.direction * notional - txn_cost

        entry_notional = self._notional(
            position.entry_price, position.contracts, position.trade_mode
        )
        exit_notional = self._notional(
            exit_price, position.contracts, position.trade_mode
        )
        if position.trade_mode == "options":
            pnl = (exit_notional - entry_notional) - (
                self._entry_cost(position)
                + txn_cost
            )
        else:
            pnl = position.direction * (exit_notional - entry_notional) - (
                self._entry_cost(position)
                + txn_cost
            )

        entry_notional_for_pct = self._notional(
            position.entry_price, position.contracts, position.trade_mode
        )
        pnl_pct = (
            round((pnl / entry_notional_for_pct) * 100.0, 2)
            if entry_notional_for_pct != 0
            else 0.0
        )

        self.closed_trades.append(
            {
                "entry_time": position.entry_time,
                "exit_time": exit_time,
                "direction": "long" if position.direction == 1 else "short",
                "trade_mode": position.trade_mode,
                "entry_price": position.entry_price,
                "exit_price": exit_price,
                "contracts": position.contracts,
                "pnl": round(pnl, 2),
                "pnl_pct": pnl_pct,
                "exit_reason": reason,
                "strike": position.strike,
                "expiry": position.expiry,
                "option_type": position.option_type,
                "delta": position.delta,
                "gamma": position.gamma,
                "theta": position.theta,
                "vega": position.vega,
            }
        )

        for idx, p in enumerate(self.positions):
            if p is position:
                self.positions.pop(idx)
                break

    def mark_to_market(
        self, timestamp: datetime, unsettled_cash: float = 0.0, held_value: float = 0.0
    ):
        """Record current portfolio equity.

        Long positions add value; short positions are liabilities.

        ``unsettled_cash`` is the net proceeds of exits that fill only after
        the bar being recorded, and ``held_value`` what those positions were
        still worth within it.
        """
        cash = self.cash - unsettled_cash
        equity = cash + self._positions_value() + held_value
        self.equity_curve.append(
            {"timestamp": timestamp, "equity": equity, "cash": cash}
        )

    def get_equity(self) -> float:
        return self.cash + self._positions_value()

    def get_equity_df(self) -> pd.DataFrame:
        if not self.equity_curve:
            return pd.DataFrame(columns=["equity", "cash"])
        return pd.DataFrame(self.equity_curve).set_index("timestamp")

    def record_initial_equity(self, timestamp) -> None:
        """Record the starting equity as the first equity curve point (t=0 baseline)."""
        self.equity_curve.insert(
            0,
            {
                "timestamp": timestamp,
                "equity": self.initial_cash,
                "cash": self.initial_cash,
            },
        )

    def get_trade_log(self) -> pd.DataFrame:
        return pd.DataFrame(self.closed_trades)

    def has_open_position(self, direction: Optional[int] = None) -> bool:
        if direction is None:
            return len(self.positions) > 0
        return any(p.direction == direction for p in self.positions)

    def can_open(self) -> bool:
        """Return True if there is capacity for one new position."""
        max_pos = self.config.get("position", {}).get("max_concurrent_positions", 1)
        return len(self.positions) < max_pos
