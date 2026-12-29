from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

from src.constants import OPTIONS_MULTIPLIER


@dataclass
class Position:
    """Tracks an open equity or options position."""

    direction: int
    entry_price: float
    entry_time: datetime
    contracts: float
    trade_mode: str

    entry_time_is_approximate: Optional[bool] = None

    option_type: Optional[str] = None
    strike: Optional[float] = None
    expiry: Optional[datetime] = None
    raw_symbol: Optional[str] = None

    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None

    entry_iv: Optional[float] = None

    stop_price: Optional[float] = None
    limit_price: Optional[float] = None

    entry_bar_index: Optional[int] = None

    # Size of the order this position was opened by, when several scale-out
    # legs share one. None means the position was its own order.
    order_contracts: Optional[float] = None

    leg_id: Optional[str] = None
    trail_to_be: bool = False

    take_profit_pct: Optional[float] = None

    stop_ratcheted_at: Optional[object] = None
    # (last minute it applied, stop) for each stop a ratchet has replaced.
    replaced_stops: tuple = ()

    current_price: float = 0.0
    high_water: float = 0.0
    stock_entry_price: float = 0.0
    stock_high_water: float = 0.0
    price_is_stale: bool = False

    def __post_init__(self):
        if self.high_water == 0.0:
            self.high_water = self.entry_price
        if self.stock_high_water == 0.0:
            self.stock_high_water = self.stock_entry_price

    def ratchet_stop(self, price: float, known_by) -> None:
        """Raise the stop to ``price`` for the time after ``known_by``."""
        self.replaced_stops += ((known_by, self.stop_price),)
        self.stop_price = price
        self.stop_ratcheted_at = known_by

    def stop_at(self, ts) -> Optional[float]:
        """The stop in force at ``ts``; None when only the default applies.

        A bar or minute that began before a ratchet was known is still
        protected by the stop the ratchet replaced.
        """
        ts = pd.Timestamp(ts)
        try:
            for until, stop in self.replaced_stops:
                if ts <= pd.Timestamp(until):
                    return stop
            if self.stop_ratcheted_at is not None and ts <= pd.Timestamp(
                self.stop_ratcheted_at
            ):
                return None
        except TypeError:  # naive against aware: nothing to order by
            pass
        return self.stop_price

    def unrealized_pnl(self) -> float:
        """Dollar P&L for the position (options prices are per-share, x100 multiplier).

        Options are always long (long call or long put): direction does not flip the sign.
        """
        diff = self.current_price - self.entry_price
        if self.trade_mode == "options":
            return diff * self.contracts * OPTIONS_MULTIPLIER
        return diff * self.contracts * self.direction

    def pnl_pct(self) -> float:
        """Percent P&L relative to entry cost.

        Options are always long (long call or long put): appreciation is always a gain.
        Equities use direction: +1 long profits when price rises, -1 short profits when price falls.
        """
        if self.entry_price == 0:
            return 0.0
        if self.trade_mode == "options":
            return ((self.current_price - self.entry_price) / self.entry_price) * 100.0
        return (
            ((self.current_price - self.entry_price) / self.entry_price)
            * 100.0
            * self.direction
        )

    def update_price(self, price: float):
        self.current_price = price
        if self.trade_mode == "options":
            if price > self.high_water:
                self.high_water = price
        elif self.direction == 1:
            if price > self.high_water:
                self.high_water = price
        else:
            if self.high_water == 0.0 or price < self.high_water:
                self.high_water = price
