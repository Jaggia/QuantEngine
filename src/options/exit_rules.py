import logging
from typing import Optional

import pandas as pd

from src.constants import DEFAULT_EOD_CUTOFF
from src.options.position import Position

logger = logging.getLogger(__name__)


def _is_eod(hour: int, minute: int, cutoff_time: str) -> bool:
    """Return True if (hour, minute) is at or after the HH:MM cutoff.

    Lazy-imports from trade_logic to avoid circular imports
    (trade_logic imports check_option_exit from this module).
    """
    from src.backtest.trade_logic import _is_eod as _impl

    return _impl(hour, minute, cutoff_time)


def check_option_exit(
    pos: Position,
    signal: int,
    ts: pd.Timestamp,
    profit_target_pct: float,
    stop_loss_pct: float,
    eod_close: bool,
    opposite_signal_enabled: bool,
    eod_cutoff_time: str = DEFAULT_EOD_CUTOFF,
    zero_dte_safeguard: bool = True,
    zero_dte_cutoff_time: str = DEFAULT_EOD_CUTOFF,
    is_entry_bar: bool = False,
    tp_evaluable: bool = True,
    half_spread_pct: float = 0.0,
) -> Optional[str]:
    # Lazy import: trade_logic imports this module.
    from src.backtest.trade_logic import at_least, at_most, option_stop_level

    # A long option is sold on the bid, so levels are tested against the
    # mark less the half-spread, not the mark itself.
    bid = pos.current_price * (1 - half_spread_pct / 100.0)

    if 0 < stop_loss_pct < 1:
        logger.warning(
            f"stop_loss_pct={stop_loss_pct} looks like a fraction (0-1 scale) but "
            f"pnl_pct() returns 0-100 scale. Use e.g. 20.0 for 20%, not 0.20."
        )
    if 0 < profit_target_pct < 1:
        logger.warning(
            f"profit_target_pct={profit_target_pct} looks like a fraction (0-1 scale) but "
            f"pnl_pct() returns 0-100 scale. Use e.g. 20.0 for 20%, not 0.20."
        )

    if not is_entry_bar and pos.entry_price:
        if at_most(bid, option_stop_level(pos, stop_loss_pct, ts)):
            return "stop_loss"

        target = pos.entry_price * (1 + profit_target_pct / 100.0)
        if tp_evaluable and at_least(bid, target):
            return "profit_target"
    if opposite_signal_enabled and signal != 0 and signal != pos.direction:
        return "opposite_signal"

    if eod_close and _is_eod(ts.hour, ts.minute, eod_cutoff_time):
        return "eod_close"

    if pos.expiry is not None:
        expiry_ts = pd.Timestamp(pos.expiry)

        if (
            zero_dte_safeguard
            and ts.date() == expiry_ts.date()
            and _is_eod(ts.hour, ts.minute, zero_dte_cutoff_time)
        ):
            return "expiration"

        if ts.date() > expiry_ts.date():
            return "expiration"

    return None
