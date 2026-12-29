import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Optional

import pandas as pd

from src.constants import DEFAULT_EOD_CUTOFF

logger = logging.getLogger(__name__)

from src.options.entry_logic import build_option_position
from src.options.exit_rules import check_option_exit
from src.options.position import Position
from src.options.utils import dte_years
from src.utils.config_schema import RATCHET_MODES

PriceFn = Callable


@dataclass(frozen=True)
class BarContext:
    """Immutable snapshot of a single bar for trade logic."""

    timestamp: object
    open: float
    close: float
    high: float
    low: float
    signal: int
    hour: int
    minute: int
    atr: float = 0.0


@dataclass(frozen=True)
class ScaleOutConfig:
    """Multi-contract scale-out laddering.

    An N-contract entry becomes N single-contract tranches; tranche i takes
    profit at ``tp_ladder[i]`` — one explicit tier per leg, so the gaps need
    not be uniform.

    ``tp_step_pct``/``trail_to_be`` are the legacy uniform-step inputs, kept so
    pre-ladder configs keep working. ``config_schema`` maps them onto
    ``tp_ladder``/``ratchet_mode`` at load time (``base_tp + i*step``, ratchet
    staying on breakeven); when a ScaleOutConfig is built directly without a
    ladder, ``effective_ladder()`` performs the same synthesis.
    """

    enabled: bool = False
    tp_ladder: tuple[float, ...] = ()

    ratchet_mode: Optional[str] = None

    tp_step_pct: float = 4.0
    trail_to_be: bool = True

    def effective_ladder(self, base_tp: float, n: int) -> tuple[float, ...]:
        """Per-leg TP tiers, synthesising from the legacy step if unset.

        Callers that build ScaleOutConfig by hand (tests, and any path not
        going through config_schema) get the legacy ``base_tp + i*step``
        ladder rather than an empty one.
        """
        if self.tp_ladder:
            return self.tp_ladder
        return tuple(base_tp + i * self.tp_step_pct for i in range(n))

    def effective_ratchet_mode(self) -> str:
        """Ratchet mode, resolved from whichever inputs were supplied.

        Explicit wins. Otherwise an explicit ladder implies ``last_tier`` (the
        new default), and a legacy-shaped config keeps its old behaviour —
        ``breakeven`` when ``trail_to_be`` else ``none`` — so a config written
        before the ladder existed never silently changes how stops move.
        Mirrors config_schema's resolution for callers that bypass it.
        """
        if self.ratchet_mode is not None:
            return self.ratchet_mode
        if self.tp_ladder:
            return "last_tier"
        return "breakeven" if self.trail_to_be else "none"

    def validated_ladder(self, base_tp: float, n: int) -> tuple[float, ...]:
        mode = self.effective_ratchet_mode()
        if mode not in RATCHET_MODES:
            raise ValueError(
                f"scale_out ratchet_mode must be one of {list(RATCHET_MODES)}, "
                f"got {mode!r}"
            )

        ladder = self.effective_ladder(base_tp, n)
        if len(ladder) != n:
            raise ValueError(
                f"scale_out tp_ladder has {len(ladder)} entries but {n} "
                f"contracts_per_trade — they must match (one TP tier per leg)"
            )
        if any(tier <= 0 for tier in ladder):
            raise ValueError(
                f"scale_out tp_ladder entries must be positive, got {list(ladder)}"
            )
        if any(b <= a for a, b in zip(ladder, ladder[1:])):
            raise ValueError(
                f"scale_out tp_ladder must be strictly increasing, got {list(ladder)}"
            )
        return ladder


@dataclass(frozen=True)
class ExitConfig:
    """Immutable exit-rule configuration."""

    profit_target_pct: float
    stop_loss_pct: float
    eod_close: bool
    opposite_signal: bool
    eod_cutoff_time: str = DEFAULT_EOD_CUTOFF
    zero_dte_safeguard: bool = True
    zero_dte_cutoff_time: str = DEFAULT_EOD_CUTOFF
    sl_overshoot_pct: float = 0.0
    fill_model: str = "instant"

    trailing_stop: bool = False
    trailing_activate_pct: float = 0.0
    trailing_gap_pct: float = 0.0

    half_spread_pct: float = 0.0

    use_stock_atr_trailing: bool = False
    atr_multiplier: float = 1.5
    scale_out: Optional["ScaleOutConfig"] = None
    min_hold_minutes: float = 0.0


def build_exit_config(config: dict) -> "ExitConfig":
    exits_cfg = config.get("exits", {})
    profit_target = exits_cfg["profit_target_pct"]
    stop_loss = exits_cfg["stop_loss_pct"]

    scale_out_dict = config.get("scale_out", {}) or {}
    scale_out_cfg = None
    if scale_out_dict.get("enabled", False):
        tp_step = float(scale_out_dict.get("tp_step_pct", 4.0))
        trail_to_be = bool(scale_out_dict.get("trail_to_be", True))
        n_contracts = int(config.get("position", {}).get("contracts_per_trade", 1))

        raw_ladder = scale_out_dict.get("tp_ladder")
        ratchet_mode = scale_out_dict.get("ratchet_mode")
        if raw_ladder is not None:
            from src.utils.config_schema import parse_tp_ladder

            ladder = parse_tp_ladder(raw_ladder)
            ratchet_mode = ratchet_mode or "last_tier"
        else:
            ladder = tuple(profit_target + i * tp_step for i in range(n_contracts))
            ratchet_mode = ratchet_mode or ("breakeven" if trail_to_be else "none")

        scale_out_cfg = ScaleOutConfig(
            enabled=True,
            tp_ladder=ladder,
            ratchet_mode=ratchet_mode,
            tp_step_pct=tp_step,
            trail_to_be=trail_to_be,
        )

        scale_out_cfg.validated_ladder(profit_target, n_contracts)

        if exits_cfg.get("trailing_stop", False):
            raise ValueError(
                "scale_out is enabled together with exits.trailing_stop, "
                "but trailing_stop replaces the fixed take-profit, so no "
                "leg would ever reach its tp_ladder tier. Disable one."
            )

    return ExitConfig(
        profit_target_pct=profit_target,
        stop_loss_pct=stop_loss,
        eod_close=exits_cfg.get("eod_close", True),
        opposite_signal=exits_cfg.get("opposite_signal", True),
        eod_cutoff_time=(
            exits_cfg.get("eod_cutoff_time")
            or config.get("backtest", {}).get("eod_cutoff_time")
            or DEFAULT_EOD_CUTOFF
        ),
        zero_dte_safeguard=exits_cfg.get("zero_dte_safeguard", True),
        zero_dte_cutoff_time=exits_cfg.get("zero_dte_cutoff_time", DEFAULT_EOD_CUTOFF),
        sl_overshoot_pct=config.get("costs", {}).get("slippage_sl_overshoot_pct", 0.0),
        half_spread_pct=config.get("costs", {}).get("slippage_pct_of_premium", 0.0),
        scale_out=scale_out_cfg,
        fill_model=config.get("backtest", {}).get("fill_model", "instant"),
        trailing_stop=exits_cfg.get("trailing_stop", False),
        trailing_activate_pct=exits_cfg.get("trailing_activate_pct", 0.0),
        trailing_gap_pct=exits_cfg.get("trailing_gap_pct", 0.0),
        min_hold_minutes=float(exits_cfg.get("min_hold_minutes") or 0.0),
    )


@dataclass(frozen=True)
class ExitResult:
    """Outcome of an exit check — reason + fill price."""

    reason: str
    fill_price: float
    fill_model: str = "instant"
    intrabar: bool = False

    already_spread_adjusted: bool = False

    stale_mark: bool = False


@lru_cache(maxsize=8)
def _parse_cutoff_time(cutoff_time: str) -> tuple[int, int]:
    """Parse and validate an HH:MM cutoff time string.

    Returns (hour, minute).  Raises ValueError for malformed or out-of-range input.
    """
    parts = cutoff_time.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid cutoff_time {cutoff_time!r}: expected HH:MM format")
    try:
        h, m = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(
            f"Invalid cutoff_time {cutoff_time!r}: hour and minute must be integers"
        )
    if not (0 <= h <= 23):
        raise ValueError(
            f"Invalid cutoff_time {cutoff_time!r}: hour must be 0-23, got {h}"
        )
    if not (0 <= m <= 59):
        raise ValueError(
            f"Invalid cutoff_time {cutoff_time!r}: minute must be 0-59, got {m}"
        )
    return h, m


def _is_eod(hour: int, minute: int, cutoff_time: str) -> bool:
    """Return True if (hour, minute) is at or after the HH:MM cutoff."""
    cutoff_h, cutoff_m = _parse_cutoff_time(cutoff_time)
    return hour > cutoff_h or (hour == cutoff_h and minute >= cutoff_m)


def in_min_hold(entry_time, now_ts, min_hold_minutes: float) -> bool:
    """True if ``now_ts`` is still within ``min_hold_minutes`` of ``entry_time``.

    tz-tolerant: if exactly one of the two timestamps is tz-aware, the naive
    one is localized to the aware one's zone before comparing (mirrors every
    other tz-mixed comparison in this module — stop_ratcheted_at, etc). Fails
    open (returns False, logs a warning) on a malformed/unparseable
    timestamp rather than raising into the engine's exit loop.
    """
    if min_hold_minutes <= 0 or entry_time is None:
        return False
    try:
        now = pd.Timestamp(now_ts)
        entry = pd.Timestamp(entry_time)
        if pd.isna(now) or pd.isna(entry):
            logger.warning(
                "in_min_hold: NaT entry_time=%r now_ts=%r — "
                "failing open (treating position as NOT in hold)",
                entry_time,
                now_ts,
            )
            return False
        if now.tzinfo is not None and entry.tzinfo is None:
            entry = entry.tz_localize(now.tz)
        elif now.tzinfo is None and entry.tzinfo is not None:
            now = now.tz_localize(entry.tz)
        return (now - entry).total_seconds() < min_hold_minutes * 60
    except Exception:
        logger.warning(
            "in_min_hold: could not compare entry_time=%r now_ts=%r — "
            "failing open (treating position as NOT in hold)",
            entry_time,
            now_ts,
        )
        return False


def at_least(price: float, level: float) -> bool:
    """``price >= level``, allowing for rounding in a computed level.

    100 * 1.1 is 110.00000000000001 in floating point, and a price of exactly
    110 has reached it.
    """
    return price >= level - 1e-9 * abs(level)


def at_most(price: float, level: float) -> bool:
    """``price <= level``, allowing for rounding in a computed level."""
    return price <= level + 1e-9 * abs(level)


def option_stop_level(pos: Position, stop_loss_pct: float, ts=None) -> float:
    """The option's stop, at ``ts`` when given and otherwise the latest one."""
    stop = pos.stop_price if ts is None else pos.stop_at(ts)
    if stop is not None:
        return stop
    return pos.entry_price * (1 - stop_loss_pct / 100.0)


def stock_atr_trailing_stop_level(
    stock_high_water: float, atr_multiplier: float, bar: BarContext
) -> float:
    """Underlying price threshold at which a stock ATR trailing stop fires.

    Use the bar range during ATR warm-up.
    """
    stock_atr = (
        bar.atr
        if (bar.atr is not None and bar.atr > 0)
        else max(bar.high - bar.low, 0.0)
    )
    return stock_high_water - (atr_multiplier * stock_atr)


def leg_profit_target(pos: Position, profit_target_pct: float) -> float:
    """Take-profit percent for ``pos``, preferring its own laddered tier.

    Options legs carry their tier on the Position because
    ``build_option_position`` takes no exit_config and so cannot bake it into
    ``limit_price`` the way the equities path does. Without this the shared
    ``exit_config.profit_target_pct`` was applied to every leg and the ladder
    had no effect at all in options mode.
    """
    tier = getattr(pos, "take_profit_pct", None)
    return profit_target_pct if tier is None else tier


def last_crossed_tier(
    ladder: tuple[float, ...],
    entry_price: float,
    observed_price: float,
    direction: int = 1,
) -> Optional[float]:
    """Price of the furthest profit tier reached, or None.

    ``direction`` is -1 only for a short equity position, whose tiers lie
    below the entry. Options are held long whatever their directional bias.
    """
    if entry_price <= 0:
        return None

    side = -1 if direction < 0 else 1
    crossed = [
        level
        for tier_pct in ladder
        if at_least(
            side * observed_price,
            side * (level := entry_price * (1 + side * tier_pct / 100.0)),
        )
    ]
    return side * max(side * level for level in crossed) if crossed else None


def mark_position(
    pos: Position, bar: BarContext, get_option_price: Optional[PriceFn] = None
) -> Optional[float]:
    """Update ``pos`` to its price at the end of ``bar``.

    Returns the option quote, or None for equities and for a missing quote. A
    missing quote keeps the last known price and flags it as stale.
    """
    if pos.trade_mode == "equities":
        pos.update_price(bar.close)
        return None

    iv = {"sigma": pos.entry_iv} if pos.entry_iv is not None else {}
    quote = get_option_price(
        pos.raw_symbol,
        bar.close,
        pos.strike,
        pos.option_type,
        dte_years(pos.expiry, bar.timestamp),
        bar.timestamp,
        **iv,
    )
    if quote is not None and not pd.isna(quote):
        pos.update_price(quote)
        pos.price_is_stale = False
    else:
        pos.price_is_stale = True
    return quote


def check_exit(
    pos: Position,
    bar: BarContext,
    config: ExitConfig,
    get_option_price: Optional[PriceFn] = None,
    bar_index: Optional[int] = None,
    tp_evaluable: bool = True,
) -> Optional[ExitResult]:
    """Return the exit this bar calls for, or None.

    The backtester passes ``bar_index``. Every option trade of the bar has then
    been tested through its high and low, so the mark alone triggers no stop or
    target: it may be a trade from before the minimum hold ended or a stop was
    raised.
    """
    _opt_price = mark_position(pos, bar, get_option_price)

    exit_price = pos.current_price

    _in_min_hold = (
        False
        if getattr(pos, "entry_time_is_approximate", False)
        else in_min_hold(
            getattr(pos, "entry_time", None), bar.timestamp, config.min_hold_minutes
        )
    )

    if not _in_min_hold and pos.trade_mode == "equities":
        long = pos.direction == 1
        adverse, favourable = (bar.low, bar.high) if long else (bar.high, bar.low)
        stop = pos.stop_at(bar.timestamp)
        limit = pos.limit_price

        def stop_hit(price):
            return stop is not None and (
                at_most(price, stop) if long else at_least(price, stop)
            )

        def target_hit(price):
            return limit is not None and (
                at_least(price, limit) if long else at_most(price, limit)
            )

        # The open is the first price of the bar, so a level it already
        # satisfies fills there, before either extreme. Between the extremes
        # the order is unknown and the stop is assumed to come first.
        reason = fill = None
        if stop_hit(bar.open):
            reason, fill = "stop_loss", bar.open
        elif tp_evaluable and target_hit(bar.open):
            reason, fill = "profit_target", bar.open
        elif stop_hit(adverse):
            reason, fill = "stop_loss", stop
        elif target_hit(bar.open):
            reason, fill = "profit_target", bar.open
        elif target_hit(favourable):
            reason, fill = "profit_target", limit
        if reason:
            return ExitResult(reason, fill, fill_model=config.fill_model)

    if pos.trade_mode == "options":
        if (
            not _in_min_hold
            and get_option_price is not None
            and pos.entry_price is not None
            and pos.entry_price != 0
        ):
            _dte = dte_years(pos.expiry, bar.timestamp)
            _leg_tp = leg_profit_target(pos, config.profit_target_pct)
            target_price = pos.entry_price * (1 + _leg_tp / 100.0)

            def bid_at(field):
                price = get_option_price(
                    pos.raw_symbol,
                    bar.close,
                    pos.strike,
                    pos.option_type,
                    _dte,
                    bar.timestamp,
                    field=field,
                )
                if price is None:
                    return None
                return price * (1 - config.half_spread_pct / 100.0)

            def target_at_open():
                """A target the opening bid already meets fills there, before
                the rest of the bar can reach a stop. ``tp_evaluable`` is False
                when "open" is a midpoint instead of an executable price."""
                if config.trailing_stop or not tp_evaluable:
                    return None
                bid = bid_at("open")
                if bid is None or not at_least(bid, target_price):
                    return None
                return ExitResult(
                    "profit_target", bid, fill_model=config.fill_model, intrabar=True
                )

            if config.use_stock_atr_trailing and pos.stock_high_water > 0:
                stock_trail_stop = stock_atr_trailing_stop_level(
                    pos.stock_high_water, config.atr_multiplier, bar
                )

                if bar.low <= stock_trail_stop:
                    if (gapped := target_at_open()) is not None:
                        return gapped
                    fill_opt = get_option_price(
                        pos.raw_symbol,
                        bar.close,
                        pos.strike,
                        pos.option_type,
                        _dte,
                        bar.timestamp,
                        field="close",
                    )
                    if fill_opt is None or pd.isna(fill_opt) or fill_opt <= 0:
                        fill_opt = pos.current_price

                    if config.sl_overshoot_pct > 0:
                        fill_opt = fill_opt * (1 - config.sl_overshoot_pct / 100.0)
                        fill_opt = max(fill_opt, 0.01)

                    return ExitResult(
                        "stock_atr_trailing_stop",
                        fill_opt,
                        fill_model=config.fill_model,
                        intrabar=True,
                    )

                if bar.high > pos.stock_high_water:
                    object.__setattr__(pos, "stock_high_water", bar.high)

            trigger_price = option_stop_level(pos, config.stop_loss_pct, bar.timestamp)

            bid_at_low = bid_at("low")
            if bid_at_low is not None and at_most(bid_at_low, trigger_price):
                if (gapped := target_at_open()) is not None:
                    return gapped

                bid_at_open = bid_at("open")
                gap_through = bid_at_open is not None and at_most(
                    bid_at_open, trigger_price
                )
                fill = bid_at_open if gap_through else trigger_price

                if config.sl_overshoot_pct > 0:
                    fill = fill * (1 - config.sl_overshoot_pct / 100.0)
                    fill = max(fill, 0.01)

                return ExitResult(
                    "stop_loss",
                    fill,
                    fill_model=config.fill_model,
                    intrabar=True,
                    already_spread_adjusted=True,
                )

            if not config.trailing_stop:
                bid_at_high = bid_at("high")
                if bid_at_high is not None and at_least(bid_at_high, target_price):
                    bid_at_open = bid_at("open")
                    gap_through = bid_at_open is not None and at_least(
                        bid_at_open, target_price
                    )
                    return ExitResult(
                        "profit_target",
                        bid_at_open if gap_through else target_price,
                        fill_model=config.fill_model,
                        intrabar=True,
                    )

        _tp_for_fallback = (
            99999.0
            if config.trailing_stop
            else leg_profit_target(pos, config.profit_target_pct)
        )
        _opp_for_fallback = False if _in_min_hold else config.opposite_signal
        reason = check_option_exit(
            pos,
            bar.signal,
            pd.Timestamp(bar.timestamp),
            _tp_for_fallback,
            config.stop_loss_pct,
            config.eod_close,
            _opp_for_fallback,
            eod_cutoff_time=config.eod_cutoff_time,
            zero_dte_safeguard=config.zero_dte_safeguard,
            zero_dte_cutoff_time=config.zero_dte_cutoff_time,
            is_entry_bar=_in_min_hold or bar_index is not None,
            tp_evaluable=tp_evaluable,
            half_spread_pct=config.half_spread_pct,
        )
        if reason:
            fill = exit_price
            if (
                reason == "profit_target"
                and pos.trade_mode == "options"
                and config.half_spread_pct
            ):
                fill = exit_price * (1 - config.half_spread_pct / 100.0)
            _stale = bool(pos.price_is_stale)
            if _stale:
                logger.warning(
                    "%s exit for %s decided on a stale mark (last known price "
                    "%s at %s) — fill is the last known print, not a current one",
                    reason,
                    pos.raw_symbol,
                    exit_price,
                    bar.timestamp,
                )
            return ExitResult(
                reason, fill, fill_model=config.fill_model, stale_mark=_stale
            )

        if _opt_price is None or pd.isna(_opt_price):
            return None

    if pos.trade_mode == "equities":
        if (
            config.opposite_signal
            and not _in_min_hold
            and bar.signal != 0
            and bar.signal != pos.direction
        ):
            return ExitResult(
                "opposite_signal", exit_price, fill_model=config.fill_model
            )
        if config.eod_close and _is_eod(bar.hour, bar.minute, config.eod_cutoff_time):
            return ExitResult("eod_close", exit_price, fill_model=config.fill_model)

    return None


def equity_exit_prices(
    fill_price: float, direction: int, exit_config: ExitConfig,
) -> tuple[float, float]:
    """Return the initial stop and target for a modeled or confirmed fill."""
    sl_pct = exit_config.stop_loss_pct / 100.0
    tp_pct = exit_config.profit_target_pct / 100.0
    if direction == 1:
        return fill_price * (1 - sl_pct), fill_price * (1 + tp_pct)
    return fill_price * (1 + sl_pct), fill_price * (1 - tp_pct)


def build_entry(
    signal: int,
    bar: BarContext,
    contracts: float,
    trade_mode: str,
    config: dict,
    exit_config: ExitConfig,
    get_option_price: Optional[PriceFn] = None,
) -> Optional[Position]:
    """Build a Position for a new entry, or None if signal is zero.

    Parameters
    ----------
    trade_mode : "equities" or "options" (never "both" — caller dispatches)
    """
    if signal == 0:
        return None

    if trade_mode == "equities":
        fill_price = bar.open
        stop_px, limit_px = equity_exit_prices(fill_price, signal, exit_config)

        return Position(
            direction=signal,
            entry_price=fill_price,
            entry_time=bar.timestamp,
            contracts=contracts,
            trade_mode="equities",
            stop_price=stop_px,
            limit_price=limit_px,
        )

    if trade_mode == "options":
        ts = bar.timestamp

        target_dte = config.get("options", {}).get("target_dte", -1)
        if target_dte == 0:
            cutoff_h, cutoff_m = _parse_cutoff_time(exit_config.zero_dte_cutoff_time)
            cutoff_minutes = cutoff_h * 60 + cutoff_m
            entry_minutes = bar.hour * 60 + bar.minute
            buffer = config.get("options", {}).get("dte_buffer_minutes", 60)
            if entry_minutes >= cutoff_minutes - buffer:
                logger.info(
                    "build_entry: 0-DTE guard — entry at %02d:%02d is within %d min "
                    "of EOD cutoff %02d:%02d, skipping",
                    bar.hour,
                    bar.minute,
                    buffer,
                    cutoff_h,
                    cutoff_m,
                )
                return None

        def _price_adapter(sym, und, k, ot, dte):

            return get_option_price(sym, und, k, ot, dte, ts, field="open")

        return build_option_position(
            signal,
            bar.close,
            pd.Timestamp(ts),
            contracts,
            config,
            get_price_fn=_price_adapter,
        )

    return None


def build_tranche_entries(
    signal: int,
    bar: BarContext,
    total_contracts: float,
    trade_mode: str,
    config: dict,
    exit_config: ExitConfig,
    get_option_price: Optional[PriceFn] = None,
) -> list[Position]:
    """Split an N-contract entry into N single-contract tranches.

    Tranche i takes profit at ``tp_ladder[i]`` — its own explicit tier — so the
    ladder scales out progressively rather than closing the whole position at
    one target, and the gaps between tiers need not be uniform.

    Tranche 0 carries ``trail_to_be`` under the legacy breakeven ratchet: when
    it fills at its target, the engine ratchets its siblings' stops to entry.

    Returns a single standard position (in a list) when scale-out is disabled
    or the size is below two contracts, so every existing caller is unaffected.
    """
    scale_out = exit_config.scale_out
    if not scale_out or not scale_out.enabled or total_contracts < 2:
        pos = build_entry(
            signal,
            bar,
            total_contracts,
            trade_mode,
            config,
            exit_config,
            get_option_price,
        )
        return [pos] if pos else []

    tranches: list[Position] = []
    n = int(total_contracts)
    ladder = scale_out.effective_ladder(exit_config.profit_target_pct, n)
    _ratchet_mode = scale_out.effective_ratchet_mode()

    if len(ladder) != n:
        raise ValueError(
            f"scale_out tp_ladder has {len(ladder)} tiers but the entry is "
            f"{n} contracts — one tier per leg is required"
        )

    for i in range(n):
        leg_exit_config = replace(
            exit_config,
            profit_target_pct=ladder[i],
            scale_out=None,
        )
        pos = build_entry(
            signal, bar, 1.0, trade_mode, config, leg_exit_config, get_option_price
        )
        if pos:
            pos.leg_id = f"leg_{i}"
            pos.trail_to_be = i == 0 and _ratchet_mode == "breakeven"

            pos.take_profit_pct = ladder[i]
            tranches.append(pos)

    return tranches
