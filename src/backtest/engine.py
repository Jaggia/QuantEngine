import logging
import os
from dataclasses import replace
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest.portfolio import Portfolio
from src.backtest.trade_logic import (
    BarContext,
    ExitResult,
    _is_eod,
    _parse_cutoff_time,
    at_least,
    at_most,
    build_entry,
    build_exit_config,
    build_tranche_entries,
    check_exit,
    in_min_hold,
    last_crossed_tier,
    leg_profit_target,
    mark_position,
    option_stop_level,
)
from src.constants import DEFAULT_EOD_CUTOFF
from src.data.aggregator import OPEN_IS_LATE
from src.data.databento_loader import DatabentoOptionsLoader
from src.signals.strategy import SignalStrategy, create_strategy
from src.utils.time_utils import get_market_hours_window

logger = logging.getLogger(__name__)


def _align_ts(ts: pd.Timestamp, index_tz) -> pd.Timestamp:
    """Align a timestamp's timezone to match the data index."""
    if ts.tz is None and index_tz is not None:
        return ts.tz_localize(index_tz)
    if ts.tz is not None and index_tz is not None:
        return ts.tz_convert(index_tz)
    return ts


SKIP_RATE_REPORT_THRESHOLD_PCT = 5.0


MAX_EXIT_MARK_STALENESS_MIN = 30


EARLY_CLOSE_FORCE_CLOSE_LEAD_MIN = 20


# Minutes of 1-minute option bars examined for each input bar.
_SCAN_WINDOW = pd.Timedelta(minutes=5)


def _pending_entry_fill_price(hint, bar_open, bar_high, bar_low, signal):
    """Causal next-bar fill price for a pending entry, or None for no fill.

    Without a hint the entry is market-on-open: fill at the open. With a
    hint the entry is a limit at the hint: a marketable limit fills at the
    open (never worse than the limit), an unmarketable one fills at the
    limit only if the bar traded through it, otherwise it expires unfilled.
    Comparisons allow for rounding in a computed hint, as stops and targets do.
    Every input is the bar's open or its traded range — nothing decides an
    open-price fill from the bar's later extreme."""
    if hint is None or (isinstance(hint, float) and np.isnan(hint)):
        return bar_open
    long_entry = signal >= 0
    marketable = at_most(bar_open, hint) if long_entry else at_least(bar_open, hint)
    if marketable:
        return bar_open
    reached = at_most(bar_low, hint) if long_entry else at_least(bar_high, hint)
    return hint if reached else None


def _bar_after_touch(bar, fill_price, signal):
    """The part of an entry bar known to follow an intrabar limit fill.

    A limit touched inside the bar fills at an unknown minute. The adverse
    extreme can only be reached by trading through the limit, so it follows
    the fill; the favourable extreme and the open may precede it. Only the
    close is known to come after, so it bounds the favourable side: an exit
    must not use a price printed before the position existed."""
    if signal >= 0:
        return replace(bar, open=fill_price, high=max(fill_price, bar.close))
    return replace(bar, open=fill_price, low=min(fill_price, bar.close))


def _market_time_bars(frame, trade_mode):
    """Check the frame's bars and return it on a New York index.

    Session, cutoff and expiry rules read the clock straight from the index.
    """
    index = frame.index
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.tz is None
        or index.hasnans
        or not index.is_monotonic_increasing
        or not index.is_unique
    ):
        raise ValueError("Expected sorted, unique, timezone-aware bar timestamps")
    prices = frame[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all():
        raise ValueError("Bar prices must be finite")
    spacings = index.to_series().diff().dropna()
    # The option scan reads five minutes from each bar's start, so shorter
    # bars would see quotes from later bars.
    if trade_mode == "options" and (spacings < _SCAN_WINDOW).any():
        raise ValueError(
            f"Options mode needs five-minute bars, got a spacing of {spacings.min()}"
        )
    # The last bar of a session must start late enough to reach the end-of-day
    # cutoff. Use the usual spacing: a wider one here and there is a missing
    # bar, and a single spacing cannot tell the two apart.
    if len(spacings) > 1 and (usual := spacings.mode().iloc[0]) > _SCAN_WINDOW:
        raise ValueError(
            f"Bars longer than five minutes are not supported, got a usual spacing of {usual}"
        )
    if str(index.tz) != "America/New_York":
        frame = frame.tz_convert("America/New_York")
    return frame


class BacktestEngine:
    """Main backtesting loop supporting equities or options."""

    def __init__(
        self,
        config: dict,
        equity_data: pd.DataFrame,
        initial_cash: float = None,
        trade_start=None,
        oos_start=None,
        strategy: SignalStrategy = None,
        options_loader=None,
        *,
        entry_filter=None,
        regime_provider=None,
        exit_rule=None,
        intrabar_rule=None,
    ):
        from src.utils.config_utils import validate_config

        validate_config(config)

        self.config = config
        self.trade_mode = config["strategy"]["trade_mode"]
        if self.trade_mode not in ("equities", "options"):
            raise ValueError(
                f"trade_mode must be 'equities' or 'options', got {self.trade_mode!r}. "
                "'both' mode has been removed — run two separate backtests instead."
            )
        if initial_cash is None:
            initial_cash = config.get("strategy", {}).get("initial_capital", 10_000.0)
        self.portfolio = Portfolio(initial_cash=initial_cash, config=config)

        self._strategy = strategy if strategy is not None else create_strategy(config)

        equity_data = _market_time_bars(equity_data, self.trade_mode)
        self.data = _market_time_bars(
            self._strategy.compute_indicators(equity_data, config), self.trade_mode
        )
        self.data["signal"] = self._strategy.generate_signals(self.data, config)
        invalid = self.data.signal[~self.data.signal.isin([-1, 0, 1])]
        if not invalid.empty:
            raise ValueError(
                "generate_signals() must return -1, 0 or 1 for every row of the frame; "
                f"got {invalid.unique()[:5].tolist()} in {len(invalid)} of "
                f"{len(self.data)} rows, first at {invalid.index[0]}"
            )

        self._exit_rule = exit_rule or check_exit
        self._intrabar_rule = intrabar_rule
        settings = config.get("backtest", {})
        self._vol_gate_enabled = entry_filter is not None or settings.get(
            "vol_gate_enabled", False
        )
        if entry_filter is not None:
            allowed = entry_filter(self.data.copy())
            if (
                not isinstance(allowed, pd.Series)
                or not allowed.index.equals(self.data.index)
                or not pd.api.types.is_bool_dtype(allowed)
                or allowed.isna().any()
            ):
                raise ValueError(
                    "entry_filter must return an aligned boolean Series without missing values"
                )
            self.data["vol_allowed"] = allowed.astype(bool)
        elif self._vol_gate_enabled:
            from src.backtest.dynamic_sizing import filter_volatility

            self.data = filter_volatility(self.data, settings)

        self.entry_attempts = 0
        self.entries_skipped_no_price = 0
        self.option_hints_untimed = 0
        # Entries due at the open of a bar whose first minute is missing.
        self.entries_skipped_late_open = 0
        # Exits booked early because the session had no bar at its cutoff.
        self.eod_closes_missing_bar = 0
        self.entries_skipped_entry_guard = 0
        self.entry_attempt_records: list[dict] = []
        self.pending_entries_expired_on_gap = 0
        self.skipped_entry_timestamps: list = []

        self.stale_mark_exits = 0
        self.stale_mark_exits_deferred = 0

        self.expiry_intrinsic_settlements = 0
        self._max_exit_mark_staleness = pd.Timedelta(
            minutes=config.get("data", {}).get(
                "max_exit_mark_staleness_minutes", MAX_EXIT_MARK_STALENESS_MIN
            )
        )

        self._max_pending_gap = pd.Timedelta(
            minutes=config.get("backtest", {}).get("max_pending_entry_gap_minutes", 30)
        )

        self._exits_cfg = config["exits"]
        self._pos_cfg = config.get("position", {})
        self._sizing_mode = self._pos_cfg.get("sizing_mode", "fixed")
        self._sizing_pct = None
        if self._sizing_mode == "equity_pct":
            pct = self._pos_cfg.get("sizing_pct")
            if pct is None or not 0 < pct <= 100:
                raise ValueError("Specify sizing_pct in (0,100]")
            self._sizing_pct = pct / 100.0
        self._fixed_contracts = self._pos_cfg.get("contracts_per_trade", 1)
        self._sizing_regimes = None
        self.sizing_records: list[dict] = []
        if self._sizing_mode == "vol_regime":
            from src.backtest.dynamic_sizing import compute_sizing_regimes
            from src.utils.config_schema import PositionSection

            if self.trade_mode != "options":
                raise ValueError("vol_regime sizing requires options trade mode")
            if (config.get("scale_out") or {}).get("enabled", False):
                raise ValueError("vol_regime sizing does not support scale_out")
            position = PositionSection.model_validate(self._pos_cfg)
            if position.vol_regime is None:
                raise ValueError("vol_regime requires explicit settings")
            self._vol_sizing = position.vol_regime
            provider = regime_provider or compute_sizing_regimes
            self._sizing_regimes = provider(self.data.copy(), self._vol_sizing)
            if (
                not isinstance(self._sizing_regimes, pd.Series)
                or not self._sizing_regimes.index.equals(self.data.index)
                or not self._sizing_regimes.dropna().isin(["LOW", "MID", "HIGH"]).all()
            ):
                raise ValueError(
                    "Expected aligned sizing states LOW, MID, HIGH or missing"
                )
        self._profit_target = self._exits_cfg["profit_target_pct"]
        self._stop_loss = self._exits_cfg["stop_loss_pct"]
        self._eod_close = self._exits_cfg.get("eod_close", True)
        self._opposite_signal = self._exits_cfg.get("opposite_signal", True)

        self._eod_cutoff_time = (
            config.get("exits", {}).get("eod_cutoff_time")
            or config.get("backtest", {}).get("eod_cutoff_time")
            or DEFAULT_EOD_CUTOFF
        )

        self.trade_start = (
            pd.Timestamp(trade_start) if trade_start is not None else None
        )

        self.oos_start = pd.Timestamp(oos_start) if oos_start is not None else None

        self.oos_start_idx: int = 0

        self._exit_config = build_exit_config(config)
        self._reject_unreachable_cutoffs()

        self._price_fn = lambda sym, und, k, ot, dte, bt, **kw: self._get_option_price(
            und, k, dte, ot, sym, bt, **kw
        )

        self._options_loader = None
        self._options_loader_type: Optional[str] = None

        if options_loader is not None:
            self._options_loader = options_loader
            self._options_loader_type = "injected"

        self._option_bar_cache: dict = {}
        self._option_cache_date = None

    @property
    def options_loader(self):
        if self._options_loader is None and self.trade_mode == "options":
            from src.data import resolve_underlying

            underlying = resolve_underlying(self.config)
            data_source = self.config.get("data", {}).get(
                "options_loader_source",
                self.config.get("data", {}).get("data_source", "thetadata"),
            )

            _opts = self.config.get("options", {})
            _session_rule = _opts.get("expiry_rule") == "trading_sessions"
            _tenor = _opts.get("target_dte", 0)
            if data_source == "thetadata_multidte":
                if not _session_rule:
                    raise ValueError(
                        "options_loader_source=thetadata_multidte requires "
                        "options.expiry_rule: trading_sessions"
                    )
                if _tenor < 1:
                    raise ValueError(
                        f"options_loader_source=thetadata_multidte requires target_dte >= 1, got {_tenor}"
                    )
                md_dir = self.config.get("data", {}).get("thetadata_multidte_dir")
                if not md_dir:
                    raise ValueError(
                        "options_loader_source=thetadata_multidte requires data.thetadata_multidte_dir"
                    )
                logger.info(
                    "Using multi-DTE options loader (cache_dir=%s, tenor=%d sessions)",
                    md_dir,
                    _tenor,
                )
                from src.data.multidte_loader import MultiDteOptionsLoader

                self._options_loader = MultiDteOptionsLoader(
                    cache_dir=md_dir,
                    target_dte_sessions=_tenor,
                    underlying=underlying,
                )
                self._options_loader_type = "thetadata_multidte"
            elif _session_rule and _tenor >= 1:
                raise ValueError(
                    "options.expiry_rule: trading_sessions with target_dte >= 1 must use "
                    "options_loader_source: thetadata_multidte"
                )
            elif _tenor >= 1 and data_source in ("thetadata", "nbbo_quotes"):
                raise ValueError(
                    f"options.target_dte={_tenor} cannot be priced from the 0-DTE "
                    f"'{data_source}' cache."
                    " Use options.expiry_rule: trading_sessions with "
                    "options_loader_source: thetadata_multidte."
                )
            elif data_source == "thetadata":
                opts_dir = self.config.get("data", {}).get(
                    "thetadata_options_dir", f"data/ThetaData/options/{underlying}/1min"
                )
                logger.info("Using ThetaData options loader (cache_dir=%s)", opts_dir)
                from src.data.thetadata_loader import ThetaDataOptionsLoader

                self._options_loader = ThetaDataOptionsLoader(
                    cache_dir=opts_dir, underlying=underlying
                )
                self._options_loader_type = "thetadata"
            elif data_source == "nbbo_quotes":
                quotes_dir = self.config.get("data", {}).get(
                    "nbbo_quotes_dir", "data/ThetaData/quotes"
                )
                logger.info(
                    "Using NBBO quote options loader (cache_dir=%s)", quotes_dir
                )
                from src.data.nbbo_quote_loader import NBBOQuoteOptionsLoader

                self._options_loader = NBBOQuoteOptionsLoader(
                    cache_dir=quotes_dir, underlying=underlying
                )
                self._options_loader_type = "nbbo_quotes"
            elif data_source == "databento":
                allow = self.config.get("data", {}).get("allow_download") is True
                api_key = os.getenv("DATABENTO_API_KEY") if allow else None
                if allow and not api_key:
                    raise ValueError(
                        "Databento API key requested but not set. "
                        "Set DATABENTO_API_KEY or switch to ThetaData."
                    )
                logger.info("Using Databento options loader (legacy)")
                opts_dir = self.config.get("data", {}).get(
                    "options_dir", f"data/options/{underlying}/1min"
                )
                self._options_loader = DatabentoOptionsLoader(
                    api_key=api_key,
                    cache_dir=opts_dir,
                    underlying=underlying,
                    allow_download=allow,
                )
                self._options_loader_type = "databento"
            else:
                raise ValueError(f"Unknown options_loader_source: {data_source}")
        return self._options_loader

    def _get_option_price(
        self,
        underlying_price: float,
        strike: float,
        dte_years: float,
        option_type: str,
        raw_symbol: Optional[str],
        bar_time: datetime,
        sigma: Optional[float] = None,
        field: str = "close",
        allow_lookback: bool = True,
        exact_timestamp: bool = False,
    ) -> float:
        """Get option price from Databento market data.

        Backtests must use observed option prices only. Missing or unusable
        market data is a hard failure rather than a model-based fallback.

        Parameters
        ----------
        field : str
            "close" — close of the most recent 1-min bar at bar_time (default).
            "low"   — min(low) across 1-min bars in the 5-min window [T, T+4].
            "high"  — max(high) across 1-min bars in the 5-min window [T, T+4].
        """
        if not raw_symbol:
            raise RuntimeError(
                f"Option price unavailable: no raw_symbol for strike={strike}, type={option_type}"
            )
        if not self.options_loader:
            raise RuntimeError(
                f"Option price unavailable: no options loader for {raw_symbol}"
            )

        day_start, day_end = get_market_hours_window(bar_time)
        logger.debug("Fetching %s | window: %s → %s", raw_symbol, day_start, day_end)

        cache_key = (raw_symbol, day_start.date())
        current_date = day_start.date()
        if current_date != self._option_cache_date:
            self._option_bar_cache.clear()
            self._option_cache_date = current_date
        if cache_key in self._option_bar_cache:
            df = self._option_bar_cache[cache_key]
        else:
            df = self._load_option_bars(
                raw_symbol, start=day_start, end=day_end
            )
            if df.empty:
                return None
            self._option_bar_cache[cache_key] = df

        bar_ts = pd.Timestamp(bar_time)

        if field in ("high", "low", "open"):
            window_end = bar_ts if exact_timestamp else bar_ts + pd.Timedelta(minutes=4)
            window = df.loc[(df.index >= bar_ts) & (df.index <= window_end)]
            if window.empty:
                if field in ("high", "low") or not allow_lookback:
                    return None

                idx = df.index.searchsorted(bar_ts, side="right") - 1
                if idx < 0:
                    return None
                found_ts = df.index[idx]
                max_stale_min = self.config.get("data", {}).get(
                    "max_option_staleness_minutes", 5
                )
                age = bar_ts - found_ts
                if age > pd.Timedelta(minutes=max_stale_min):
                    logger.warning(
                        "Stale option price for %s: no %s print in [%s, %s] and "
                        "the last print (%s) is %s old (threshold=%d min) — "
                        "returning None",
                        raw_symbol,
                        field,
                        bar_ts,
                        window_end,
                        found_ts,
                        age,
                        max_stale_min,
                    )
                    return None
                price = float(df.iloc[idx]["close"])

            else:
                if field == "low":
                    price = float(window[field].min())
                elif field == "high":
                    price = float(window[field].max())
                else:
                    price = float(window["open"].iloc[0])
            logger.debug(
                "Option %s=%.4f over [%s, %s] for %s",
                field,
                price,
                bar_ts,
                window_end,
                raw_symbol,
            )
            return price

        window_end = bar_ts + pd.Timedelta(minutes=5)
        last_known_idx = df.index.searchsorted(window_end, side="left") - 1
        if last_known_idx < 0:
            last_known_idx = df.index.searchsorted(bar_ts, side="right") - 1
            if last_known_idx < 0:
                return None

        found_ts = df.index[last_known_idx]

        staleness = window_end - found_ts

        max_stale_min = self.config.get("data", {}).get(
            "max_option_staleness_minutes", 5
        )
        if staleness > pd.Timedelta(minutes=max_stale_min):
            logger.warning(
                "Stale option price for %s: source bar %s is %s behind requested %s "
                "(threshold=%d min) — skipping mark-to-market",
                raw_symbol,
                found_ts,
                staleness,
                bar_ts,
                max_stale_min,
            )
            return None

        price = df.iloc[last_known_idx][field]
        logger.debug("Market price=%.4f at %s (source bar %s)", price, bar_ts, found_ts)
        return price

    def _compute_shares(self, price: float, signal_time=None) -> float:
        """Calculate number of contracts or shares based on sizing_mode.

        Returns float for equities (fractional shares) and int for options.
        """
        if self._sizing_mode == "vol_regime":
            state = self._sizing_regimes.get(signal_time)
            cfg = self._vol_sizing
            allocations = {
                "LOW": cfg.low_contracts,
                "MID": cfg.mid_contracts,
                "HIGH": cfg.high_contracts,
            }
            fallback = state not in allocations
            requested = self._fixed_contracts if fallback else allocations[state]
            contracts = int(np.clip(requested, cfg.min_contracts, cfg.max_contracts))
            if fallback:
                logger.warning(
                    "Volatility sizing fallback at %s: contracts=%d",
                    signal_time,
                    contracts,
                )
            self.sizing_records.append(
                dict(
                    signal_time=signal_time,
                    regime=state,
                    fallback=fallback,
                    contracts=contracts,
                )
            )
            return contracts

        if self._sizing_mode == "equity_pct":
            if self.trade_mode == "options":
                raise ValueError(
                    "equity_pct sizing mode cannot be used with options trade mode"
                )
            if price <= 0:
                logger.warning("Cannot size position: price is %s", price)
                return 0
            equity = self.portfolio.get_equity()
            return max(
                0.0,
                min(
                    equity * self._sizing_pct / price,
                    self.portfolio.affordable_shares(equity, price),
                ),
            )

        val = self._fixed_contracts
        if self.trade_mode == "options":
            return int(val)
        return float(val)

    def _reject_unreachable_cutoffs(self) -> None:
        """Refuse settings the bars make unreachable.

        A cutoff after the last bar's start would never trigger; one at or
        before the first bar an entry can fill on, or a pending-entry gap
        shorter than a bar, would block every entry.
        """
        index = self.data.index
        if index.empty:
            return
        # Partial sessions are valid input, so assume a full 09:30-16:00 one
        # unless the data itself runs earlier or later.
        spacings = index.to_series().diff().dropna()
        length = min([_SCAN_WINDOW, *spacings.mode()[:1]])
        bar_minutes = int(length.total_seconds() // 60)
        clock = index.hour * 60 + index.minute
        last = max(16 * 60 - bar_minutes, int(clock.max()))
        # A signal fills on the next bar of the same session, never the first.
        first_fill = min(9 * 60 + 30, int(clock.min())) + bar_minutes

        if not spacings.empty and self._max_pending_gap < length:
            raise ValueError(
                f"backtest.max_pending_entry_gap_minutes "
                f"{int(self._max_pending_gap.total_seconds() // 60)} is shorter than "
                f"the {bar_minutes}-minute bars, so no entry could ever fill; use "
                f"{bar_minutes} or more"
            )

        def hhmm(minutes):
            return f"{minutes // 60:02d}:{minutes % 60:02d}"

        exits = self._exit_config
        if exits.eod_close:
            hour, minute = _parse_cutoff_time(exits.eod_cutoff_time)
            if hour * 60 + minute <= first_fill:
                raise ValueError(
                    f"eod_cutoff_time {exits.eod_cutoff_time} is at or before the "
                    f"first bar an entry can fill on ({hhmm(first_fill)}), so no "
                    f"trade could open; use a later time or set exits.eod_close: false"
                )
        options = self.config.get("options") or {}
        if self.trade_mode == "options" and options.get("target_dte") == 0:
            # build_entry skips 0-DTE entries from cutoff - buffer onwards.
            hour, minute = _parse_cutoff_time(exits.zero_dte_cutoff_time)
            buffer = options.get("dte_buffer_minutes", 60)
            if hour * 60 + minute - buffer <= first_fill:
                raise ValueError(
                    f"zero_dte_cutoff_time {exits.zero_dte_cutoff_time} minus "
                    f"options.dte_buffer_minutes {buffer} leaves no time for a 0-DTE "
                    f"entry (the first can fill at {hhmm(first_fill)}); move the "
                    f"cutoff later than {hhmm(first_fill + buffer)} or lower the buffer"
                )

        self._reject_unusable_entry_window(first_fill - bar_minutes, last, bar_minutes)

        cutoffs = {}
        if exits.eod_close:
            cutoffs["eod_cutoff_time"] = exits.eod_cutoff_time
        if self.trade_mode == "options" and exits.zero_dte_safeguard:
            cutoffs["zero_dte_cutoff_time"] = exits.zero_dte_cutoff_time
        for name, value in cutoffs.items():
            hour, minute = _parse_cutoff_time(value)
            if hour * 60 + minute > last:
                raise ValueError(
                    f"{name} {value} is after the last bar's start and would never "
                    f"trigger; use {hhmm(last)} or earlier"
                )

    def _reject_unusable_entry_window(self, first: int, last: int, step: int) -> None:
        """Refuse an entry window in which no signal could lead to a fill.

        ``first`` and ``last`` are the session's first and last bar starts and
        ``step`` the bar length, all in minutes of the day.
        """
        window = self.config.get("backtest") or {}
        start, end = window.get("entry_start_time"), window.get("entry_end_time")

        def minutes(text):
            hour, minute = _parse_cutoff_time(text)
            return hour * 60 + minute

        exits = self._exit_config
        # The latest bar an entry may fill on: before any forced close.
        latest_fill = last
        if exits.eod_close:
            latest_fill = min(latest_fill, minutes(exits.eod_cutoff_time) - 1)
        options = self.config.get("options") or {}
        if self.trade_mode == "options" and options.get("target_dte") == 0:
            buffer = options.get("dte_buffer_minutes", 60)
            latest_fill = min(
                latest_fill, minutes(exits.zero_dte_cutoff_time) - buffer - 1
            )
        bars_waited = max(0, -((first - minutes(start)) // step)) if start else 0
        signal = first + bars_waited * step
        if signal + step > latest_fill or (end and signal > minutes(end)):
            raise ValueError(
                f"backtest.entry_start_time {start} and entry_end_time {end} leave "
                "no bar whose signal could be filled before the session's cutoffs; "
                "widen the window"
            )

    def _load_option_bars(self, symbol, start, end) -> pd.DataFrame:
        """Traded bars in time order, as every lookup below requires.

        A row with a missing price is a minute without a trade, not a print.
        """
        bars = self.options_loader.load_option_bars(symbol, start=start, end=end)
        if bars.empty:
            return bars
        prices = [c for c in ("open", "high", "low", "close") if c in bars.columns]
        if bars[prices].isna().any(axis=None):
            bars = bars.dropna(subset=prices)
        if not bars.index.is_monotonic_increasing:
            bars = bars.sort_index(kind="stable")
        return bars

    def _early_close_exit_configs(self, index: pd.DatetimeIndex) -> dict:
        if len(index) == 0:
            return {}
        from dataclasses import replace

        from src.utils.market_calendar import _session_frame

        days = pd.DatetimeIndex(index.normalize().unique())
        sessions = _session_frame(days)
        if sessions is None or sessions.empty:
            return {}
        base = self._exit_config
        out = {}
        for day, close in sessions["close"].items():
            if (close.hour, close.minute) >= (16, 0):
                continue
            fc = (
                close - pd.Timedelta(minutes=EARLY_CLOSE_FORCE_CLOSE_LEAD_MIN)
            ).strftime("%H:%M")
            out[day] = replace(
                base,
                eod_cutoff_time=min(base.eod_cutoff_time, fc, key=_parse_cutoff_time),
                zero_dte_cutoff_time=min(
                    base.zero_dte_cutoff_time, fc, key=_parse_cutoff_time
                ),
            )
            logger.info(
                "Early close %s (%s ET): EOD/0-DTE cutoff pulled to %s",
                day,
                close.strftime("%H:%M"),
                fc,
            )
        return out

    def _last_print(self, pos, bar_ts: pd.Timestamp):
        """Most recent 1-min print (close, timestamp) at or before the end of
        the 5-min bar starting at ``bar_ts``, from that session's bars.

        Returns (None, None) when the contract has no print that session.
        """
        if pos.raw_symbol is None or self.options_loader is None:
            return None, None
        day_start, day_end = get_market_hours_window(bar_ts)
        cache_key = (pos.raw_symbol, day_start.date())
        if day_start.date() != self._option_cache_date:
            self._option_bar_cache.clear()
            self._option_cache_date = day_start.date()
        df = self._option_bar_cache.get(cache_key)
        if df is None:
            df = self._load_option_bars(
                pos.raw_symbol, start=day_start, end=day_end
            )
            if df.empty:
                return None, None
            self._option_bar_cache[cache_key] = df
        idx = df.index.searchsorted(bar_ts + pd.Timedelta(minutes=4), side="right") - 1
        if idx < 0:
            return None, None
        return float(df.iloc[idx]["close"]), df.index[idx]

    @staticmethod
    def _fills_at_mark(pos, result, exit_config) -> bool:
        """True when an exit is priced off the mark, whichever rule made it.

        A custom rule may instead supply a price of its own.
        """
        marks = (
            pos.current_price,
            pos.current_price * (1 - exit_config.half_spread_pct / 100.0),
        )
        return any(np.isclose(result.fill_price, m, rtol=1e-9, atol=0) for m in marks)

    def _close_all_at_last_price(self, last_ts, reason: str) -> int:
        """Close every open position at its last price up to the bar ``last_ts``.

        Returns how many were booked on an option mark over the age limit.
        """
        is_options = self.trade_mode == "options"
        too_old = 0
        for pos in list(self.portfolio.positions):
            if pos.price_is_stale or pos.current_price is None:
                logger.warning(
                    "Closing position at stale price (%s): %s (current_price=%s)",
                    reason, pos.raw_symbol or "equity", pos.current_price,
                )
            if is_options and self._exit_mark_too_old(pos, last_ts):
                too_old += 1
            final_price = pos.current_price
            if is_options and pos.price_is_stale:
                # As for any forced exit, a newer print beats an older mark.
                printed_price, _ = self._last_print(pos, pd.Timestamp(last_ts))
                if printed_price is not None:
                    final_price = printed_price
            self.portfolio.close_position(pos, final_price, last_ts, reason)
        return too_old

    def _close_missed_eod(self, last_ts) -> None:
        """Close what a session without a bar at its cutoff left open.

        The day's data stopped early, so the last price seen stands in for the
        closing one. Each such exit counts toward the stale-exit rate.
        """
        count = len(self.portfolio.positions)
        logger.error(
            "No bar at or after the end-of-day cutoff on %s: closing %d "
            "position(s) at the last price, from %s",
            pd.Timestamp(last_ts).date(), count, last_ts,
        )
        self._close_all_at_last_price(last_ts, "eod_close_missing_bar")
        self.eod_closes_missing_bar += count
        self.stale_mark_exits += count
        # That bar's equity row still holds the positions.
        self.portfolio.equity_curve.pop()
        self.portfolio.mark_to_market(last_ts)

    def _exit_mark_too_old(self, pos, bar_start) -> bool:
        """True when the option's last print exceeds the exit age limit.

        A mark may be fresh enough to value a position
        (``max_option_staleness_minutes``) and still too old to exit on.
        """
        marks = (self.config.get("data") or {}).get("max_option_staleness_minutes", 5)
        if not pos.price_is_stale and self._max_exit_mark_staleness >= pd.Timedelta(
            minutes=marks
        ):
            return False
        bar_start = pd.Timestamp(bar_start)
        _, printed = self._last_print(pos, bar_start)
        return (
            printed is None
            or bar_start + pd.Timedelta(minutes=5) - printed
            > self._max_exit_mark_staleness
        )

    @staticmethod
    def _intrinsic(pos, underlying: float) -> float:
        if pos.option_type == "C":
            return max(0.0, underlying - pos.strike)
        return max(0.0, pos.strike - underlying)

    def _resolve_stale_mark_exit(self, pos, result, bar, i, closes, bar_dates):
        bar_ts = pd.Timestamp(bar.timestamp)
        expiry_day = pd.Timestamp(pos.expiry).date() if pos.expiry is not None else None
        past_expiry = expiry_day is not None and bar_dates[i] > expiry_day
        price, ts = (None, None) if past_expiry else self._last_print(pos, bar_ts)
        age = (bar_ts + pd.Timedelta(minutes=5) - ts) if ts is not None else None
        fresh_enough = age is not None and age <= self._max_exit_mark_staleness

        if result.reason == "expiration":
            if past_expiry or not fresh_enough:
                j = i
                if expiry_day is not None:
                    while j > 0 and bar_dates[j] > expiry_day:
                        j -= 1
                underlying = float(closes[j])
                fill = self._intrinsic(pos, underlying)
                self.expiry_intrinsic_settlements += 1
                logger.warning(
                    "Expiry exit for %s with no usable print (last print %s, "
                    "age %s): settled at intrinsic %.4f vs underlying %.4f",
                    pos.raw_symbol,
                    ts,
                    age,
                    fill,
                    underlying,
                )
                return fill, False
            return price, None

        if fresh_enough:
            logger.warning(
                "%s exit for %s on a stale mark: using last print %.4f at %s "
                "(age %s, within the %s bound)",
                result.reason,
                pos.raw_symbol,
                price,
                ts,
                age,
                self._max_exit_mark_staleness,
            )
            if result.reason == "profit_target":
                price = result.fill_price  # already on the bid
            return price, None

        if result.reason == "opposite_signal":
            self.stale_mark_exits_deferred += 1
            logger.warning(
                "opposite_signal exit for %s deferred at %s: stale mark "
                "(last print %s, age %s > %s bound) — position held",
                pos.raw_symbol,
                bar_ts,
                ts,
                age,
                self._max_exit_mark_staleness,
            )
            return None

        self.stale_mark_exits += 1
        fill = price if price is not None else pos.current_price
        if result.reason == "profit_target":
            fill = result.fill_price  # already on the bid
        logger.error(
            "%s exit for %s booked on a stale mark %.4f (last print %s, age %s "
            "> %s bound) — forced exit, no fresher price exists",
            result.reason,
            pos.raw_symbol,
            fill,
            ts,
            age,
            self._max_exit_mark_staleness,
        )
        return fill, None

    def _check_exit_1min(self, pos, bar, exit_config, bar_index):
        from src.options.utils import dte_years

        if pos.raw_symbol is None or pos.entry_price is None or pos.entry_price == 0:
            return None, None, None

        bar_ts = pd.Timestamp(bar.timestamp)
        cache_key = (pos.raw_symbol, bar_ts.date())
        current_date = bar_ts.date()
        if current_date != self._option_cache_date:
            self._option_bar_cache.clear()
            self._option_cache_date = current_date

        if cache_key not in self._option_bar_cache:
            day_start, day_end = get_market_hours_window(bar_ts)
            df = self._load_option_bars(
                pos.raw_symbol, start=day_start, end=day_end
            )
            if df.empty:
                return None, None, None
            self._option_bar_cache[cache_key] = df
        else:
            df = self._option_bar_cache[cache_key]

        window_end = bar_ts + pd.Timedelta(minutes=4)
        window = df.loc[(df.index >= bar_ts) & (df.index <= window_end)]

        if window.empty:
            return None, None, None

        if getattr(self, "_intrabar_rule", None) is not None:
            decision = self._intrabar_rule(pos, window, exit_config)
            return (None, None, None) if decision is None else decision
        return self._evaluate_option_exit_intrabar(pos, window, exit_config)

    def _exit_tier_price(self, pos):
        """Absolute price of the ladder tier the exiting leg locked in.

        Returns None under the legacy breakeven/none modes, where the ratchet
        target is the entry price rather than a tier. Uses the leg's realised
        exit level via ``last_crossed_tier`` so a leg that filled above its
        nominal tier (a gap through several tiers) locks in the highest tier
        actually reached, not just its own.

        Use the realized fill instead of an earlier high-water mark so a
        retracement cannot move sibling stops above the current market.
        """
        scale_out = self._exit_config.scale_out
        if scale_out is None or scale_out.effective_ratchet_mode() != "last_tier":
            return None

        n = int(self.config.get("position", {}).get("contracts_per_trade", 1))

        ladder = scale_out.effective_ladder(self._profit_target, n)
        side = -1 if pos.trade_mode == "equities" and pos.direction < 0 else 1
        observed = float(pos.current_price or pos.entry_price)
        return last_crossed_tier(ladder, pos.entry_price, observed, side)

    def _ratchet_siblings(self, pos, tier_price=None, ratcheted_at=None):
        scale_out = self._exit_config.scale_out
        mode = scale_out.effective_ratchet_mode() if scale_out else "breakeven"
        if mode == "none":
            return
        if mode == "last_tier" and tier_price is None:
            return

        if tier_price is None:
            if getattr(pos, "leg_id", None) != "leg_0" or not getattr(
                pos, "trail_to_be", False
            ):
                return

        for other_pos in self.portfolio.positions:
            if other_pos is pos:
                continue
            other_leg = getattr(other_pos, "leg_id", None)
            if not other_leg or not str(other_leg).startswith("leg_"):
                continue
            if other_pos.entry_time != pos.entry_time:
                continue

            target = other_pos.entry_price if tier_price is None else tier_price

            if other_pos.stop_price is not None:
                if other_pos.trade_mode == "options":
                    already_better = other_pos.stop_price >= target
                else:
                    already_better = (
                        other_pos.stop_price >= target
                        if other_pos.direction > 0
                        else other_pos.stop_price <= target
                    )
                if already_better:
                    continue
            other_pos.ratchet_stop(target, ratcheted_at)
            logger.info(
                "Ratcheted %s stop to %.4f after %s filled (mode=%s)",
                other_leg,
                target,
                pos.leg_id,
                mode,
            )

    def _evaluate_option_exit_intrabar(self, pos, window: pd.DataFrame, exit_config):
        """Evaluate intrabar 1-min option exits for a position across a window of 1-min bars.

        Ensures ZERO lookahead bias:
        1. Evaluates SL and Trailing Stop against the current bar's LOW using high_water from PRIOR bars,
           after a profit target that the bar's OPEN already meets.
        2. Applies sl_overshoot_pct (slippage) to trailing stop exits.
        3. Updates high_water with current bar's HIGH ONLY IF the bar's low did not trigger a stop.
        """

        trigger_tp = pos.entry_price * (
            1 + leg_profit_target(pos, exit_config.profit_target_pct) / 100.0
        )

        use_trailing = exit_config.trailing_stop
        if use_trailing:
            activate_level = pos.entry_price * (
                1 + exit_config.trailing_activate_pct / 100.0
            )

        for ts_1m, row_1m in window.iterrows():
            opt_open = float(row_1m["open"])
            opt_high = float(row_1m["high"])
            opt_low = float(row_1m["low"])
            opt_close = float(row_1m["close"])

            if not getattr(pos, "entry_time_is_approximate", False) and in_min_hold(
                pos.entry_time, ts_1m, exit_config.min_hold_minutes
            ):
                pos.update_price(opt_close)
                if opt_high > pos.high_water:
                    pos.high_water = opt_high
                continue

            implied_bid_low = opt_low * (1 - exit_config.half_spread_pct / 100.0)
            implied_bid_open = opt_open * (1 - exit_config.half_spread_pct / 100.0)

            # The tighter of the fixed stop and a trailing stop set by earlier
            # minutes is the one a falling price meets first.
            stop = option_stop_level(pos, exit_config.stop_loss_pct, ts_1m)
            stop_reason = "stop_loss"
            if use_trailing and at_least(pos.high_water, activate_level):
                trail_stop = pos.high_water * (1 - exit_config.trailing_gap_pct / 100.0)
                if trail_stop > stop:
                    stop, stop_reason = trail_stop, "trailing_stop"

            # The open precedes both extremes: a target it already meets
            # fills there, even when the same minute later reaches the stop.
            _target_at_open = not use_trailing and at_least(
                implied_bid_open, trigger_tp
            )
            if at_most(implied_bid_low, stop) and not _target_at_open:
                fill = implied_bid_open if at_most(implied_bid_open, stop) else stop
                if exit_config.sl_overshoot_pct > 0:
                    fill = fill * (1 - exit_config.sl_overshoot_pct / 100.0)
                    fill = max(fill, 0.01)

                result = ExitResult(
                    stop_reason,
                    fill,
                    fill_model=exit_config.fill_model,
                    intrabar=True,
                    already_spread_adjusted=True,
                )
                return result, fill, ts_1m

            if use_trailing:
                pos.update_price(opt_close)
                if opt_high > pos.high_water:
                    pos.high_water = opt_high

                continue

            pos.update_price(opt_close)
            if opt_high > pos.high_water:
                pos.high_water = opt_high

            implied_bid_high = opt_high * (1 - exit_config.half_spread_pct / 100.0)
            if at_least(implied_bid_high, trigger_tp):
                if _target_at_open:
                    fill = implied_bid_open
                else:
                    fill = trigger_tp
                result = ExitResult(
                    "profit_target",
                    fill,
                    fill_model=exit_config.fill_model,
                    intrabar=True,
                )
                return result, fill, ts_1m

        return None, None, None

    @property
    def skip_rate_pct(self) -> float:
        """Share of attempted entries dropped because the strike was uncached."""
        if not self.entry_attempts:
            return 0.0
        return self.entries_skipped_no_price / self.entry_attempts * 100.0

    @property
    def stale_exit_rate_pct(self) -> float:
        """Share of closed trades booked on a mark older than the allowed age."""
        trades = len(self.portfolio.closed_trades)
        return self.stale_mark_exits / trades * 100.0 if trades else 0.0

    @property
    def results_are_reportable(self) -> bool:
        """False when too many entries were dropped or exits booked on old marks."""
        return (
            max(self.skip_rate_pct, self.stale_exit_rate_pct)
            < SKIP_RATE_REPORT_THRESHOLD_PCT
        )

    def _entry_rejected_by_zero_dte_guard(
        self, bar: BarContext, exit_config=None
    ) -> bool:
        """True when build_entry will intentionally reject a late 0-DTE entry."""
        if self.config.get("options", {}).get("target_dte", -1) != 0:
            return False
        cutoff = (exit_config or self._exit_config).zero_dte_cutoff_time
        try:
            cutoff_h, cutoff_m = [int(x) for x in cutoff.split(":", 1)]
        except (AttributeError, ValueError):
            return False
        cutoff_minutes = cutoff_h * 60 + cutoff_m
        entry_minutes = bar.hour * 60 + bar.minute
        buffer = self.config.get("options", {}).get("dte_buffer_minutes", 60)
        return entry_minutes >= cutoff_minutes - buffer

    def run(self) -> Portfolio:
        """Execute the backtest over all bars.

        Uses pre-extracted numpy arrays for speed instead of iterrows().
        """
        if self.trade_mode == "options":
            from src.options.entry_logic import clear_iv_cache

            clear_iv_cache()

        data = self.data
        total_bars = len(data)
        logger.info("Running backtest: %d bars, mode=%s", total_bars, self.trade_mode)

        timestamps = data.index.to_numpy()
        opens = data["open"].to_numpy(dtype=np.float64)
        closes = data["close"].to_numpy(dtype=np.float64)
        highs = data["high"].to_numpy(dtype=np.float64)
        lows = data["low"].to_numpy(dtype=np.float64)
        signals = data["signal"].to_numpy(dtype=np.int64)
        hours = data.index.hour.to_numpy()
        minutes = data.index.minute.to_numpy()
        bar_dates = data.index.date

        early_close_cfgs = self._early_close_exit_configs(data.index)

        if self._vol_gate_enabled and "vol_allowed" in data.columns:
            vol_allowed = data["vol_allowed"].fillna(False).to_numpy(dtype=bool)
        else:
            vol_allowed = None

        portfolio = self.portfolio
        is_options = self.trade_mode == "options"
        is_equities = self.trade_mode == "equities"

        trade_start_idx = 0
        if self.trade_start is not None:
            trade_start_ts = _align_ts(pd.Timestamp(self.trade_start), data.index.tz)
            trade_start_idx = data.index.searchsorted(trade_start_ts)

        if trade_start_idx >= total_bars:
            logger.warning(
                "trade_start=%s is beyond the data range (last bar=%s) — backtest will produce no trades.",
                self.trade_start,
                data.index[-1] if total_bars > 0 else "N/A",
            )

        oos_start_idx = trade_start_idx
        if self.oos_start is not None:
            oos_start_ts = _align_ts(pd.Timestamp(self.oos_start), data.index.tz)
            oos_start_idx = data.index.searchsorted(oos_start_ts)
        self.oos_start_idx = oos_start_idx

        price_fn = self._price_fn

        def entry_price(*args, **kwargs):
            # Only an opening print can justify this bar's entry timestamp.
            return price_fn(*args, **kwargs, exact_timestamp=True, allow_lookback=False)
        base_exit_config = self._exit_config

        pending_entry = None

        has_hint = "entry_price_hint" in data.columns
        hints = (
            data["entry_price_hint"].to_numpy(dtype=np.float64) if has_hint else None
        )

        # Bars whose first minute is missing (see aggregate_1m_to_5m)
        late_open = (
            data[OPEN_IS_LATE].eq(True).to_numpy() if OPEN_IS_LATE in data.columns else None
        )

        atrs = data["atr"].to_numpy(dtype=np.float64) if "atr" in data.columns else None

        # End of the last bar's coverage (bars are left-labelled): a fill
        # quoted after this instant would read data beyond the input horizon
        # and leak it into the final bar's equity.
        # The smallest spacing is the bar length (a larger one is a missing
        # bar), capped at the window the option scan reads for each bar.
        _horizon_end = None
        if total_bars > 0:
            _bar_length = _SCAN_WINDOW
            _gaps = pd.Series(pd.DatetimeIndex(timestamps)).diff()
            _gaps = _gaps[_gaps > pd.Timedelta(0)]
            if not _gaps.empty:
                _bar_length = min(_bar_length, _gaps.min())
            _horizon_end = pd.Timestamp(timestamps[-1]) + _bar_length

        if total_bars > 0:
            portfolio.record_initial_equity(
                timestamps[trade_start_idx]
                if trade_start_idx < total_bars
                else timestamps[0]
            )

        for i in range(total_bars):
            atr_i = (
                float(atrs[i]) if (atrs is not None and not np.isnan(atrs[i])) else 0.0
            )
            bar = BarContext(
                timestamps[i],
                opens[i],
                closes[i],
                highs[i],
                lows[i],
                int(signals[i]),
                int(hours[i]),
                int(minutes[i]),
                atr=atr_i,
            )

            if i < trade_start_idx:
                pending_entry = None
                continue

            exit_config = early_close_cfgs.get(bar_dates[i], base_exit_config)
            touch_fills = {}  # positions opened inside this bar -> fill price

            if portfolio.positions and i > 0 and bar_dates[i] != bar_dates[i - 1]:
                previous = early_close_cfgs.get(bar_dates[i - 1], base_exit_config)
                if previous.eod_close:
                    self._close_missed_eod(timestamps[i - 1])

            if pending_entry is not None:
                pend_signal, pend_bar, entry_price_hint, age = pending_entry

                _elapsed = pd.Timestamp(bar.timestamp) - pd.Timestamp(
                    pend_bar.timestamp
                )
                _crossed_session = (
                    pd.Timestamp(bar.timestamp).date()
                    != pd.Timestamp(pend_bar.timestamp).date()
                )
                if _crossed_session or _elapsed > self._max_pending_gap:
                    logger.warning(
                        "Pending entry from %s discarded at %s: %s (elapsed %s)",
                        pend_bar.timestamp,
                        bar.timestamp,
                        "crossed a session boundary"
                        if _crossed_session
                        else "exceeded the max pending gap",
                        _elapsed,
                    )
                    self.pending_entries_expired_on_gap += 1
                    pending_entry = None
                elif age > 1:
                    logger.debug(
                        "Pending entry expired at %s (age=%d)", bar.timestamp, age
                    )
                    pending_entry = None
                else:
                    _fill_at_eod = exit_config.eod_close and _is_eod(
                        bar.hour, bar.minute, exit_config.eod_cutoff_time
                    )

                    if _fill_at_eod:
                        pending_entry = None
                    elif portfolio.can_open():
                        fill_price = _pending_entry_fill_price(
                            entry_price_hint, opens[i], highs[i], lows[i], pend_signal,
                        )
                        # One-bar order: filled below, or cancelled unfilled.
                        pending_entry = None
                        touched_intrabar = (
                            fill_price is not None and fill_price != opens[i]
                        )
                        if touched_intrabar and is_options:
                            # The hint is a price of the underlying. Its bar
                            # does not say WHEN the hint was touched, so no
                            # option premium can be matched to the fill: the
                            # opening premium would predate the touch.
                            self.option_hints_untimed += 1
                            logger.info(
                                "Option entry at %s skipped: hint %.4f was only reached "
                                "inside the bar, so its premium cannot be timed",
                                bar.timestamp, entry_price_hint,
                            )
                        elif fill_price is None:
                            # The bar never reached the limit. Judging that
                            # from its traded range is causal; choosing an OPEN
                            # fill from it is not (it reads the bar's future to
                            # pick an already-passed price).
                            logger.debug(
                                "Pending entry limit %.4f not reached at %s — no fill",
                                entry_price_hint, bar.timestamp,
                            )
                        elif (
                            late_open is not None
                            and late_open[i]
                            and not touched_intrabar
                        ):
                            self.entries_skipped_late_open += 1
                            logger.warning(
                                "Entry at %s skipped: the bar's first minute is missing, "
                                "so its open is a later price",
                                bar.timestamp,
                            )
                        else:
                            entry_bar = BarContext(
                                bar.timestamp,
                                fill_price,
                                fill_price,
                                bar.high,
                                bar.low,
                                pend_signal,
                                bar.hour,
                                bar.minute,
                                atr=atr_i,
                            )

                            contracts = self._compute_shares(fill_price, pend_bar.timestamp)
                            if contracts == 0:
                                logger.warning(
                                    "Skipping pending entry at %s: computed 0 contracts.",
                                    bar.timestamp,
                                )
                            else:
                                self.entry_attempts += 1
                                attempt_record = {
                                    "timestamp": pd.Timestamp(bar.timestamp),
                                    "status": "pending",
                                }
                                self.entry_attempt_records.append(attempt_record)

                                guard_rejected = (
                                    is_options
                                    and self._entry_rejected_by_zero_dte_guard(
                                        entry_bar, exit_config
                                    )
                                )
                                if guard_rejected:
                                    self.entries_skipped_entry_guard += 1
                                    attempt_record["status"] = "entry_guard"
                                    logger.info(
                                        "Entry intentionally skipped at %s: "
                                        "0-DTE cutoff guard",
                                        bar.timestamp,
                                    )
                                    tranches = None
                                else:
                                    mode_str = "equities" if is_equities else "options"
                                    tranches = build_tranche_entries(
                                        pend_signal,
                                        entry_bar,
                                        contracts,
                                        mode_str,
                                        self.config,
                                        exit_config,
                                        None if is_equities else entry_price,
                                    )
                                if tranches:
                                    attempt_record["status"] = "filled"
                                    for pos in tranches:
                                        pos.entry_bar_index = i
                                        if touched_intrabar:
                                            touch_fills[id(pos)] = fill_price

                                    opened_count = portfolio.open_order(tranches)
                                    if opened_count < len(tranches):
                                        logger.warning(
                                            "Skipping pending entry at %s: cash "
                                            "covered %d of %d legs",
                                            bar.timestamp,
                                            opened_count,
                                            len(tranches),
                                        )

                                    if opened_count == 0:
                                        attempt_record["status"] = (
                                            "skipped_insufficient_cash"
                                        )
                                    elif opened_count < len(tranches):
                                        attempt_record["status"] = "partially_filled"
                                elif guard_rejected:
                                    pass
                                elif is_options:
                                    self.entries_skipped_no_price += 1
                                    attempt_record["status"] = "cache_miss"
                                    self.skipped_entry_timestamps.append(bar.timestamp)
                                else:
                                    attempt_record["status"] = "rejected"
                    else:
                        logger.debug(
                            "Pending entry expired at %s: portfolio full", bar.timestamp
                        )
                        pending_entry = None

            eod_closed_this_bar = False

            opposite_exit_this_bar = False
            unsettled_cash = held_value = 0.0
            intrabar_1min = self.config.get("backtest", {}).get("intrabar_1min", True)

            for pos in list(portfolio.positions):
                result = None
                exit_fill = None
                trigger_ts = None
                exit_bar = (
                    _bar_after_touch(bar, touch_fills[id(pos)], pos.direction)
                    if id(pos) in touch_fills
                    else bar
                )

                if (
                    is_options
                    and pos.expiry is not None
                    and bar_dates[i] > pd.Timestamp(pos.expiry).date()
                ):
                    # The contract no longer exists, so no exit rule or later
                    # print applies: settle it on its expiry-day underlying.
                    pos.price_is_stale = True
                    result = ExitResult("expiration", pos.current_price)
                elif is_options and (
                    intrabar_1min or self._intrabar_rule is not None
                ):
                    result, exit_fill, trigger_ts = self._check_exit_1min(
                        pos,
                        bar,
                        exit_config,
                        i,
                    )

                if result is None:
                    if self._exit_rule is not check_exit:
                        mark_position(pos, exit_bar, price_fn)
                    result = self._exit_rule(
                        pos, exit_bar, exit_config, get_option_price=price_fn, bar_index=i
                    )

                if result:
                    if exit_fill is None:
                        exit_fill = result.fill_price

                    stale_spread_override = None
                    if is_options and (
                        result.stale_mark
                        or (result.reason == "expiration" and pos.price_is_stale)
                        or (
                            not result.intrabar
                            and trigger_ts is None
                            and self._fills_at_mark(pos, result, exit_config)
                            and self._exit_mark_too_old(pos, bar.timestamp)
                        )
                    ):
                        resolved = self._resolve_stale_mark_exit(
                            pos, result, bar, i, closes, bar_dates
                        )
                        if resolved is None:
                            continue
                        exit_fill, stale_spread_override = resolved

                    nbo_replaced_fill = False
                    exit_ts = trigger_ts if trigger_ts is not None else bar.timestamp
                    # A bar-level rule does not say in which minute it
                    # triggered. What follows may only assume the last one.
                    known_by = (
                        pd.Timestamp(trigger_ts)
                        if trigger_ts is not None
                        else pd.Timestamp(bar.timestamp)
                        + max(_bar_length - pd.Timedelta(minutes=1), pd.Timedelta(0))
                    )
                    if (
                        result.fill_model == "next_1min_open"
                        and result.intrabar
                        and result.reason
                        in ("stop_loss", "profit_target", "trailing_stop")
                        and is_options
                    ):
                        next_bar_ts = known_by + pd.Timedelta(minutes=1)
                        # A quote past the last bar's coverage lies outside the
                        # input: treat it as missing, so an exit triggered in
                        # the final minute keeps its trigger fill.
                        nbo_fill = None
                        if _horizon_end is None or next_bar_ts < _horizon_end:
                            nbo_fill = self._get_option_price(
                                0.0,
                                pos.strike,
                                0.0,
                                pos.option_type,
                                pos.raw_symbol,
                                next_bar_ts,
                                field="open",
                                allow_lookback=False,
                                exact_timestamp=True,
                            )
                        if nbo_fill is not None:
                            exit_fill = nbo_fill
                            exit_ts = next_bar_ts
                            nbo_replaced_fill = True
                            if (
                                result.reason in ("stop_loss", "trailing_stop")
                                and exit_config.sl_overshoot_pct > 0
                            ):
                                exit_fill = exit_fill * (
                                    1 - exit_config.sl_overshoot_pct / 100.0
                                )
                                exit_fill = max(exit_fill, 0.01)

                            elif (
                                result.reason == "profit_target"
                                and exit_config.half_spread_pct > 0
                            ):
                                exit_fill = exit_fill * (
                                    1 - exit_config.half_spread_pct / 100.0
                                )

                    charge_spread_override = (
                        False
                        if result.already_spread_adjusted and not nbo_replaced_fill
                        else None
                    )
                    if stale_spread_override is not None:
                        charge_spread_override = stale_spread_override

                    if not np.isfinite(exit_fill) or exit_fill < 0:
                        raise ValueError(
                            f"{result.reason} exit at {exit_ts} has an invalid "
                            f"fill price: {exit_fill}"
                        )

                    cash_before = portfolio.cash
                    settles_later = (
                        nbo_replaced_fill
                        and exit_ts >= pd.Timestamp(bar.timestamp) + _bar_length
                    )
                    if settles_later:
                        # The fill belongs to the next bar. This bar's equity
                        # row still holds the position at its last own quote.
                        held_mark = self._get_option_price(
                            0.0,
                            pos.strike,
                            0.0,
                            pos.option_type,
                            pos.raw_symbol,
                            bar.timestamp,
                        )
                        if held_mark is None:
                            held_mark = pos.current_price
                        held_value += portfolio._notional(
                            held_mark, pos.contracts, pos.trade_mode
                        )

                    portfolio.close_position(
                        pos,
                        exit_fill,
                        exit_ts,
                        result.reason,
                        charge_premium_spread=charge_spread_override,
                    )
                    if settles_later:
                        unsettled_cash += portfolio.cash - cash_before

                    if result.reason in ("profit_target", "trailing_stop"):
                        self._ratchet_siblings(
                            pos,
                            tier_price=self._exit_tier_price(pos),
                            ratcheted_at=known_by,
                        )

                    if result.reason == "eod_close":
                        eod_closed_this_bar = True
                    if result.reason == "opposite_signal":
                        opposite_exit_this_bar = True

            is_eod_bar = exit_config.eod_close and _is_eod(
                bar.hour, bar.minute, exit_config.eod_cutoff_time
            )

            _et_cfg = self.config.get("backtest", {})
            _entry_start = _et_cfg.get("entry_start_time")
            _entry_end = _et_cfg.get("entry_end_time")
            _within_window = True
            if _entry_start or _entry_end:
                _bar_minutes = bar.hour * 60 + bar.minute
                if _entry_start:
                    _h, _m = _entry_start.split(":")
                    _within_window = _within_window and _bar_minutes >= int(
                        _h
                    ) * 60 + int(_m)
                if _entry_end:
                    _h, _m = _entry_end.split(":")
                    _within_window = _within_window and _bar_minutes <= int(
                        _h
                    ) * 60 + int(_m)
            _gates_open = (
                bar.signal != 0
                and not eod_closed_this_bar
                and not opposite_exit_this_bar
                and not is_eod_bar
                and _within_window
                and (vol_allowed is None or vol_allowed[i])
            )

            if _gates_open:
                hint_price = None
                if has_hint:
                    raw = hints[i]
                    if not np.isnan(raw):
                        hint_price = float(raw)
                pending_entry = (bar.signal, bar, hint_price, 0)

            portfolio.mark_to_market(bar.timestamp, unsettled_cash, held_value)

        if pending_entry is not None:
            logger.warning(
                "Signal fired on final bar — entry dropped (no next bar to fill at open)"
            )
        pending_entry = None

        if total_bars > 0:
            last_ts = timestamps[-1]
            self.stale_mark_exits += self._close_all_at_last_price(
                last_ts, "backtest_end"
            )

            portfolio.mark_to_market(last_ts)

        if self.entry_attempts:
            rate = self.skip_rate_pct
            msg = (
                "Entry fills: %d of %d attempted (%d cache-miss skipped, %d "
                "guard skipped, %.1f%% cache-miss rate)"
            )
            args = (
                sum(r["status"] in ("filled", "partially_filled")
                    for r in self.entry_attempt_records),
                self.entry_attempts,
                self.entries_skipped_no_price,
                self.entries_skipped_entry_guard,
                rate,
            )
            if rate >= SKIP_RATE_REPORT_THRESHOLD_PCT:
                logger.error(msg, *args)
                logger.error(
                    "SKIP RATE %.1f%% EXCEEDS THE %.0f%% THRESHOLD — these "
                    "results are NOT reportable. Missing entries may bias performance. Rebuild "
                    "the cache on a strategy-independent strike grid.",
                    rate,
                    SKIP_RATE_REPORT_THRESHOLD_PCT,
                )
            elif self.entries_skipped_no_price:
                logger.warning(msg, *args)
            else:
                logger.info(msg, *args)

        if self.stale_mark_exits:
            logger.log(
                logging.WARNING if self.results_are_reportable else logging.ERROR,
                "%d of %d exits (%.1f%%) were booked on a stale mark%s",
                self.stale_mark_exits,
                len(portfolio.closed_trades),
                self.stale_exit_rate_pct,
                ""
                if self.stale_exit_rate_pct < SKIP_RATE_REPORT_THRESHOLD_PCT
                else " — these results are NOT reportable",
            )

        logger.info(
            "Backtest complete. %d trades executed.", len(portfolio.closed_trades)
        )
        return portfolio
