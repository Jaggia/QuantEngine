import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from src.constants import DEFAULT_EOD_CUTOFF


def _validate_hhmm_time(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"must be an 'HH:MM' string (quote YAML times like '15:45'), "
            f"got {type(value).__name__} ({value!r})"
        )
    text = value.strip()
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if not match or not (0 <= int(match.group(1)) <= 23 and 0 <= int(match.group(2)) <= 59):
        raise ValueError(f"must be a valid 'HH:MM' time (00:00-23:59), got {value!r}")
    return text


def _minutes(hhmm: str) -> int:
    hour, minute = hhmm.split(":")
    return int(hour) * 60 + int(minute)


class StrategySection(BaseModel):
    label: str = "Default"
    signal_system: str = "column"
    timeframe: Literal["5min"] = "5min"
    trade_mode: str = "equities"
    initial_capital: float = Field(default=10000.0, gt=0, allow_inf_nan=False)

    underlying: Optional[str] = None
    symbol: Optional[str] = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_symbol_consistency(self) -> "StrategySection":
        if self.underlying and self.symbol:
            if self.underlying.strip().upper() != self.symbol.strip().upper():
                raise ValueError(
                    f"Conflicting strategy.underlying ({self.underlying!r}) and "
                    f"strategy.symbol ({self.symbol!r}); set only one or make them match."
                )
        return self


class BacktestSection(BaseModel):
    eod_cutoff_time: str | None = None
    fill_model: Literal["instant", "next_1min_open"] = "instant"
    intrabar_1min: bool = True
    entry_start_time: Optional[str] = None
    entry_end_time: Optional[str] = None

    max_pending_entry_gap_minutes: int = Field(default=30, ge=1)
    vol_gate_enabled: bool = False
    vol_gate_window_days: int | None = Field(default=None, ge=2)
    vol_gate_threshold_pct: float | None = Field(default=None, ge=0)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_fill_model_preconditions(self) -> "BacktestSection":
        if self.fill_model == "next_1min_open" and not self.intrabar_1min:
            raise ValueError(
                "backtest.fill_model='next_1min_open' requires backtest.intrabar_1min=true "
                "(without the 1-min scanner, fills derive from the 5-min bar start and "
                "look behind the actual trigger)."
            )
        start, end = self.entry_start_time, self.entry_end_time
        if start and end and _minutes(start) > _minutes(end):
            raise ValueError(
                f"backtest.entry_start_time {start} is after entry_end_time {end}, "
                "so no bar is inside the entry window; swap or widen them"
            )
        if "vol_gate_enabled" not in self.model_fields_set and (
            self.vol_gate_window_days is not None
            or self.vol_gate_threshold_pct is not None
        ):
            raise ValueError(
                "backtest.vol_gate_window_days and vol_gate_threshold_pct have no "
                "effect unless backtest.vol_gate_enabled is true; set vol_gate_enabled "
                "explicitly"
            )
        return self

    _validate_times = field_validator(
        "eod_cutoff_time", "entry_start_time", "entry_end_time", mode="before"
    )(_validate_hhmm_time)


class CostsSection(BaseModel):
    slippage_pct: float = Field(default=0, ge=0)
    commission_per_contract: float = Field(default=0.0, ge=0)
    commission_min_per_order: float = Field(default=0.0, ge=0)
    slippage_per_contract: float = Field(default=0.0, ge=0)

    slippage_pct_of_premium: float = Field(default=0.0, ge=0, le=100)
    slippage_sl_overshoot_pct: float = Field(default=0.0, ge=0, le=100)

    model_config = ConfigDict(extra="forbid")


class DataSection(BaseModel):
    allow_download: bool = Field(default=False, strict=True)
    max_exit_mark_staleness_minutes: int = Field(default=30, ge=0, strict=True)
    equities_dir: Optional[str] = None
    thetadata_raw_dir: Optional[str] = None
    databento_raw_dir: Optional[str] = None
    data_source: str = "databento"
    databento_equities_dir: Optional[str] = None
    options_loader_source: Optional[str] = None
    thetadata_options_dir: Optional[str] = None

    nbbo_quotes_dir: Optional[str] = None

    thetadata_multidte_dir: Optional[str] = None
    thetadata_equities_dir: Optional[str] = None
    tv_equities_dir: Optional[str] = None
    options_dir: Optional[str] = None
    max_option_staleness_minutes: int = Field(default=5, ge=1, le=60, strict=True)

    model_config = ConfigDict(extra="forbid")


class ExitsSection(BaseModel):
    eod_close: bool = True
    eod_cutoff_time: str = DEFAULT_EOD_CUTOFF
    opposite_signal: bool = True
    profit_target_pct: float = Field(gt=0)
    stop_loss_pct: float = Field(gt=0)
    zero_dte_cutoff_time: str = DEFAULT_EOD_CUTOFF
    zero_dte_safeguard: bool = True
    trailing_stop: bool = False
    trailing_activate_pct: float = Field(default=0.0, ge=0)
    trailing_gap_pct: float = Field(default=0.0, ge=0, le=100)
    min_hold_minutes: float = Field(default=0.0, ge=0.0)

    model_config = ConfigDict(extra="forbid")

    _validate_times = field_validator(
        "eod_cutoff_time", "zero_dte_cutoff_time", mode="before"
    )(_validate_hhmm_time)


class OptionsSection(BaseModel):
    strike_search_count: int = Field(default=50, ge=1)
    sigma: float = Field(default=0.2, gt=0)
    strike_selection: Literal[
        "ATM", "1_ITM", "2_ITM", "1_OTM", "2_OTM", "target_delta"
    ] = "ATM"
    target_delta: float | None = Field(default=None, gt=0, lt=1)
    target_dte: int | None = Field(default=None, ge=0)

    expiry_rule: Optional[Literal["calendar_days", "trading_sessions"]] = None
    strike_interval: float = Field(default=1.0, gt=0)
    risk_free_rate: float = 0.05
    dividend_yield: float = 0.0
    dte_buffer_minutes: int = Field(default=60, ge=0)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _target_delta_is_used(self):
        if self.target_delta is not None and self.strike_selection != "target_delta":
            raise ValueError("target_delta requires strike_selection: target_delta")
        if self.strike_selection == "target_delta" and self.target_delta is None:
            raise ValueError("strike_selection: target_delta requires target_delta")
        return self


class VolRegimeSizingSection(BaseModel):
    """Contract allocation by volatility regime; estimator windows count input bars."""

    window: int = Field(ge=2, strict=True)
    min_prior: int = Field(ge=1, strict=True)
    min_contracts: int = Field(ge=1, strict=True)
    max_contracts: int = Field(ge=1, strict=True)
    low_contracts: int = Field(ge=0, strict=True)
    mid_contracts: int = Field(ge=0, strict=True)
    high_contracts: int = Field(ge=0, strict=True)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _ordered_clamps(self):
        if self.min_contracts > self.max_contracts:
            raise ValueError("vol_regime min_contracts must be <= max_contracts")
        return self


class PositionSection(BaseModel):
    contracts_per_trade: int = Field(default=1, ge=1)
    max_concurrent_positions: int = Field(default=1, ge=1)
    sizing_mode: Literal["fixed", "equity_pct", "vol_regime"] = "fixed"
    sizing_pct: float | None = Field(default=None, gt=0, le=100)
    vol_regime: Optional[VolRegimeSizingSection] = None

    model_config = ConfigDict(extra="forbid")


class ScaleOutSection(BaseModel):
    """Multi-contract scale-out laddering.

    An N-contract entry is split into N single-contract tranches, each with its
    own take-profit tier from ``tp_ladder`` — one entry per leg, so
    ``len(tp_ladder)`` MUST equal ``position.contracts_per_trade``. That
    cross-section check runs in ConfigSchema, which is where both values are
    visible; see ``_resolve_scale_out_ladder``.

    ``tp_ladder`` accepts a YAML list or comma-separated percentages.

    Legacy shape: when ``tp_ladder`` is absent, the ladder is synthesised from
    ``tp_step_pct`` as ``base_tp + i*step`` and ``ratchet_mode`` stays on the
    old breakeven behaviour, so configs written before the ladder existed keep
    running unchanged.
    """

    enabled: bool = False

    tp_ladder: Optional[Any] = None
    ratchet_mode: Optional[str] = None

    tp_step_pct: float = Field(default=4.0, ge=0.0, le=100.0)
    trail_to_be: bool = True

    model_config = ConfigDict(extra="forbid")


RATCHET_MODES = ("last_tier", "breakeven", "none")


def parse_tp_ladder(v) -> tuple:
    """Normalise a ``tp_ladder`` value to ``tuple[float, ...]``.

    Accepts a YAML list or comma-separated percentages.

    Empty CSV tokens are an ERROR, not something to skip: ``"20,,30"``
    compressing to ``(20, 30)`` would pass the length check for
    ``contracts_per_trade=2`` while the operator clearly wrote three fields —
    a silently wrong ladder, which is the exact failure the length check
    exists to prevent.

    Module-level (not a field validator) so it runs behind the ``enabled``
    gate: a disabled block must never block startup, whatever it contains.
    """
    if isinstance(v, str):
        raw_parts = v.split(",")
        if any(not p.strip() for p in raw_parts):
            raise ValueError(
                f"scale_out.tp_ladder: empty entry in {v!r} — remove the stray "
                f"comma or fill in the value; entries are never skipped"
            )
        try:
            return tuple(float(p.strip()) for p in raw_parts)
        except ValueError as exc:
            raise ValueError(
                f"scale_out.tp_ladder: could not parse {v!r} as comma-separated "
                f"numbers ({exc})"
            ) from exc

    if isinstance(v, (list, tuple)):
        try:
            return tuple(float(x) for x in v)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"scale_out.tp_ladder: non-numeric entry in {list(v)!r}"
            ) from exc

    raise ValueError(
        f"scale_out.tp_ladder must be a list or comma-separated string, "
        f"got {type(v).__name__}"
    )


class ConfigSchema(BaseModel):
    strategy: StrategySection = Field(default_factory=StrategySection)
    backtest: BacktestSection = Field(default_factory=BacktestSection)
    costs: CostsSection = Field(default_factory=CostsSection)
    data: DataSection = Field(default_factory=DataSection)
    exits: ExitsSection
    options: OptionsSection = Field(default_factory=OptionsSection)
    position: PositionSection = Field(default_factory=PositionSection)
    scale_out: Optional[ScaleOutSection] = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_trailing_stop_granularity(self):
        if (
            self.strategy.trade_mode == "options"
            and self.exits.trailing_stop
            and not self.backtest.intrabar_1min
        ):
            raise ValueError(
                "exits.trailing_stop=True in options mode requires backtest.intrabar_1min=True "
                "(the 5-min fallback path does not evaluate option trailing stops)"
            )
        if self.exits.trailing_stop:
            if self.strategy.trade_mode != "options":
                raise ValueError("exits.trailing_stop requires options trade mode")
            if self.exits.trailing_gap_pct <= 0:
                raise ValueError("exits.trailing_stop requires a positive trailing_gap_pct")
        elif "trailing_stop" not in self.exits.model_fields_set and (
            self.exits.trailing_activate_pct or self.exits.trailing_gap_pct
        ):
            raise ValueError(
                "trailing_activate_pct and trailing_gap_pct have no effect unless "
                "exits.trailing_stop is true; set trailing_stop explicitly"
            )
        return self

    @model_validator(mode="after")
    def _settings_apply_to_the_trade_mode(self):
        if self.strategy.trade_mode == "equities":
            if self.backtest.fill_model != "instant":
                raise ValueError(
                    "backtest.fill_model only affects options fills; remove it in "
                    "equities trade mode"
                )
            if not self.backtest.intrabar_1min:
                raise ValueError(
                    "backtest.intrabar_1min=false only affects options exits; remove "
                    "it in equities trade mode"
                )
            # Defaults pass: a validated config is dumped with them filled in.
            if not self.exits.zero_dte_safeguard or _minutes(
                self.exits.zero_dte_cutoff_time
            ) != _minutes(DEFAULT_EOD_CUTOFF):
                raise ValueError(
                    "exits.zero_dte_safeguard and exits.zero_dte_cutoff_time only "
                    "affect options; remove them in equities trade mode"
                )
        if (
            self.position.vol_regime is not None
            and self.position.sizing_mode != "vol_regime"
        ):
            raise ValueError(
                "position.vol_regime is only used with sizing_mode: vol_regime; "
                "set that mode or remove vol_regime"
            )
        return self

    @model_validator(mode="after")
    def _costs_apply_to_the_trade_mode(self):
        other_mode = {
            "options": ("slippage_pct",),
            "equities": (
                "slippage_per_contract",
                "slippage_pct_of_premium",
                "slippage_sl_overshoot_pct",
            ),
        }
        mode = self.strategy.trade_mode
        unused = [key for key in other_mode.get(mode, ()) if getattr(self.costs, key)]
        if unused:
            raise ValueError(f"costs {unused} have no effect in {mode} trade mode")
        return self

    @model_validator(mode="after")
    def _validate_dynamic_sizing(self):
        if (
            self.backtest.eod_cutoff_time
            and "eod_cutoff_time" not in self.exits.model_fields_set
        ):
            self.exits.eod_cutoff_time = self.backtest.eod_cutoff_time
        if self.strategy.trade_mode == "options" and self.options.target_dte is None:
            raise ValueError("Options require explicit target_dte")
        if (
            self.position.sizing_mode == "equity_pct"
            and self.position.sizing_pct is None
        ):
            raise ValueError("Equity sizing requires sizing_pct")
        if (
            self.position.sizing_pct is not None
            and self.position.sizing_mode != "equity_pct"
        ):
            raise ValueError("sizing_pct requires sizing_mode: equity_pct")
        if (
            self.position.sizing_mode == "equity_pct"
            and self.strategy.trade_mode == "options"
        ):
            raise ValueError("equity_pct sizing requires equities trade mode")
        if (
            self.position.sizing_mode == "equity_pct"
            and self.scale_out is not None
            and self.scale_out.enabled
        ):
            raise ValueError("equity_pct sizing does not support scale_out")
        if self.backtest.vol_gate_enabled and None in (
            self.backtest.vol_gate_window_days,
            self.backtest.vol_gate_threshold_pct,
        ):
            raise ValueError("Specify both volatility settings")
        if (
            self.position.sizing_mode == "vol_regime"
            and self.position.vol_regime is None
        ):
            raise ValueError("vol_regime requires an explicit allocation")
        if self.position.sizing_mode == "vol_regime":
            if self.strategy.trade_mode != "options":
                raise ValueError("vol_regime sizing requires options trade mode")
            if self.scale_out is not None and self.scale_out.enabled:
                raise ValueError("vol_regime sizing does not support scale_out")
        return self

    @model_validator(mode="after")
    def _resolve_scale_out_ladder(self):
        so = self.scale_out
        if so is None or not so.enabled:
            return self

        n = self.position.contracts_per_trade

        if so.ratchet_mode is not None and so.ratchet_mode not in RATCHET_MODES:
            raise ValueError(
                f"scale_out.ratchet_mode must be one of {list(RATCHET_MODES)}, "
                f"got {so.ratchet_mode!r}"
            )

        if so.tp_ladder is not None:
            so.tp_ladder = parse_tp_ladder(so.tp_ladder)

        if so.tp_ladder is None:
            base_tp = self.exits.profit_target_pct
            so.tp_ladder = tuple(base_tp + i * so.tp_step_pct for i in range(n))
            if so.ratchet_mode is None:
                so.ratchet_mode = "breakeven" if so.trail_to_be else "none"
        elif so.ratchet_mode is None:
            so.ratchet_mode = "last_tier"

        ladder = so.tp_ladder
        if not ladder:
            raise ValueError("scale_out.tp_ladder must not be empty when enabled")

        if len(ladder) != n:
            raise ValueError(
                f"scale_out.tp_ladder has {len(ladder)} entries but "
                f"position.contracts_per_trade is {n} — they must match "
                f"(one TP tier per leg)"
            )

        if any(x <= 0 for x in ladder):
            raise ValueError(
                f"scale_out.tp_ladder entries must be positive, got {list(ladder)}"
            )

        if any(b <= a for a, b in zip(ladder, ladder[1:])):
            raise ValueError(
                f"scale_out.tp_ladder must be strictly increasing, got {list(ladder)}"
            )

        return self


def validate_config(config_dict: dict) -> ConfigSchema:
    """Validate raw config dict against Pydantic schema."""
    schema = ConfigSchema.model_validate(config_dict)
    _reject_coerced(config_dict, schema)
    return schema


def _reject_coerced(raw: Any, checked: Any, path: str = "") -> None:
    """Refuse a value the schema had to convert.

    The engine reads the config as written, where a quoted ``"false"`` is a
    nonempty string and therefore true.
    """
    if isinstance(raw, dict):
        for key, value in raw.items():
            child = (
                checked.get(key)
                if isinstance(checked, dict)
                else getattr(checked, str(key), None)
            )
            _reject_coerced(value, child, f"{path}.{key}" if path else str(key))
        return
    quoted = isinstance(raw, str) and isinstance(checked, (bool, int, float))
    if quoted or (
        isinstance(raw, bool)
        and isinstance(checked, (int, float))
        and not isinstance(checked, bool)
    ):
        raise ValueError(
            f"{path} must be a plain {type(checked).__name__}, got "
            f"{type(raw).__name__} {raw!r}"
        )
