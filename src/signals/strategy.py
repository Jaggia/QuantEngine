import importlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import pandas as pd


class SignalStrategy(ABC):
    """Abstract base class for signal generation strategies."""

    @abstractmethod
    def compute_indicators(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        """Add indicator columns to the DataFrame."""
        ...

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame, config: dict) -> pd.Series:
        """Return a Series of +1 / -1 / 0 signals on the DataFrame's index."""
        ...


class ColumnStrategy(SignalStrategy):
    """Consume a caller-supplied signal column without constructing any trades."""

    def compute_indicators(self, df, config):
        return df.copy()

    def generate_signals(self, df, config):
        if "signal" not in df or not df.signal.isin([-1, 0, 1]).all():
            raise ValueError(
                "Supply a signal column containing only -1, 0 and 1, or inject a SignalStrategy"
            )
        return df.signal.astype(int)


_BUILTIN_STRATEGIES = frozenset({"column", "demo"})
_STRATEGY_REGISTRY: dict[str, Any] = {}


def _import_strategy_module(name: str) -> ModuleType:
    if not isinstance(name, str) or not all(part.isidentifier() for part in name.split(".")):
        raise ValueError(f"Expected a dotted strategy module name, got {name!r}")
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        # Preserve errors from dependencies imported inside the user's module.
        if exc.name == name or name.startswith(f"{exc.name}."):
            raise ValueError(f"Cannot find strategy module {name!r}") from exc
        raise


def load_strategy_modules(modules: Sequence[str] | None) -> None:
    """Import trusted modules in order so their registration calls run."""
    for name in modules or ():
        _import_strategy_module(name)


def _validate_factory(name: str, factory: Any) -> None:
    if not callable(factory) or (
        isinstance(factory, type) and not issubclass(factory, SignalStrategy)
    ):
        raise TypeError(
            f"Strategy factory for {name!r} must be a SignalStrategy subclass or callable"
        )


def register_strategy(name: str, factory: Any, *, overwrite: bool = False) -> None:
    """Register a custom SignalStrategy subclass or factory callable by name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Strategy name must be a non-empty string")
    key = name.strip()
    if key in _BUILTIN_STRATEGIES:
        raise ValueError(f"Cannot override built-in strategy {key!r}")
    if ":" in key:
        raise ValueError(
            "Strategy name cannot contain ':' (reserved for 'module:Attr' import specs)"
        )
    _validate_factory(key, factory)
    if key in _STRATEGY_REGISTRY and not overwrite:
        raise ValueError(
            f"Strategy {key!r} is already registered (pass overwrite=True to replace it)"
        )
    _STRATEGY_REGISTRY[key] = factory


def unregister_strategy(name: str) -> None:
    """Remove a previously registered custom strategy name."""
    key = name.strip() if isinstance(name, str) else name
    if key in _BUILTIN_STRATEGIES:
        raise ValueError(f"Cannot unregister built-in strategy {key!r}")
    del _STRATEGY_REGISTRY[key]


def registered_strategies() -> tuple[str, ...]:
    """Return sorted names of built-in and registered custom strategies."""
    return tuple(sorted((*_BUILTIN_STRATEGIES, *_STRATEGY_REGISTRY)))


def _accepts_config_arg(factory: Any) -> bool:
    sig = inspect.signature(factory)
    return any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in sig.parameters.values()
    )


def _instantiate_strategy(system: str, factory: Any, config: dict) -> SignalStrategy:
    _validate_factory(system, factory)
    if isinstance(factory, type) or not _accepts_config_arg(factory):
        strategy = factory()
    else:
        strategy = factory(config)
    if not isinstance(strategy, SignalStrategy):
        raise TypeError(
            f"Strategy factory for {system!r} returned {type(strategy).__name__}, "
            "expected a SignalStrategy instance"
        )
    return strategy


def create_strategy(config: dict) -> SignalStrategy:
    system = config.get("strategy", {}).get("signal_system", "column")
    if not isinstance(system, str):
        raise ValueError("strategy.signal_system must be a string")
    if ":" in system:
        module_name, _, attr = system.partition(":")
        if not module_name or not attr.isidentifier():
            raise ValueError(f"Expected 'module:ClassOrFactory' for signal_system, got {system!r}")
        module = _import_strategy_module(module_name)
        try:
            factory = getattr(module, attr)
        except AttributeError as exc:
            raise ValueError(f"Cannot find strategy {attr!r} in module {module_name!r}") from exc
        return _instantiate_strategy(system, factory, config)
    if system in _STRATEGY_REGISTRY:
        return _instantiate_strategy(system, _STRATEGY_REGISTRY[system], config)
    if system == "demo":
        return DemoStrategy()
    if system == "column":
        return ColumnStrategy()
    raise ValueError(
        f"Unknown signal_system {system!r}; registered strategies are "
        f"{list(registered_strategies())}. Call register_strategy() or pass a "
        "SignalStrategy instance directly."
    )


class DemoStrategy(ColumnStrategy):
    """Illustrative candle direction using only the current completed bar."""

    def generate_signals(self, df, config):
        return (df.close > df.open).astype(int) - (df.close < df.open).astype(int)
