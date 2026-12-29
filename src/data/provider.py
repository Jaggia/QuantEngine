from __future__ import annotations

import logging
from typing import Optional, Protocol, runtime_checkable

import pandas as pd

from src.data import resolve_underlying
from src.data.alpaca_loader import load_cached_csvs
from src.data.databento_loader import ensure_equity_data, load_databento_equities
from src.data.tradingview_loader import load_tradingview_csv

logger = logging.getLogger(__name__)


@runtime_checkable
class DataProviderProtocol(Protocol):
    """Public interface required by BaseBacktestRunner from any data source."""

    def load_equity_data(
        self,
        start: Optional[str],
        end: Optional[str],
    ) -> pd.DataFrame:
        """Load OHLCV equity bars for the given date range."""
        ...

    def ensure_data(
        self,
        start: Optional[str],
        end: Optional[str],
        warmup_months: int,
    ) -> None:
        """Ensure data is available (download/cache if needed). No-op if not applicable."""
        ...

    def get_source_name(self) -> str:
        """Return a short identifier for this data source (e.g. 'databento')."""
        ...

    def should_trim_end(self) -> bool: ...


class _DatabentoProvider:
    """Provider for Databento equity data (XNAS.ITCH 5-min bars)."""

    def __init__(self, config: dict):
        data_cfg = config.get("data", {})
        symbol = resolve_underlying(config)
        self._allow_download = data_cfg.get("allow_download") is True
        self._dir = data_cfg.get(
            "databento_equities_dir", f"data/DataBento/equities/{symbol}/5min"
        )

        import os

        self._symbol = symbol
        default_raw = os.path.join(os.path.dirname(self._dir.rstrip("/")), "1min")
        self._raw_dir = data_cfg.get("databento_raw_dir", default_raw)

    def load_equity_data(
        self, start: Optional[str], end: Optional[str]
    ) -> pd.DataFrame:
        logger.info("Loading Databento equity data...")
        return load_databento_equities(self._dir, start=start, end=end)

    def ensure_data(
        self, start: Optional[str], end: Optional[str], warmup_months: int
    ) -> None:
        if start and end:
            ensure_equity_data(
                output_dir=self._dir,
                start=start,
                end=end,
                warmup_months=warmup_months,
                symbol=self._symbol,
                raw_cache_dir=self._raw_dir,
                allow_download=self._allow_download,
            )
        else:
            logger.warning(
                "ensure_equity_data skipped: both start and end dates are required "
                "(got start=%r, end=%r)",
                start,
                end,
            )

    def get_source_name(self) -> str:
        return "databento"

    def should_trim_end(self) -> bool:
        return True


class _AlpacaProvider:
    """Provider for Alpaca CSV equity data."""

    def __init__(self, config: dict):
        data_cfg = config.get("data", {})
        symbol = resolve_underlying(config)
        self._dir = data_cfg.get("equities_dir", f"data/Alpaca/equities/{symbol}/5min")

    def load_equity_data(
        self, start: Optional[str], end: Optional[str]
    ) -> pd.DataFrame:
        logger.info("Loading equity data...")
        return load_cached_csvs(self._dir, start=start, end=end)

    def ensure_data(
        self, start: Optional[str], end: Optional[str], warmup_months: int
    ) -> None:
        pass

    def get_source_name(self) -> str:
        return "alpaca"

    def should_trim_end(self) -> bool:
        return True


class _ThetaDataProvider:
    _NOT_IMPLEMENTED_MSG = (
        "ThetaData equities loading is not implemented. "
        "src/data/thetadata_loader.py only provides ThetaDataOptionsLoader "
        "(options bars); there is no equities loader/downloader for ThetaData. "
        "Use data_source: databento, alpaca, or tv for equities, or implement "
        "an equities loader in src/data/thetadata_loader.py first."
    )

    def __init__(self, config: dict):
        data_cfg = config.get("data", {})
        symbol = resolve_underlying(config)
        self._dir = data_cfg.get(
            "thetadata_equities_dir", f"data/ThetaData/equities/{symbol}/5min"
        )
        self._raw_dir = data_cfg.get(
            "thetadata_raw_dir", f"data/ThetaData/equities/{symbol}/1min"
        )

    def load_equity_data(
        self, start: Optional[str], end: Optional[str]
    ) -> pd.DataFrame:
        logger.error(self._NOT_IMPLEMENTED_MSG)
        raise NotImplementedError(self._NOT_IMPLEMENTED_MSG)

    def ensure_data(
        self, start: Optional[str], end: Optional[str], warmup_months: int
    ) -> None:
        logger.error(self._NOT_IMPLEMENTED_MSG)
        raise NotImplementedError(self._NOT_IMPLEMENTED_MSG)

    def get_source_name(self) -> str:
        return "thetadata"

    def should_trim_end(self) -> bool:
        return True


class _TradingViewProvider:
    """Provider for TradingView CSV equity data."""

    def __init__(self, config: dict):
        data_cfg = config.get("data", {})
        symbol = resolve_underlying(config)
        self._dir = data_cfg.get("tv_equities_dir", f"data/TV/equities/{symbol}/5min")

    def load_equity_data(
        self, start: Optional[str], end: Optional[str]
    ) -> pd.DataFrame:
        logger.info("Loading TradingView data...")
        return load_tradingview_csv(self._dir, start=start, end=end)

    def ensure_data(
        self, start: Optional[str], end: Optional[str], warmup_months: int
    ) -> None:
        pass

    def get_source_name(self) -> str:
        return "tv"

    def should_trim_end(self) -> bool:
        return False


_SOURCE_ALIASES: dict[str, str] = {
    "databento": "databento",
    "db": "databento",
    "alpaca": "alpaca",
    "tv": "tv",
    "tradingview": "tv",
    "thetadata": "thetadata",
    "theta": "thetadata",
    "td": "thetadata",
}


def create_provider(config: dict) -> DataProviderProtocol:
    """Create a data provider from the given config.

    Reads ``config["data"]["data_source"]`` to select the provider.
    Accepted values: "databento", "db", "alpaca", "tv", "tradingview",
    "thetadata", "theta", "td".

    Raises ``ValueError`` for unknown sources.
    """
    source = config.get("data", {}).get("data_source")
    if not source:
        raise ValueError("Config missing data.data_source")
    key = _SOURCE_ALIASES.get(source)
    if key is None:
        raise ValueError(f"Unknown data source: {source!r}")
    providers = {
        "databento": _DatabentoProvider,
        "alpaca": _AlpacaProvider,
        "tv": _TradingViewProvider,
        "thetadata": _ThetaDataProvider,
    }
    return providers[key](config)
