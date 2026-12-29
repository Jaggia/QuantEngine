import glob
import logging
import os
import pandas as pd
from typing import Optional

logger = logging.getLogger(__name__)


def _prints(df: pd.DataFrame) -> pd.DataFrame:
    """Traded minutes only, in New York time order.

    ThetaData writes a row for every minute; one without a trade has empty or
    zero prices and is not a print.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    elif str(df.index.tz) != "America/New_York":
        df.index = df.index.tz_convert("America/New_York")
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df[~df.index.duplicated(keep="first")].sort_index()


class ThetaDataOptionsLoader:
    def __init__(
        self,
        cache_dir: str = "data/ThetaData/options/QQQ/1min",
        underlying: str = "QQQ",
        preloaded: dict = None,
    ):
        self.cache_dir = cache_dir
        self._underlying = underlying
        self._mem_cache: dict = preloaded or {}
        self.preload_count = len(self._mem_cache)
        if not preloaded and not os.path.isdir(cache_dir):
            raise FileNotFoundError(f"ThetaData option cache not found: {cache_dir}")

    @classmethod
    def preload_all(
        cls,
        cache_dir: str = "data/ThetaData/options/QQQ/1min",
        underlying: str = "QQQ",
        max_parse_error_ratio: float = 0.01,
    ) -> "ThetaDataOptionsLoader":
        inst = cls(cache_dir=cache_dir, underlying=underlying)
        csv_paths = sorted(glob.glob(os.path.join(cache_dir, "*.csv")))
        loaded = 0
        empty_skipped = 0
        parse_error_skipped = 0
        for path in csv_paths:
            key = os.path.basename(path).replace(".csv", "")
            try:
                df = pd.read_csv(path, index_col=0)
            except Exception as e:
                parse_error_skipped += 1
                logger.warning(
                    "preload_all: failed to parse %s (%s: %s)",
                    path,
                    type(e).__name__,
                    e,
                )
                continue
            if df.empty:
                empty_skipped += 1
                logger.debug("preload_all: %s is empty, skipping", path)
                continue

            df = _prints(df)
            if df.empty:
                empty_skipped += 1
                logger.debug("preload_all: %s has no trades, skipping", path)
                continue
            inst._mem_cache[key] = df
            loaded += 1

        total = len(csv_paths)
        if total > 0 and (parse_error_skipped / total) > max_parse_error_ratio:
            ratio = parse_error_skipped / total
            msg = (
                f"preload_all: {parse_error_skipped}/{total} CSV files "
                f"({ratio:.1%}) in {cache_dir} failed to parse — exceeds the "
                f"{max_parse_error_ratio:.0%} threshold. See the WARNING log "
                f"lines above for the specific files and exceptions."
            )
            logger.error(msg)
            raise RuntimeError(msg)

        inst.preload_count = loaded
        logger.info(
            "Pre-loaded %d option contracts into memory (%d empty, %d parse-error skipped) from %s",
            loaded,
            empty_skipped,
            parse_error_skipped,
            cache_dir,
        )
        return inst

    def get_cache_path(self, symbol: str) -> str:
        """Convert OCC symbol (space-padded) to ThetaData cache filename."""

        safe_name = symbol.replace(" ", "_")
        return os.path.join(self.cache_dir, f"{safe_name}.csv")

    def load_option_bars(self, symbol: str, start, end) -> pd.DataFrame:
        """Load cached 1-min OHLCV bars for a single option contract.

        Returns DataFrame with tz-aware (America/New_York) DatetimeIndex,
        or empty DataFrame if no data available.

        If preload_all() was called, reads from in-memory cache (no disk I/O).
        Otherwise falls back to disk read.
        """

        safe_name = symbol.replace(" ", "_")
        if safe_name in self._mem_cache:
            df = self._mem_cache[safe_name].copy()
        else:
            cache_path = self.get_cache_path(symbol)
            if not os.path.exists(cache_path):
                logger.debug("No ThetaData cache for %s", symbol.strip())
                return pd.DataFrame()
            try:
                df = pd.read_csv(cache_path, index_col=0)
            except Exception as e:
                logger.warning("Failed to read ThetaData cache %s: %s", cache_path, e)
                return pd.DataFrame()
            if df.empty:
                logger.debug("ThetaData cache empty for %s", symbol.strip())
                return pd.DataFrame()

            df = _prints(df)

        if start is not None:
            start_ts = pd.Timestamp(start)
            if start_ts.tz is None:
                start_ts = start_ts.tz_localize(df.index.tz)
            df = df[df.index >= start_ts]
        if end is not None:
            end_ts = pd.Timestamp(end)
            if end_ts.tz is None:
                end_ts = end_ts.tz_localize(df.index.tz)
            df = df[df.index <= end_ts]

        if df.empty:
            logger.debug("ThetaData cache has no data in window for %s", symbol.strip())

        return df

    def get_contract_definition(self, ts, strike, expiry, option_type):
        """Not needed for ThetaData — contract symbols are built from strike selector."""
        return None
