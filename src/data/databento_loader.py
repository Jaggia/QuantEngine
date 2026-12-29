import glob as globmod
import logging
import os
import re
import time
import warnings
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from src.constants import DEFAULT_EOD_CUTOFF
from src.data.aggregator import OPEN_IS_LATE
from src.utils.market_calendar import filter_to_sessions, nyse_sessions

try:
    import databento as db
except ImportError:
    db = None


def _client(api_key):
    if db is None:
        raise ImportError("Install quantengine[providers] for downloads")
    return db.Historical(api_key)


logger = logging.getLogger(__name__)


OFF_GRID_MISLABEL_FRACTION = 0.25


MIN_BARS_FOR_CADENCE_CHECK = 50


def load_1m_csv(csv_path: str) -> pd.DataFrame:
    """Read a downloaded 1-min CSV, handling mixed DST offsets robustly."""
    df = pd.read_csv(csv_path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df


def aggregate_and_save_monthly(
    df_1m: pd.DataFrame,
    year: int,
    month: int,
    output_dir: str,
    symbol: str = "QQQ",
    eod_cutoff_time: str = DEFAULT_EOD_CUTOFF,
) -> str:
    from src.data.aggregator import aggregate_1m_to_5m

    df_5m = aggregate_1m_to_5m(df_1m, eod_cutoff_time=eod_cutoff_time)
    out_dir = os.path.join(output_dir, str(year))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{symbol}_5min_{year:04d}{month:02d}.csv")

    month_mask = df_5m.index.tz_localize(None).to_period("M") == pd.Period(
        f"{year:04d}-{month:02d}"
    )
    df_5m = df_5m[month_mask]

    if os.path.exists(out_path):
        write_utc = _csv_index_is_utc(out_path)
        try:
            existing = pd.read_csv(out_path, index_col=0)
            existing.index = pd.to_datetime(existing.index, utc=True).tz_convert(
                df_5m.index.tz
            )
            merged = pd.concat([existing, df_5m])

            merged = merged[~merged.index.duplicated(keep="last")]
            df_5m = merged.sort_index()
            if write_utc:
                df_5m.index = df_5m.index.tz_convert("UTC")
        except Exception as exc:
            logger.warning(
                "Could not merge with existing %s (%s) — overwriting with fresh slice",
                out_path,
                exc,
            )

    df_5m.to_csv(out_path)
    logger.info("%d 5-min bars → %s", len(df_5m), out_path)
    return out_path


def _csv_index_is_utc(path: str) -> bool:
    """True when an existing cache CSV stamps its index in UTC (+00:00 / Z)."""
    try:
        with open(path, "r") as fh:
            fh.readline()
            first = fh.readline().split(",")[0].strip()
    except OSError as exc:
        logger.warning("Could not sniff timestamp convention of %s (%s)", path, exc)
        return False
    return first.endswith("+00:00") or first.endswith("Z")


def merge_and_save_monthly_1m(
    df_1m: pd.DataFrame, year: int, month: int, cache_dir: str, symbol: str = "QQQ"
) -> str:
    out_dir = os.path.join(cache_dir, str(year))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{symbol}_1min_{year:04d}{month:02d}.csv")

    month_mask = df_1m.index.tz_localize(None).to_period("M") == pd.Period(
        f"{year:04d}-{month:02d}"
    )
    df_1m = df_1m[month_mask]

    if os.path.exists(out_path):
        try:
            existing = pd.read_csv(out_path, index_col=0)
            existing.index = pd.to_datetime(existing.index, utc=True).tz_convert(
                df_1m.index.tz
            )
            merged = pd.concat([existing, df_1m])
            merged = merged[~merged.index.duplicated(keep="last")]
            df_1m = merged.sort_index()
        except Exception as exc:
            logger.warning(
                "Could not merge with existing %s (%s) — overwriting with fresh slice",
                out_path,
                exc,
            )

    df_1m = df_1m.sort_index()
    df_1m.index = df_1m.index.tz_convert("UTC")
    df_1m.index.name = "timestamp"
    df_1m.to_csv(out_path)
    logger.info("%d 1-min bars → %s", len(df_1m), out_path)
    return out_path


def ensure_equity_data(
    output_dir: str,
    start: str,
    end: str,
    raw_cache_dir: str = "data/DataBento/equities/QQQ/1min",
    warmup_months: int = 3,
    symbol: str = "QQQ",
    eod_cutoff_time: str = DEFAULT_EOD_CUTOFF,
    allow_download: bool = False,
) -> None:
    """Ensure all monthly 5-min CSVs exist and cover the full requested date range.

    For each month in [start - warmup, end] that is missing or whose last bar
    is more than 3 days before the expected end, requires explicit opt-in to download the 1-min bars from
    Databento and re-aggregates to 5-min. No-ops when data is already complete.
    """
    start_dt = (pd.Timestamp(start) - pd.DateOffset(months=warmup_months)).replace(
        day=1
    )
    end_dt = pd.Timestamp(end)

    current = start_dt
    while current <= end_dt:
        year, month = current.year, current.month
        path = os.path.join(
            output_dir, str(year), f"{symbol}_5min_{year:04d}{month:02d}.csv"
        )

        month_end = current + pd.DateOffset(months=1) - pd.Timedelta(days=1)
        expected_last = min(month_end, end_dt)

        needs_download = False
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            logger.info("Missing equity file: %s", path)
            needs_download = True
        else:
            try:
                df_check = pd.read_csv(path, index_col=0)
                df_check.index = pd.to_datetime(df_check.index, utc=True).tz_convert(
                    "America/New_York"
                )
                last_bar = df_check.index[-1].date()

                if last_bar < (expected_last - pd.Timedelta(days=3)).date():
                    logger.info(
                        "Stale equity file %s: last bar %s, expected up to %s — re-downloading",
                        os.path.basename(path),
                        last_bar,
                        expected_last.date(),
                    )
                    needs_download = True
            except Exception as exc:
                logger.warning("Could not read %s (%s) — re-downloading", path, exc)
                needs_download = True

        if needs_download:
            if allow_download is not True:
                raise FileNotFoundError(
                    f"Missing or stale cache {path}. The run needs every month from "
                    f"{start_dt:%Y-%m} (including {warmup_months} warm-up months) to "
                    f"{end_dt:%Y-%m}. Set data.allow_download=true to authorize "
                    "billable downloads."
                )
            month_start_str = current.strftime("%Y-%m-%d")
            actual_end_str = expected_last.strftime("%Y-%m-%d")
            logger.info(
                "Downloading equity data: %s to %s", month_start_str, actual_end_str
            )
            csv_path = download_databento_equities(
                symbol=symbol,
                start=month_start_str,
                end=actual_end_str,
                cache_dir=raw_cache_dir,
            )
            df_1m = load_1m_csv(csv_path)
            aggregate_and_save_monthly(
                df_1m, year, month, output_dir, symbol, eod_cutoff_time
            )

        current += pd.DateOffset(months=1)


def _trim_to_window(
    df: pd.DataFrame, start: Optional[datetime], end: Optional[datetime]
) -> pd.DataFrame:
    """Trim a cached options frame to [start, end] rather than returning the
    whole cache file, which can hold more history than was asked for."""
    if df.empty:
        return df
    if start is not None:
        start_ts = pd.Timestamp(start)
        if start_ts.tz is None and df.index.tz is not None:
            start_ts = start_ts.tz_localize(df.index.tz)
        df = df[df.index >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end)
        if end_ts.tz is None and df.index.tz is not None:
            end_ts = end_ts.tz_localize(df.index.tz)
        df = df[df.index <= end_ts]
    return df


class DatabentoOptionsLoader:
    def __init__(
        self,
        api_key: Optional[str],
        cache_dir: str = "data/options/QQQ/1min/",
        underlying: str = "QQQ",
        allow_download: bool = False,
    ):
        self.client = _client(api_key) if api_key else None
        self.cache_dir = cache_dir
        self._underlying = underlying
        self.allow_download = allow_download is True
        may_download = self.allow_download and self.client is not None
        if not may_download and not os.path.isdir(cache_dir):
            raise FileNotFoundError(f"Databento option cache not found: {cache_dir}")

    def get_cache_path(self, symbol: str) -> str:

        safe_name = symbol.replace(" ", "_")
        return os.path.join(self.cache_dir, f"{safe_name}.csv")

    def get_contract_definition(
        self, ts: datetime, strike: float, expiry: datetime, option_type: str
    ):
        """
        Uses the 'definition' schema to find the exact instrument_id/symbol.
        This is low-cost and high-efficiency.
        """
        if not self.allow_download or self.client is None:
            raise PermissionError(
                "Contract lookup requires allow_download=True and an API key"
            )
        option_type = option_type.upper()
        if option_type not in ("C", "P"):
            raise ValueError(f"option_type must be 'C' or 'P', got {option_type!r}")
        logger.info(
            "Resolving symbol for %s %s expiring %s...",
            strike,
            option_type,
            expiry.date(),
        )

        data = self.client.timeseries.get_range(
            dataset="OPRA.PILLAR",
            symbols=f"{self._underlying}.OPT",
            schema="definition",
            stype_in="parent",
            start=ts.date().isoformat(),
            end=(ts.date() + timedelta(days=1)).isoformat(),
        )
        df = data.to_df()

        if "put_call" in df.columns:
            df["put_call"] = df["put_call"].astype(str).str.upper().str[0]
            valid = df["put_call"].isin({"C", "P"})
            if not valid.all():
                bad = df["put_call"][~valid].unique().tolist()
                logger.error("Unexpected put_call values after normalization: %s", bad)
                raise ValueError(
                    f"Unexpected put_call values after normalization: {bad}"
                )

        strike_col = df["strike_price"].copy()
        if not strike_col.empty and strike_col.abs().max() > 100_000:
            logger.debug("Detected nanodollar strike encoding — scaling by 1e-9")
            strike_col = strike_col / 1e9

        match = df[
            ((strike_col - float(strike)).abs() < 0.01)
            & (df["expiration"].dt.date == expiry.date())
            & (df["put_call"] == option_type)
        ]

        if match.empty:
            return None
        return match.iloc[0]["raw_symbol"]

    def _download_and_cache(
        self, symbol: str, start: datetime, end: datetime, cache_path: str
    ) -> pd.DataFrame:
        """Downloads 1-min OHLCV for ``symbol`` and overwrites its cache file.

        Only ever called when ``self.allow_download`` is True — the explicit,
        user-approved opt-in. Callers should not overwrite a broader existing
        cache with just this narrower window; ``load_option_bars`` handles
        that by trimming the *return value* to the requested window rather
        than trimming what gets written to disk.
        """
        os.makedirs(self.cache_dir, exist_ok=True)
        logger.info("Requesting from Databento: %s | %s → %s", symbol, start, end)
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                data = self.client.timeseries.get_range(
                    dataset="OPRA.PILLAR",
                    symbols=symbol,
                    schema="ohlcv-1m",
                    stype_in="raw_symbol",
                    start=start.isoformat(),
                    end=end.isoformat(),
                )
                df_new = data.to_df()
                df_new = df_new[~df_new.index.duplicated(keep="first")]

                if not isinstance(df_new.index, pd.DatetimeIndex):
                    df_new.index = pd.to_datetime(df_new.index, utc=True)
                if df_new.index.tz is None:
                    df_new.index = df_new.index.tz_localize("UTC").tz_convert(
                        "America/New_York"
                    )
                else:
                    df_new.index = df_new.index.tz_convert("America/New_York")
                logger.info(
                    "Downloaded %d rows for %s — saving to cache", len(df_new), symbol
                )
                df_new.to_csv(cache_path)
                return df_new
            except Exception as e:
                if attempt < max_retries:
                    wait = 5 * attempt
                    logger.warning(
                        "Databento API error for %s (attempt %d/%d): %s — retrying in %ds",
                        symbol,
                        attempt,
                        max_retries,
                        e,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        "Databento API error for %s after %d attempts: %s",
                        symbol,
                        max_retries,
                        e,
                    )
                    raise

    def load_option_bars(
        self, symbol: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        """
        Serves 1-min OHLCV for ``symbol`` from the local cache only, trimmed
        to [start, end]. Never downloads unless ``self.allow_download`` is
        True (see class docstring) — otherwise a cache gap raises instead of
        silently spending Databento credits mid-backtest.
        """
        cache_path = self.get_cache_path(symbol)
        logger.debug("Cache path: %s", cache_path)
        may_download = self.allow_download and self.client is not None

        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)

            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
            elif str(df.index.tz) != "America/New_York":
                df.index = df.index.tz_convert("America/New_York")
            df = df[~df.index.duplicated(keep="first")].sort_index()
            if df.empty:
                logger.info(
                    "Cache hit (empty) for %s — no market data available", symbol
                )
                return df
            cache_min, cache_max = df.index.min(), df.index.max()
            logger.debug("Cache exists: %s → %s", cache_min, cache_max)

            buf = pd.Timedelta(days=3)
            covers = (
                cache_min.date() <= (pd.Timestamp(start) + buf).date()
                and cache_max.date() >= (pd.Timestamp(end) - buf).date()
            )
            if covers:
                logger.info("Cache hit for %s (%d rows)", symbol, len(df))
                return _trim_to_window(df, start, end)
            if may_download:
                logger.info(
                    "Cache does not cover window (%s → %s) — downloading", start, end
                )
                return _trim_to_window(
                    self._download_and_cache(symbol, start, end, cache_path),
                    start,
                    end,
                )
            if self.client is None:
                logger.info(
                    "Cache for %s does not fully cover %s → %s, but no Databento client is available; "
                    "using partial cache only",
                    symbol,
                    start,
                    end,
                )
                return _trim_to_window(df, start, end)
            raise RuntimeError(
                f"Databento options cache for {symbol!r} does not cover "
                f"{start} → {end} (cache has {cache_min} → {cache_max}). "
                "Databento pulls are disabled without explicit consent — refusing "
                "to auto-download. Pre-warm the cache explicitly with "
                "your provider (or pass "
                "allow_download=True after pricing the pull with get_cost) "
                "before running this backtest."
            )

        if may_download:
            logger.info("No cache for %s — downloading from Databento", symbol)
            return _trim_to_window(
                self._download_and_cache(symbol, start, end, cache_path),
                start,
                end,
            )
        if self.client is None:
            logger.info("No cache for %s and no Databento client available", symbol)
            return pd.DataFrame()
        raise RuntimeError(
            f"No Databento options cache for {symbol!r} and Databento pulls "
            "are disabled without explicit consent — refusing to auto-download. "
            "Pre-warm the cache explicitly with "
            "your provider (or pass "
            "allow_download=True after pricing the pull with get_cost) "
            "before running this backtest."
        )


_BARE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _inclusive_api_end(end: str) -> str:
    """Databento `end` is exclusive: extend a bare YYYY-MM-DD end by one day.

    A bare date means midnight — an exclusive bound that contains no bars of
    its own day. Bare dates are the CLI convention, so the extension makes the
    caller-visible boundary inclusive. Anything else — a timestamp with a 'T',
    't', space or tab, or a non-string — is a deliberate exclusive bound and
    passes through unchanged.
    """
    if isinstance(end, str) and _BARE_DATE_RE.fullmatch(end):
        return (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
    return end


def download_databento_equities(
    symbol: str = "QQQ",
    start: str = "2000-01-03",
    end: str = "2000-01-04",
    cache_dir: str = "data/DataBento/equities/QQQ/1min",
) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, f"{symbol}_1min_{start}_to_{end}.csv")

    api_end = _inclusive_api_end(end)

    if os.path.exists(out_path):
        try:
            df = pd.read_csv(
                out_path,
                parse_dates=["timestamp"],
                index_col="timestamp",
                date_format="ISO8601",
            )
            if not df.empty:
                cache_min = df.index.min()
                cache_max = df.index.max()
                start_ts = pd.Timestamp(start, tz="America/New_York")
                end_ts = pd.Timestamp(end, tz="America/New_York")

                if cache_min.tz is None:
                    cache_min = cache_min.tz_localize("America/New_York")
                if cache_max.tz is None:
                    cache_max = cache_max.tz_localize("America/New_York")

                buf = pd.Timedelta(days=3)
                if cache_min <= start_ts + buf and cache_max >= end_ts - buf:
                    covered = True
                    if (
                        _BARE_DATE_RE.fullmatch(str(end))
                        and cache_max.date() < end_ts.date()
                    ):
                        try:
                            sess = nyse_sessions(str(end), str(end))
                            last_session = sess[-1] if sess else None
                        except ValueError:
                            last_session = None
                        if last_session is not None and not any(
                            d == last_session for d in {ts.date() for ts in df.index}
                        ):
                            covered = False
                            logger.info(
                                "Cache %s lacks the final session %s — re-downloading",
                                os.path.basename(out_path),
                                last_session,
                            )
                    if covered:
                        logger.info(
                            "Cache hit: %s (%d bars). Skipping download.",
                            out_path,
                            len(df),
                        )
                        return out_path
                logger.info(
                    "Cache %s does not cover %s → %s (has %s → %s) — re-downloading",
                    os.path.basename(out_path),
                    start,
                    end,
                    cache_min.date(),
                    cache_max.date(),
                )
        except Exception as exc:
            logger.warning(
                "Could not validate cache %s (%s) — re-downloading", out_path, exc
            )

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY env var not set")

    client = _client(api_key)
    logger.info(
        "Requesting %s ohlcv-1m from XNAS.ITCH (%s to %s, end exclusive)...",
        symbol,
        start,
        api_end,
    )

    data = client.timeseries.get_range(
        dataset="XNAS.ITCH",
        symbols=symbol,
        schema="ohlcv-1m",
        start=start,
        end=api_end,
    )

    raw_path = out_path + ".raw.csv"
    data.to_csv(raw_path)
    df = pd.read_csv(raw_path)
    os.remove(raw_path)

    if df.empty:
        raise RuntimeError(f"Databento returned no data for {symbol} {start}→{end}")

    ts_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df[ts_col] = pd.to_datetime(df[ts_col], format="ISO8601", utc=True)
    df = df.set_index(ts_col)
    df.index = df.index.tz_convert("America/New_York")
    df.index.name = "timestamp"

    df = df[df.index.dayofweek < 5]
    df = df.between_time("09:30", "16:00", inclusive="left")

    ohlcv_cols = [
        c for c in df.columns if c in ("open", "high", "low", "close", "volume")
    ]
    if not ohlcv_cols:
        logger.error("Available columns: %s", list(df.columns))
        raise RuntimeError("Could not find OHLCV columns in Databento output")
    df = df[ohlcv_cols]

    df.to_csv(out_path)
    logger.info("Saved %d bars to %s", len(df), out_path)
    return out_path


def _quarantine_off_grid_bars(
    df: "pd.DataFrame", interval_minutes: int = 5
) -> "pd.DataFrame":
    """Drop bars whose timestamp is not on the interval grid.

    An off-grid bar (e.g. 11:16 in a 5-minute series) is not an extra
    observation — it repeats price action already inside the 11:15 bucket, so
    those minutes enter every rolling indicator twice and the day can carry
    79-81 bars where at most 78 exist. The exact-timestamp dedup above cannot
    catch it because the timestamp really is distinct.

    Quarantined rather than tolerated: a silent double-count is a data-
    integrity failure that shows up as inflated indicator responsiveness, not
    as an error.
    """
    if df.empty or interval_minutes <= 0:
        return df

    minutes = df.index.minute + df.index.hour * 60
    on_grid = (minutes % interval_minutes) == 0
    n_off = int((~on_grid).sum())
    if n_off:
        offenders = df.index[~on_grid]
        logger.error(
            "Quarantined %d off-grid bar(s) not on the %d-minute grid "
            "(they double-count price action already inside the enclosing "
            "bucket): %s%s",
            n_off,
            interval_minutes,
            ", ".join(str(t) for t in offenders[:5]),
            " ..." if n_off > 5 else "",
        )
    return df[on_grid]


def _drop_foreign_ticker_files(cache_dir: str, files: list) -> list:
    if not files:
        return files

    prefixes = {}
    for f in files:
        prefixes.setdefault(os.path.basename(f).split("_")[0], []).append(f)

    parent = os.path.basename(os.path.dirname(os.path.normpath(cache_dir)))
    parent_is_ticker = bool(re.fullmatch(r"[A-Z][A-Z0-9.]{0,5}", parent))

    if parent_is_ticker and parent not in prefixes:
        raise ValueError(
            f"{cache_dir} holds no {parent} files — only "
            f"{', '.join(sorted(prefixes))}. Refusing to load another "
            f"instrument's bars as {parent}."
        )
    if len(prefixes) <= 1:
        return files

    ticker = (
        parent if parent in prefixes else max(prefixes, key=lambda p: len(prefixes[p]))
    )

    foreign = sorted(p for p in prefixes if p != ticker)
    logger.error(
        "Ignored %d misfiled file(s) under %s: %s. These belong to another "
        "instrument and would interleave foreign prices into the %s series.",
        sum(len(prefixes[p]) for p in foreign),
        cache_dir,
        ", ".join(f"{p} x{len(prefixes[p])}" for p in foreign),
        ticker,
    )
    return prefixes[ticker]


def _infer_interval_minutes(cache_dir: str) -> int:
    """Read the bar interval off the cache directory name.

    Layout is `.../<TICKER>/<interval>/...` where interval is `1min`, `5min`,
    or a variant like `1min_premarket`. Falling back to 5 preserves the
    historical default for directories that do not encode an interval.
    """
    name = os.path.basename(os.path.normpath(cache_dir))
    m = re.match(r"(\d+)min", name)
    return int(m.group(1)) if m else 5


def load_databento_equities(
    cache_dir: str = "data/DataBento/equities/QQQ/5min",
    start: str = None,
    end: str = None,
    interval_minutes: int = None,
) -> pd.DataFrame:
    if interval_minutes is None:
        interval_minutes = _infer_interval_minutes(cache_dir)

    all_files = sorted(
        set(globmod.glob(os.path.join(cache_dir, "*", "*.csv")))
        | set(globmod.glob(os.path.join(cache_dir, "*.csv")))
    )
    all_files = _drop_foreign_ticker_files(cache_dir, all_files)

    if not all_files:
        raise FileNotFoundError(
            f"No CSV files found in {cache_dir}/*/  — provide aggregated monthly CSVs"
        )

    frames = []
    for f in all_files:
        df = pd.read_csv(f, index_col=0)

        if not pd.api.types.is_datetime64_any_dtype(df.index):
            if "timestamp" in df.columns:
                df = df.set_index("timestamp")

            raw = df.index
            if raw.dtype == object:
                raw = pd.Index(raw.astype(str).str.strip())
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    parsed = pd.to_datetime(raw, errors="coerce", utc=False)
            except ValueError:
                parsed = None

            if (
                parsed is None
                or not isinstance(parsed, pd.DatetimeIndex)
                or parsed.dtype == object
            ):
                parsed = pd.to_datetime(raw, errors="coerce", utc=True)

            df.index = parsed

        if df.index.name is None:
            df.index.name = "timestamp"

        if df.index.isna().all():
            logger.warning("Skipped %s (all timestamps invalid)", os.path.basename(f))
            continue

        n_bad = int(df.index.isna().sum())
        if n_bad:
            raise ValueError(
                f"{os.path.basename(f)}: {n_bad} unparseable timestamp(s). "
                f"Refusing to drop them silently — check for a mixed "
                f"naive/timezone-aware timestamp column."
            )

        if df.index.tz is None:
            df.index = df.index.tz_localize("America/New_York")
        elif str(df.index.tz) != "America/New_York":
            df.index = df.index.tz_convert("America/New_York")

        ohlcv_cols = [
            c
            for c in df.columns
            if c in ["open", "high", "low", "close", "volume", OPEN_IS_LATE]
        ]
        if ohlcv_cols:
            df = df[ohlcv_cols]
            frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No valid OHLCV data found in {cache_dir}")

    frames = [f[~f.index.duplicated(keep="first")] for f in frames]

    combined = pd.concat(frames).sort_index()
    # Files written before the mark existed have no such column, so it is kept
    # apart from the copy comparison and restored after it.
    marks = combined.pop(OPEN_IS_LATE) if OPEN_IS_LATE in combined else None

    dup_mask = combined.index.duplicated(keep=False)
    if dup_mask.any():
        dups = combined[dup_mask]
        spread = dups.groupby(level=0).nunique(dropna=False)
        bad = spread.index[(spread > 1).any(axis=1)]
        if len(bad):
            raise ValueError(
                f"{len(bad)} timestamp(s) in {cache_dir} disagree on OHLCV across "
                f"copies — one is stale, and picking silently would depend on file "
                f"order. First: {', '.join(str(t) for t in bad[:3])}"
                f"{' ...' if len(bad) > 3 else ''}. Resolve with "
                f"a verified clean export."
            )
    combined = combined[~combined.index.duplicated(keep="first")]
    if marks is not None:
        combined[OPEN_IS_LATE] = combined.index.isin(marks.index[marks.eq(True)])

    if len(combined) >= MIN_BARS_FOR_CADENCE_CHECK and interval_minutes > 1:
        minutes = combined.index.hour * 60 + combined.index.minute
        off_grid = float((minutes % interval_minutes != 0).mean())
        if off_grid > OFF_GRID_MISLABEL_FRACTION:
            raise ValueError(
                f"{cache_dir}: {off_grid:.0%} of bars are off the "
                f"{interval_minutes}-minute grid. That is mislabeled data, not "
                f"noise — this looks like a finer series in a coarser tree. "
                f"Pass interval_minutes=... if the directory name is wrong."
            )

    combined = _quarantine_off_grid_bars(combined, interval_minutes=interval_minutes)

    if len(combined) >= MIN_BARS_FOR_CADENCE_CHECK:
        gaps = combined.index.to_series().diff().dt.total_seconds().div(60)
        modal = gaps[gaps > 0].mode()
        if len(modal) and modal.iloc[0] != interval_minutes:
            raise ValueError(
                f"{cache_dir} has a {modal.iloc[0]:g}-minute modal cadence but its "
                f"path says {interval_minutes}-minute. Refusing to load: pass "
                f"interval_minutes=... explicitly if the directory name is wrong."
            )

    combined = filter_to_sessions(combined)

    if start:
        start_ts = pd.Timestamp(start, tz="America/New_York")
        combined = combined[combined.index >= start_ts]
    if end:
        end_ts = pd.Timestamp(end, tz="America/New_York") + pd.Timedelta(days=1)
        combined = combined[combined.index < end_ts]

    logger.info(
        "Loaded %d Databento equity bars from %d files", len(combined), len(all_files)
    )
    return combined
