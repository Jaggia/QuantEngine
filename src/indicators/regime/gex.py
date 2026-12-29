"""Gamma Exposure (GEX) indicator.

Computes net dealer gamma exposure from per-strike open interest and gamma.

GEX = Σ(call_OI × call_Γ × 100 × S²) − Σ(put_OI × put_Γ × 100 × S²)

Positive GEX → dealers long gamma → mean-reversion regime (price pins to strikes).
Negative GEX → dealers short gamma → momentum regime (moves accelerate).

Uses EOD greeks from ThetaData (T-1 snapshot) and overnight OI.
The GEX sign is stable across intraday time scaling — only magnitudes shift.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CATEGORY = "regime"


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data" / "ThetaData"


def _find_prior_file(
    data_dir: Path | None,
    expiration: str,
    subdir: str,
    ticker: str = "QQQ",
) -> str | None:
    """Find the most recent CSV file with date < expiration in subdir/{ticker}/.

    Used as a Monday fallback when the expiration file has no pre-expiration
    snapshots (common for 0-DTE Mondays where the option chain only exists
    on the expiration day itself).
    """
    directory = (Path(data_dir) if data_dir else _DEFAULT_DATA_DIR) / subdir / ticker
    if not directory.exists():
        return None
    prior_files = sorted(f.stem for f in directory.glob("*.csv") if f.stem < expiration)
    return prior_files[-1] if prior_files else None


def _load_oi_csv(
    expiration: str,
    data_dir: Path | None = None,
    ticker: str = "QQQ",
) -> pd.DataFrame | None:
    """Load cached OI CSV for a given expiration.

    Expected columns: date/expiration, strike, right, open_interest
    """
    data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    path = data_dir / "oi" / ticker / f"{expiration}.csv"
    if not path.exists():
        logger.debug("OI file not found: %s", path)
        return None
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        logger.warning("Failed to read OI file %s: %s", path, e)
        return None


def _load_greeks_csv(
    expiration: str,
    data_dir: Path | None = None,
    ticker: str = "QQQ",
) -> pd.DataFrame | None:
    """Load cached EOD greeks CSV for a given expiration.

    Expected columns: date, strike, right, gamma, underlying_price, ...
    """
    data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    path = data_dir / "greeks" / ticker / f"{expiration}.csv"
    if not path.exists():
        logger.debug("Greeks file not found: %s", path)
        return None
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        logger.warning("Failed to read greeks file %s: %s", path, e)
        return None


def compute_gex_for_expiration(
    expiration: str,
    data_dir: Path | None = None,
    ticker: str = "QQQ",
) -> dict | None:
    """Compute GEX profile for a single expiration date.

    Uses the most recent EOD greeks snapshot before expiration (T-1 gamma)
    and the matching OI snapshot.

    Returns
    -------
    dict with keys:
        net_gex: float — total net GEX in dollars (positive = long gamma)
        gamma_flip: float | None — strike where cumulative GEX (summed from the
            lowest strike) changes sign; the one nearest spot when there are several
        call_wall: float | None — strike with highest call GEX
        put_wall: float | None — strike with highest put GEX (most negative)
        spot: float — underlying price used in calculation
        n_strikes: int — number of strikes with nonzero contribution
        date_used: str — the date of the EOD snapshot used (YYYY-MM-DD)
    """
    oi_df = _load_oi_csv(expiration, data_dir, ticker)
    greeks_df = _load_greeks_csv(expiration, data_dir, ticker)

    if oi_df is None or greeks_df is None:
        return None

    oi_df = _normalize_oi_columns(oi_df)
    greeks_df = _normalize_greeks_columns(greeks_df)

    greeks_df = _filter_valid_greeks(greeks_df, expiration)

    is_proxy = False

    if greeks_df.empty:
        prior_date = _find_prior_file(data_dir, expiration, "greeks", ticker)
        if prior_date is None:
            logger.debug("No valid greeks for %s (no prior file found)", expiration)
            return None

        logger.info(
            "Proxy fallback for %s: using prior file %s",
            expiration,
            prior_date,
        )
        greeks_proxy = _load_greeks_csv(prior_date, data_dir, ticker)
        oi_proxy = _load_oi_csv(prior_date, data_dir, ticker)
        if greeks_proxy is None or oi_proxy is None:
            logger.debug(
                "Proxy file %s missing greeks or OI for %s", prior_date, expiration
            )
            return None

        greeks_df = _normalize_greeks_columns(greeks_proxy)
        oi_df = _normalize_oi_columns(oi_proxy)
        is_proxy = True

    greeks_df["date_str"] = greeks_df["date_col"].astype(str)
    latest_date = greeks_df["date_str"].max()
    greeks_latest = greeks_df[greeks_df["date_str"] == latest_date].copy()

    oi_df = _filter_valid_greeks(oi_df, expiration)
    if oi_df.empty:
        logger.debug("No valid OI rows for %s after filtering", expiration)
        return None

    if "date_col" in oi_df.columns:
        oi_df["date_str"] = oi_df["date_col"].astype(str)

        latest_oi_date = oi_df["date_str"].max()
        oi_latest = oi_df[oi_df["date_str"] == latest_oi_date].copy()
    else:
        oi_latest = oi_df.copy()

    merged = _merge_oi_greeks(oi_latest, greeks_latest)
    if merged.empty:
        logger.debug("No matching strikes after merge for %s", expiration)
        return None

    spot = _extract_spot(greeks_latest)
    if spot is None or spot <= 0:
        logger.warning("No valid spot for %s, skipping", expiration)
        return None

    merged["gex"] = 0.0
    calls = merged[merged["right"] == "C"].copy()
    puts = merged[merged["right"] == "P"].copy()

    if not calls.empty:
        calls["gex"] = (
            calls["open_interest"].fillna(0)
            * calls["gamma"].fillna(0).abs()
            * 100
            * spot**2
        )
    if not puts.empty:
        puts["gex"] = (
            -1.0
            * puts["open_interest"].fillna(0)
            * puts["gamma"].fillna(0).abs()
            * 100
            * spot**2
        )

    all_gex = pd.concat([calls, puts], ignore_index=True)

    strike_gex = all_gex.groupby("strike")["gex"].sum().sort_index()

    net_gex = float(strike_gex.sum())

    cumsum = strike_gex.cumsum()
    sign_changes = np.where(np.diff(np.sign(cumsum.values)))[0]
    if len(sign_changes) > 0:
        flips = strike_gex.index[sign_changes].astype(float)
        gamma_flip = float(min(flips, key=lambda strike: abs(strike - spot)))
    else:
        gamma_flip = None

    call_wall = (
        float(calls.groupby("strike")["gex"].sum().idxmax())
        if not calls.empty
        else None
    )

    put_gex_by_strike = (
        puts.groupby("strike")["gex"].sum()
        if not puts.empty
        else pd.Series(dtype=float)
    )
    put_wall = (
        float(put_gex_by_strike.idxmin()) if not put_gex_by_strike.empty else None
    )

    return {
        "net_gex": net_gex,
        "gamma_flip": gamma_flip,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "spot": spot,
        "n_strikes": int((merged["open_interest"] > 0).sum()),
        "date_used": latest_date,
        "source": "proxy" if is_proxy else "direct",
    }


def compute_gex(
    df: pd.DataFrame,
    ticker: str = "QQQ",
    data_dir: Path | None = None,
) -> pd.Series:
    """Compute daily GEX aligned to the input bar DataFrame.

    For each trading day in df, looks up the 0-DTE expiration (same-day expiry),
    loads cached OI + EOD greeks, computes net GEX, and forward-fills to 5-min bars.

    Parameters
    ----------
    df : DataFrame with 5-min OHLCV bars (tz-aware or tz-naive DatetimeIndex)
    ticker : equity ticker (default QQQ)
    data_dir : path to ThetaData cache root (default: project_root/data/ThetaData)

    Returns
    -------
    pd.Series : net GEX aligned to df index (constant within day).
        Positive = dealers long gamma (mean-reversion regime).
        Negative = dealers short gamma (momentum regime).
        NaN where data is unavailable.
    """

    if df.index.tz is not None:
        dates = df.index.tz_convert("US/Eastern").normalize()
    else:
        dates = df.index.normalize()

    unique_dates = dates.unique()
    gex_by_date: dict[str, float] = {}

    for d in unique_dates:
        d_str = d.strftime("%Y-%m-%d")
        result = compute_gex_for_expiration(d_str, data_dir, ticker)
        if result is not None:
            gex_by_date[d_str] = result["net_gex"]
        else:
            gex_by_date[d_str] = np.nan

    date_strs = dates.strftime("%Y-%m-%d")
    gex_series = pd.Series(
        [gex_by_date.get(d, np.nan) for d in date_strs],
        index=df.index,
        name="gex",
    )

    n_valid = gex_series.notna().groupby(date_strs).first().sum()
    n_total = len(unique_dates)
    logger.info(
        "GEX computed: %d/%d days have data (%.1f%% coverage)",
        n_valid,
        n_total,
        100 * n_valid / n_total if n_total else 0,
    )

    return gex_series


def compute_gex_zscore(
    gex_series: pd.Series,
    window_days: int = 60,
    min_periods: int = 10,
) -> pd.Series:
    """Compute rolling Z-score of GEX: (GEX_t - mu_60d) / sigma_60d.

    Operates on daily unique values to avoid intraday bar count distortion.
    """
    if gex_series.empty:
        return pd.Series(index=gex_series.index, name="gex_zscore", dtype=float)

    if hasattr(gex_series.index, "tz") and gex_series.index.tz is not None:
        dates = gex_series.index.tz_convert("US/Eastern").strftime("%Y-%m-%d")
    else:
        dates = gex_series.index.strftime("%Y-%m-%d")

    daily_df = (
        pd.DataFrame({"date": dates, "gex": gex_series.values})
        .drop_duplicates(subset=["date"])
        .set_index("date")
    )

    rolling_mean = (
        daily_df["gex"].rolling(window=window_days, min_periods=min_periods).mean()
    )
    rolling_std = (
        daily_df["gex"].rolling(window=window_days, min_periods=min_periods).std()
    )

    daily_z = (daily_df["gex"] - rolling_mean) / rolling_std.replace(0, np.nan)
    date_to_z = daily_z.to_dict()

    return pd.Series(
        [date_to_z.get(d, np.nan) for d in dates],
        index=gex_series.index,
        name="gex_zscore",
    )


def compute_gex_percentile(
    gex_series: pd.Series,
    window_days: int = 60,
    min_periods: int = 10,
) -> pd.Series:
    """Compute 60-day rolling percentile rank of GEX (in [0.0, 1.0])."""
    if gex_series.empty:
        return pd.Series(index=gex_series.index, name="gex_percentile", dtype=float)

    if hasattr(gex_series.index, "tz") and gex_series.index.tz is not None:
        dates = gex_series.index.tz_convert("US/Eastern").strftime("%Y-%m-%d")
    else:
        dates = gex_series.index.strftime("%Y-%m-%d")

    daily_df = (
        pd.DataFrame({"date": dates, "gex": gex_series.values})
        .drop_duplicates(subset=["date"])
        .set_index("date")
    )

    def _pct_rank(window_vals):
        if len(window_vals) < min_periods:
            return np.nan
        s = pd.Series(window_vals)
        return float(s.rank(pct=True).iloc[-1])

    daily_pct = (
        daily_df["gex"]
        .rolling(window=window_days, min_periods=min_periods)
        .apply(_pct_rank, raw=False)
    )
    date_to_pct = daily_pct.to_dict()

    return pd.Series(
        [date_to_pct.get(d, np.nan) for d in dates],
        index=gex_series.index,
        name="gex_percentile",
    )


def compute_gex_normalized(
    gex_series: pd.Series,
    spot_series: pd.Series,
    shares_outstanding: float = 3.9e9,
) -> pd.Series:
    """Compute relative market cap normalized GEX: Net GEX / (Spot * Shares Outstanding)."""
    denom = spot_series * shares_outstanding
    norm = gex_series / denom.replace(0, np.nan)
    norm.name = "gex_norm"
    return norm


def _normalize_oi_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    drop_cols = [c for c in ("ms_of_day", "timestamp") if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    if "date" in df.columns:
        df["date_col"] = df["date"]
    elif "expiration" in df.columns:
        df["date_col"] = df["expiration"]
    else:
        df["date_col"] = "unknown"
    if "right" in df.columns:
        df["right"] = df["right"].astype(str).str.upper().str[0]
    return df


def _normalize_greeks_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "date" in df.columns:
        df["date_col"] = df["date"]
    elif "expiration" in df.columns:
        df["date_col"] = df["expiration"]
    else:
        df["date_col"] = "unknown"
    if "right" in df.columns:
        df["right"] = df["right"].astype(str).str.upper().str[0]
    return df


def _filter_valid_greeks(df: pd.DataFrame, expiration: str) -> pd.DataFrame:
    """Filter out same-day and post-expiration rows to prevent lookahead bias.

    Returns ONLY rows with date_col < expiration (strict T-1 or earlier).
    If no prior-day data exists, returns empty DataFrame — caller handles NaN.
    """
    if "date_col" not in df.columns:
        return df
    mask = df["date_col"].astype(str) < expiration
    filtered = df[mask].copy()
    if filtered.empty:
        logger.warning(
            "No pre-expiration greeks for %s — returning empty (lookahead prevented)",
            expiration,
        )
    return filtered


def _merge_oi_greeks(
    oi: pd.DataFrame,
    greeks: pd.DataFrame,
) -> pd.DataFrame:
    """Merge OI and greeks on (strike, right)."""

    for d in (oi, greeks):
        if "strike" in d.columns:
            d["strike"] = pd.to_numeric(d["strike"], errors="coerce")
    oi["strike"] = oi["strike"].astype(float)
    greeks["strike"] = greeks["strike"].astype(float)

    merged = pd.merge(
        greeks[["strike", "right", "gamma", "underlying_price"]]
        if "underlying_price" in greeks.columns
        else greeks[["strike", "right", "gamma"]],
        oi[["strike", "right", "open_interest"]],
        on=["strike", "right"],
        how="inner",
    )
    merged["open_interest"] = pd.to_numeric(
        merged["open_interest"], errors="coerce"
    ).fillna(0)
    merged["gamma"] = pd.to_numeric(merged["gamma"], errors="coerce").fillna(0)
    return merged


def _extract_spot(greeks_df: pd.DataFrame) -> float | None:
    """Extract underlying price from greeks DataFrame."""
    for col in ("underlying_price", "spot", "close", "underlying"):
        if col in greeks_df.columns:
            vals = pd.to_numeric(greeks_df[col], errors="coerce").dropna()
            if not vals.empty:
                return float(vals.iloc[0])
    return None
