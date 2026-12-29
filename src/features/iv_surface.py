from __future__ import annotations

import logging
from datetime import date, time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.constants import DEFAULT_RISK_FREE_RATE
from src.data.nbbo_quote_loader import parse_expiration_dates
from src.options.greeks import compute_greeks
from src.options.option_pricer import implied_vol
from src.utils.market_calendar import filter_to_sessions, get_session_close

logger = logging.getLogger(__name__)


TENORS: tuple[int, ...] = (0, 2, 3, 4, 5)
TARGET_DELTA = 0.25
MINUTE_START = time(9, 31)
MINUTE_END = time(15, 59)
MINUTES_PER_YEAR = 365.0 * 24 * 60
NY = "America/New_York"

RAW_COLUMNS = [
    "symbol",
    "expiration",
    "strike",
    "right",
    "timestamp",
    "bid_size",
    "bid_exchange",
    "bid",
    "bid_condition",
    "ask_size",
    "ask_exchange",
    "ask",
    "ask_condition",
]

OUTPUT_COLUMNS = [
    "session",
    "minute",
    "tenor_dte",
    "expiry",
    "spot",
    "t_years",
    "atm_strike",
    "iv_atm",
    "iv_atm_c",
    "iv_atm_p",
    "iv_call_25d",
    "k_call_25d",
    "absdelta_call_25d",
    "iv_put_25d",
    "k_put_25d",
    "absdelta_put_25d",
    "atm_bid_c",
    "atm_ask_c",
    "atm_bid_p",
    "atm_ask_p",
    "atm_size_bid_c",
    "atm_size_ask_c",
    "atm_size_bid_p",
    "atm_size_ask_p",
    "atm_size_bid",
    "atm_size_ask",
    "atm_halfspread_pct",
    "n_strikes",
    "n_quotes",
    "n_iv_attempt",
    "n_iv_fail",
    "n_iv_fail_near",
    "wing_edge_c",
    "wing_edge_p",
]


NEAR_ATM_BAND = 0.02


def years_to_expiry(ts: pd.Timestamp, expiry_close: pd.Timestamp) -> float:
    return max((expiry_close - ts).total_seconds() / 60.0, 0.0) / MINUTES_PER_YEAR


def expiry_close_ts(expiry: date) -> pd.Timestamp:
    """The session close on the expiry date: 16:00 ET, or earlier on a half day."""
    return get_session_close(expiry)


def nearest_atm_strike(strikes: np.ndarray, spot: float) -> float:
    """The listed strike closest to spot. NaN if there are no strikes."""
    strikes = np.asarray(strikes, dtype=float)
    if strikes.size == 0:
        return float("nan")
    return float(strikes[int(np.argmin(np.abs(strikes - spot)))])


def solve_iv(
    mid: float,
    spot: float,
    strike: float,
    t_years: float,
    right: str,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> float:
    """Implied vol from a mid quote, or NaN when no real IV exists.

    `implied_vol` returns None at/below the zero-vol price and raises ValueError outside the
    bisection bracket; both are ordinary data conditions on a wide or stale quote.
    """
    if (
        not np.isfinite(mid)
        or not np.isfinite(spot)
        or mid <= 0
        or spot <= 0
        or t_years <= 0
    ):
        return float("nan")
    try:
        iv = implied_vol(mid, spot, strike, t_years, r, right)
    except ValueError:
        logger.debug(
            "IV outside BS range: K=%s right=%s mid=%s spot=%s T=%s",
            strike,
            right,
            mid,
            spot,
            t_years,
        )
        return float("nan")
    return float("nan") if iv is None else float(iv)


def abs_delta(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    right: str,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> float:
    """|delta| of a contract at a given IV. NaN in, NaN out."""
    if not np.isfinite(iv) or iv <= 0 or t_years <= 0:
        return float("nan")
    return abs(compute_greeks(spot, strike, t_years, iv, r, right)["delta"])


def quote_anomalies(raw: pd.DataFrame) -> dict[str, int]:
    """Counts of unusable NBBO rows, reported rather than silently dropped."""
    if raw.empty:
        return {"n_raw": 0, "n_crossed": 0, "n_missing": 0, "n_zero_bid": 0}
    bid = pd.to_numeric(raw["bid"], errors="coerce")
    ask = pd.to_numeric(raw["ask"], errors="coerce")
    missing = bid.isna() | ask.isna()
    both = ~missing
    return {
        "n_raw": int(len(raw)),
        "n_crossed": int((both & (ask < bid)).sum()),
        "n_missing": int(missing.sum()),
        "n_zero_bid": int((both & (bid <= 0)).sum()),
    }


def select_expiry(raw: pd.DataFrame, expiry: date) -> pd.DataFrame:
    """Rows of an NBBO file whose `expiration` is `expiry`.

    A frame without an `expiration` column, or an empty one, is returned unchanged.
    Expiration values may be ISO dates, YYYYMMDD strings or integers, or timestamps;
    any other value raises ValueError (see `parse_expiration_dates`).
    """
    if raw.empty or "expiration" not in raw.columns:
        return raw
    keep = parse_expiration_dates(raw["expiration"]) == expiry
    if keep.all():
        return raw
    return raw.loc[keep]


def prepare_quotes(raw: pd.DataFrame, expiry: date | None = None) -> pd.DataFrame:
    """Normalise an NBBO file into the columns the surface needs.

    Keeps only two-sided, positive, non-crossed quotes stamped 09:31-15:59 New York.
    Adds `minute` (tz-aware NY), `right` in {C, P} and `mid`.

    With `expiry`, only rows for that expiry are kept (see `select_expiry`). Without
    it, every row is used, so a file holding several expirations would mix their
    prices; a warning is logged when the `expiration` column has more than one value.
    """
    cols = ["minute", "strike", "right", "bid", "ask", "bid_size", "ask_size", "mid"]
    if expiry is not None:
        raw = select_expiry(raw, expiry)
    elif "expiration" in raw.columns and raw["expiration"].nunique(dropna=False) > 1:
        logger.warning(
            "prepare_quotes: %d distinct expiration values and no expiry given; "
            "their quotes will be mixed",
            raw["expiration"].nunique(dropna=False),
        )
    if raw.empty:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(
        {
            "minute": pd.to_datetime(
                raw["timestamp"], utc=True, format="mixed"
            ).dt.tz_convert(NY),
            "strike": pd.to_numeric(raw["strike"], errors="coerce"),
            "right": raw["right"].astype(str).str.upper().str[0],
            "bid": pd.to_numeric(raw["bid"], errors="coerce"),
            "ask": pd.to_numeric(raw["ask"], errors="coerce"),
            "bid_size": pd.to_numeric(raw["bid_size"], errors="coerce"),
            "ask_size": pd.to_numeric(raw["ask_size"], errors="coerce"),
        }
    )
    t = df["minute"].dt.time
    keep = (
        df["bid"].notna()
        & df["ask"].notna()
        & df["strike"].notna()
        & (df["bid"] > 0)
        & (df["ask"] >= df["bid"])
        & (t >= MINUTE_START)
        & (t <= MINUTE_END)
        & df["right"].isin(["C", "P"])
    )
    df = df.loc[keep].copy()
    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    df.index = pd.DatetimeIndex(df["minute"]).rename(None)
    df = filter_to_sessions(df)
    return df[cols].sort_values(["minute", "strike", "right"], ignore_index=True)


def _wing(
    side: pd.DataFrame, target: float = TARGET_DELTA
) -> tuple[float, float, float, bool]:
    """(iv, strike, |delta|, at_edge) of the contract whose |delta| is nearest `target`.

    `at_edge` is True when that contract is the lowest or highest strike quoted for this
    right — when the input quote chain covers a bounded strike range around ATM, a
    wide-IV day's target-delta wing can lie outside the chain and the nearest available
    strike is a bound, not a match. Consumers should drop or flag those rows.
    """
    usable = side[np.isfinite(side["absdelta"].to_numpy())]
    if usable.empty:
        return float("nan"), float("nan"), float("nan"), False
    row = usable.iloc[int(np.argmin(np.abs(usable["absdelta"].to_numpy() - target)))]
    quoted = side["strike"].to_numpy()
    at_edge = bool(row["strike"] in (quoted.min(), quoted.max()))
    return float(row["iv"]), float(row["strike"]), float(row["absdelta"]), at_edge


def minute_row(minute_quotes: pd.DataFrame, spot: float, t_years: float) -> dict:
    """One surface row from one minute's chain. `minute_quotes` must carry iv/absdelta."""
    strikes = minute_quotes["strike"].unique()
    atm = nearest_atm_strike(strikes, spot)
    atm_rows = minute_quotes[minute_quotes["strike"] == atm]
    call = atm_rows[atm_rows["right"] == "C"]
    put = atm_rows[atm_rows["right"] == "P"]

    def _one(frame: pd.DataFrame, col: str) -> float:
        return float(frame.iloc[0][col]) if len(frame) else float("nan")

    iv_c, iv_p = _one(call, "iv"), _one(put, "iv")
    bid_c, ask_c = _one(call, "bid"), _one(call, "ask")
    bid_p, ask_p = _one(put, "bid"), _one(put, "ask")
    sb_c, sa_c = _one(call, "bid_size"), _one(call, "ask_size")
    sb_p, sa_p = _one(put, "bid_size"), _one(put, "ask_size")

    with np.errstate(invalid="ignore"):
        halfspread = np.nanmean(
            [
                (ask_c - bid_c) / 2.0 / ((ask_c + bid_c) / 2.0)
                if np.isfinite(bid_c) and (ask_c + bid_c) > 0
                else np.nan,
                (ask_p - bid_p) / 2.0 / ((ask_p + bid_p) / 2.0)
                if np.isfinite(bid_p) and (ask_p + bid_p) > 0
                else np.nan,
            ]
        )

    iv_call_25, k_call_25, d_call_25, edge_c = _wing(
        minute_quotes[minute_quotes["right"] == "C"]
    )
    iv_put_25, k_put_25, d_put_25, edge_p = _wing(
        minute_quotes[minute_quotes["right"] == "P"]
    )
    n_attempt = int(len(minute_quotes))
    failed = ~np.isfinite(minute_quotes["iv"].to_numpy())
    n_fail = int(failed.sum())
    near = np.abs(minute_quotes["strike"].to_numpy() / spot - 1.0) <= NEAR_ATM_BAND
    n_fail_near = int((failed & near).sum())

    return {
        "spot": float(spot),
        "t_years": float(t_years),
        "atm_strike": atm,
        "iv_atm": float(np.nanmean([iv_c, iv_p]))
        if np.isfinite([iv_c, iv_p]).any()
        else float("nan"),
        "iv_atm_c": iv_c,
        "iv_atm_p": iv_p,
        "iv_call_25d": iv_call_25,
        "k_call_25d": k_call_25,
        "absdelta_call_25d": d_call_25,
        "iv_put_25d": iv_put_25,
        "k_put_25d": k_put_25,
        "absdelta_put_25d": d_put_25,
        "atm_bid_c": bid_c,
        "atm_ask_c": ask_c,
        "atm_bid_p": bid_p,
        "atm_ask_p": ask_p,
        "atm_size_bid_c": sb_c,
        "atm_size_ask_c": sa_c,
        "atm_size_bid_p": sb_p,
        "atm_size_ask_p": sa_p,
        "atm_size_bid": float(np.nanmean([sb_c, sb_p])),
        "atm_size_ask": float(np.nanmean([sa_c, sa_p])),
        "atm_halfspread_pct": float(halfspread),
        "n_strikes": int(len(strikes)),
        "n_quotes": n_attempt,
        "n_iv_attempt": n_attempt,
        "n_iv_fail": n_fail,
        "n_iv_fail_near": n_fail_near,
        "wing_edge_c": edge_c,
        "wing_edge_p": edge_p,
    }


def build_tenor_frame(
    quotes: pd.DataFrame,
    spot_by_minute: pd.Series,
    *,
    session: date,
    expiry: date,
    tenor_dte: int,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """The surface rows for one (session, expiry) chain.

    `quotes` is the output of `prepare_quotes`; `spot_by_minute` maps each quote minute
    to the spot already lagged by one bar (see `lag_spot`). Minutes with no spot are
    dropped — the alternative is a forward-filled price the trader could not have seen.
    """
    if quotes.empty or len(spot_by_minute) == 0:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    close = expiry_close_ts(expiry)
    spot_map = spot_by_minute.to_dict()
    rows: list[dict] = []

    for minute, chunk in quotes.groupby("minute", sort=True):
        spot = spot_map.get(minute)
        if spot is None or not np.isfinite(spot):
            continue
        t_years = years_to_expiry(minute, close)
        if t_years <= 0:
            continue
        chunk = chunk.copy()
        iv_values, deltas = [], []
        for strike, right, mid in zip(chunk["strike"], chunk["right"], chunk["mid"]):
            iv = solve_iv(mid, spot, strike, t_years, right, r)
            iv_values.append(iv)
            deltas.append(abs_delta(spot, strike, t_years, iv, right, r))
        chunk["iv"] = iv_values
        chunk["absdelta"] = deltas
        row = minute_row(chunk, float(spot), t_years)
        row.update(
            {
                "session": session,
                "minute": minute,
                "tenor_dte": int(tenor_dte),
                "expiry": expiry,
            }
        )
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.DataFrame(rows)[OUTPUT_COLUMNS]


def list_sessions_from_equities(equity_dir: Path, start: date, end: date) -> list[date]:
    """Discover sessions from the timestamps in local monthly bar files."""
    days = set()
    for path in sorted(Path(equity_dir).rglob("*.csv")):
        if "timestamp" not in pd.read_csv(path, nrows=0).columns:
            continue
        for frame in pd.read_csv(path, usecols=["timestamp"], chunksize=100000):
            stamps = pd.to_datetime(
                frame["timestamp"], utc=True, format="mixed"
            ).dt.tz_convert(NY)
            days.update(d for d in stamps.dt.date.unique() if start <= d <= end)
    return sorted(days)


def session_expiries(
    session: date, sessions: Sequence[date], tenors: Iterable[int] = TENORS
) -> dict[int, date]:
    """Expiry date for each tenor, counted in trading days forward from `session`.

    Tenor *n* expires on the n-th
    session after this one. Tenors that run past the end of the session list are dropped.
    """
    idx = sessions.index(session)
    out: dict[int, date] = {}
    for dte in tenors:
        j = idx + int(dte)
        if j < len(sessions):
            out[int(dte)] = sessions[j]
    return out


def load_spot_series(session: date, spot_dir: Path, symbol: str = "QQQ") -> pd.Series:
    """1-minute `symbol` closes for `session`, indexed by tz-aware NY minute.

    Reads `spot_dir/YYYY/{symbol}_1min_YYYYMM.csv` (UTC stamps) and converts to New York.
    Bars outside the real session, including after an early close, are dropped.
    """
    path = Path(spot_dir) / f"{session.year}" / f"{symbol}_1min_{session:%Y%m}.csv"
    if not path.exists():
        raise FileNotFoundError(f"spot file not found: {path}")
    df = pd.read_csv(path, usecols=["timestamp", "close"])
    ts = pd.to_datetime(df["timestamp"], utc=True, format="mixed").dt.tz_convert(NY)
    mask = ts.dt.date == session
    spot = pd.Series(
        df.loc[mask, "close"].to_numpy(dtype=float), index=pd.DatetimeIndex(ts[mask])
    )
    return filter_to_sessions(spot.to_frame("close"))["close"].rename(None)


def lag_spot(spot: pd.Series) -> pd.Series:
    """Spot to use at quote minute *m* = close of the equity bar at *m-1*."""
    if spot.empty:
        return spot
    shifted = spot.copy()
    shifted.index = shifted.index + pd.Timedelta(minutes=1)
    return shifted[~shifted.index.duplicated(keep="last")]


def quote_path(
    session: date,
    expiry: date,
    tenor_dte: int,
    quotes_dir: Path,
    multidte_dir: Path,
    symbol: str = "QQQ",
) -> Path:
    if tenor_dte == 0:
        return Path(quotes_dir) / f"{symbol}_{session:%Y%m%d}_NBBO_1min.csv.gz"
    return (
        Path(multidte_dir)
        / f"{symbol}_{expiry:%Y%m%d}_{session:%Y%m%d}_NBBO_1min.csv.gz"
    )


def build_session(
    session: date,
    *,
    sessions: Sequence[date],
    quotes_dir: Path,
    multidte_dir: Path,
    spot_dir: Path,
    tenors: Iterable[int] = TENORS,
    r: float = DEFAULT_RISK_FREE_RATE,
    symbol: str = "QQQ",
) -> tuple[pd.DataFrame, dict]:
    """Build the whole surface for one session, one tenor at a time.

    Returns `(frame, report)`. The report records, per tenor, how many minutes were
    built or why the tenor is absent. Missing files are recorded in the report.

    Only rows whose `expiration` is the tenor's expiry are used, so a file that also
    carries other expirations is not blended. A file with rows but none for that
    expiry is recorded as missing (and logged) rather than built from another expiry;
    an unparseable expiration value raises ValueError. Anomaly counts cover the kept
    rows only.

    Memory: one tenor's quote file is read, reduced to rows, and released before the
    next is opened, so peak footprint is one chain, not one session's chains.

    `symbol` defaults to "QQQ" so every existing caller is byte-identical; it is threaded
    to both the spot-price loader and the quote-file resolver (`quote_path`).
    """
    report: dict = {
        "session": session,
        "built": {},
        "missing": {},
        "anomalies": {},
        "iv": {},
        "skip_reason": None,
    }
    try:
        spot = lag_spot(load_spot_series(session, spot_dir, symbol=symbol))
    except FileNotFoundError as exc:
        logger.warning("session %s skipped: %s", session, exc)
        report["skip_reason"] = f"spot file missing ({exc})"
        return pd.DataFrame(columns=OUTPUT_COLUMNS), report
    if spot.empty:
        report["skip_reason"] = "spot series empty for this session"
        return pd.DataFrame(columns=OUTPUT_COLUMNS), report

    expiries = session_expiries(session, list(sessions), tenors)
    frames: list[pd.DataFrame] = []
    for dte in sorted(expiries):
        expiry = expiries[dte]
        path = quote_path(session, expiry, dte, quotes_dir, multidte_dir, symbol=symbol)
        if not path.exists():
            report["missing"][dte] = "quote file absent"
            continue
        raw = pd.read_csv(path, usecols=RAW_COLUMNS)
        n_file = len(raw)
        raw = select_expiry(raw, expiry)
        if n_file and raw.empty:
            logger.warning(
                "%s: %d rows but none with expiration %s (tenor %d); tenor skipped",
                path,
                n_file,
                expiry.isoformat(),
                dte,
            )
            report["missing"][dte] = f"no rows for expiry {expiry.isoformat()}"
            continue
        if len(raw) < n_file:
            logger.info(
                "%s: kept %d of %d rows with expiration %s",
                path,
                len(raw),
                n_file,
                expiry.isoformat(),
            )
        report["anomalies"][dte] = quote_anomalies(raw)
        clean = prepare_quotes(raw)
        del raw
        part = build_tenor_frame(
            clean, spot, session=session, expiry=expiry, tenor_dte=dte, r=r
        )
        del clean
        if part.empty:
            report["missing"][dte] = "no usable minutes"
            continue
        report["built"][dte] = int(len(part))
        report["iv"][dte] = {
            "attempt": int(part["n_iv_attempt"].sum()),
            "fail": int(part["n_iv_fail"].sum()),
            "fail_near": int(part["n_iv_fail_near"].sum()),
            "wing_edge": int((part["wing_edge_c"] | part["wing_edge_p"]).sum()),
        }
        frames.append(part)

    for dte in tenors:
        if dte not in expiries:
            report["missing"][int(dte)] = "expiry past end of session list"

    if not frames:
        report["skip_reason"] = report["skip_reason"] or "no tenor produced rows"
        return pd.DataFrame(columns=OUTPUT_COLUMNS), report
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["minute", "tenor_dte"], ignore_index=True), report
