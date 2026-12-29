"""Serve 1-minute option bars built from an NBBO quote archive.

File layout
-----------
One gzip-compressed CSV per expiry date, in ``cache_dir``::

    {underlying}_{YYYYMMDD}_NBBO_1min.csv.gz

``YYYYMMDD`` is the expiry date of the contracts served from the file (a
contract is always looked up in the file named after its own expiry).

Columns
-------
Required: ``strike``, ``right``, ``timestamp``, ``bid``, ``ask``. Other columns
are ignored, except:

* ``expiration`` (optional): when present, only rows whose expiration equals the
  file's date are used, so a file that also holds later expiries never blends
  their prices into the wanted contract. Accepted forms are ISO dates
  (``2024-01-05``), ``YYYYMMDD`` strings or integers, and timestamps (the
  calendar date as written is used, whatever the offset). A value that matches
  none of these raises ``ValueError``. A file with rows but none for the wanted
  expiry logs a warning and serves nothing for that date.

``right`` is reduced to its first letter, upper-cased (``CALL`` -> ``C``).

Timezone rule
-------------
``timestamp`` is parsed with ``utc=True``: stamps with an offset are converted
from that offset, and naive stamps are taken to be UTC. Bars are indexed in
``America/New_York``.

Bars
----
Rows with a non-positive bid or ask, or ``ask < bid``, are dropped. Bars are
synthesised from the NBBO mid ``(bid + ask) / 2``, per contract and per minute:
``open``/``high``/``low``/``close`` are the first/max/min/last mid, ``bid`` and
``ask`` are the last quote's, and ``volume`` is always 0. These are quote mids,
not traded prices: a bar exists whenever a two-sided quote does, and its range
reflects quote movement rather than prints.
"""

from __future__ import annotations

import datetime as dt
import glob
import gzip
import logging
import os
import re
from collections import OrderedDict

import pandas as pd

logger = logging.getLogger(__name__)


OCC_RE = re.compile(r"^([A-Z]+)[\s_]*(\d{6})([CP])(\d{8})$")

MAX_CACHED_SESSIONS = 8

_YYYYMMDD_RE = re.compile(r"^\d{8}$")


def _one_expiration_date(value) -> dt.date:
    """Calendar date of one ``expiration`` cell; ``ValueError`` if it is not one."""
    if isinstance(value, dt.datetime):  # includes pd.Timestamp
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if _YYYYMMDD_RE.match(text):
        return dt.datetime.strptime(text, "%Y%m%d").date()
    if not text or text.lower() in {"nan", "nat", "none", "<na>"}:
        raise ValueError("missing value")
    try:
        ts = pd.Timestamp(text)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("not a date") from exc
    if pd.isna(ts):
        raise ValueError("missing value")
    return ts.date()


def parse_expiration_dates(values: pd.Series) -> pd.Series:
    """Map an ``expiration`` column to ``datetime.date`` values.

    Accepts ISO dates, ``YYYYMMDD`` strings or integers, and timestamps (whose
    calendar date as written is used). Raises ``ValueError`` naming the first
    value that is none of these, including blanks.
    """
    mapping: dict = {}
    for value in pd.unique(values.to_numpy(dtype=object)):
        try:
            mapping[value] = _one_expiration_date(value)
        except ValueError as exc:
            raise ValueError(
                f"unparseable expiration value {value!r}: {exc}"
            ) from exc
    return values.map(mapping)


class NBBOQuoteOptionsLoader:
    """Serve option bars out of the 1-min NBBO quote archive.

    Parameters
    ----------
    cache_dir : directory of ``{underlying}_YYYYMMDD_NBBO_1min.csv.gz`` files
        (layout in the module docstring).
    underlying : ticker, used only for filename construction.
    """

    def __init__(
        self,
        cache_dir: str = "data/ThetaData/quotes",
        underlying: str = "QQQ",
    ):
        if not os.path.isdir(cache_dir):
            raise FileNotFoundError(f"NBBO quote cache not found: {cache_dir}")
        self.cache_dir = cache_dir
        self._underlying = underlying

        self._sessions: OrderedDict[str, dict] = OrderedDict()
        self.preload_count = 0

    @staticmethod
    def parse_occ(symbol: str) -> tuple[str, float, str] | None:
        m = OCC_RE.match(symbol.replace(" ", "").replace("_", ""))
        if not m:
            return None
        _root, yymmdd, right, strike_raw = m.groups()
        exp = f"20{yymmdd[:2]}-{yymmdd[2:4]}-{yymmdd[4:]}"
        return exp, int(strike_raw) / 1000.0, right

    def session_path(self, date_str: str) -> str:
        compact = date_str.replace("-", "")
        return os.path.join(
            self.cache_dir, f"{self._underlying}_{compact}_NBBO_1min.csv.gz"
        )

    def available_sessions(self) -> list[str]:
        out = []
        for p in glob.glob(
            os.path.join(self.cache_dir, f"{self._underlying}_*_NBBO_1min.csv.gz")
        ):
            m = re.search(r"_(\d{8})_NBBO", os.path.basename(p))
            if m:
                d = m.group(1)
                out.append(f"{d[:4]}-{d[4:6]}-{d[6:]}")
        return sorted(out)

    def _load_session(self, date_str: str) -> dict:
        """Read one session's full chain, indexed by (strike, right)."""
        if date_str in self._sessions:
            self._sessions.move_to_end(date_str)
            return self._sessions[date_str]

        path = self.session_path(date_str)
        if not os.path.exists(path):
            logger.debug("No NBBO session file for %s", date_str)
            self._sessions[date_str] = {}
            return {}

        try:
            with gzip.open(path, "rt") as fh:
                raw = pd.read_csv(fh)
        except Exception as e:
            logger.warning("Failed to read NBBO session %s: %s", path, e)
            self._sessions[date_str] = {}
            return {}

        needed = {"strike", "right", "timestamp", "bid", "ask"}
        if not needed.issubset(raw.columns):
            logger.warning(
                "NBBO session %s missing columns %s",
                date_str,
                needed - set(raw.columns),
            )
            self._sessions[date_str] = {}
            return {}

        if "expiration" in raw.columns and not raw.empty:
            wanted = dt.date.fromisoformat(date_str)
            keep = parse_expiration_dates(raw["expiration"]) == wanted
            if not keep.any():
                logger.warning(
                    "NBBO session %s has %d rows but none with expiration %s; "
                    "serving no bars for it",
                    path,
                    len(raw),
                    date_str,
                )
                self._sessions[date_str] = {}
                return {}
            raw = raw.loc[keep].copy()

        raw["timestamp"] = pd.to_datetime(raw["timestamp"], format="mixed", utc=True)
        raw["timestamp"] = raw["timestamp"].dt.tz_convert("America/New_York")
        raw["strike"] = pd.to_numeric(raw["strike"], errors="coerce")
        raw["bid"] = pd.to_numeric(raw["bid"], errors="coerce")
        raw["ask"] = pd.to_numeric(raw["ask"], errors="coerce")

        raw = raw[(raw["bid"] > 0) & (raw["ask"] > 0) & (raw["ask"] >= raw["bid"])]
        raw = raw.dropna(subset=["strike", "timestamp"])
        if raw.empty:
            self._sessions[date_str] = {}
            return {}

        raw["right"] = raw["right"].astype(str).str.upper().str[0]
        raw["mid"] = (raw["bid"] + raw["ask"]) / 2.0

        chain: dict = {}
        for (strike, right), grp in raw.groupby(["strike", "right"], sort=False):
            g = grp.set_index("timestamp").sort_index()

            agg = (
                g.resample("1min")
                .agg(
                    open=("mid", "first"),
                    high=("mid", "max"),
                    low=("mid", "min"),
                    close=("mid", "last"),
                    bid=("bid", "last"),
                    ask=("ask", "last"),
                )
                .dropna(subset=["close"])
            )
            if agg.empty:
                continue
            agg["volume"] = 0
            chain[(float(strike), right)] = agg

        self._sessions[date_str] = chain
        self._sessions.move_to_end(date_str)
        while len(self._sessions) > MAX_CACHED_SESSIONS:
            self._sessions.popitem(last=False)
        return chain

    def load_option_bars(self, symbol: str, start, end) -> pd.DataFrame:
        """Return 1-min bars for one contract, or an empty frame.

        Bars are synthesised from NBBO mids; see the module docstring for the
        file layout and the differences from traded OHLC.
        """
        parsed = self.parse_occ(symbol)
        if parsed is None:
            logger.debug("Unparseable OCC symbol: %r", symbol)
            return pd.DataFrame()
        expiry, strike, right = parsed

        chain = self._load_session(expiry)
        df = chain.get((strike, right))
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.copy()
        if start is not None:
            s = pd.Timestamp(start)
            s = (
                s.tz_localize(df.index.tz)
                if s.tz is None
                else s.tz_convert(df.index.tz)
            )
            df = df[df.index >= s]
        if end is not None:
            e = pd.Timestamp(end)
            e = (
                e.tz_localize(df.index.tz)
                if e.tz is None
                else e.tz_convert(df.index.tz)
            )
            df = df[df.index <= e]
        return df

    def get_cache_path(self, symbol: str) -> str:
        """Session file backing this contract (parity with the OHLC loader)."""
        parsed = self.parse_occ(symbol)
        return self.session_path(parsed[0]) if parsed else ""
