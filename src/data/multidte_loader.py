from __future__ import annotations

import logging
import os
from datetime import datetime

import pandas as pd

from src.data.thetadata_loader import ThetaDataOptionsLoader
from src.options.strike_selector import is_trading_session

logger = logging.getLogger(__name__)


def _expiry_from_symbol(symbol: str) -> datetime:
    s = symbol.strip()
    for i, ch in enumerate(s):
        if ch.isdigit():
            break
    else:
        raise ValueError(f"cannot parse expiry from option symbol {symbol!r}")
    tail = s[i:]
    if len(tail) < 7 or tail[6] not in "CP":
        raise ValueError(f"cannot parse expiry from option symbol {symbol!r}")
    return datetime.strptime(tail[:6], "%y%m%d")


def sessions_between(session: datetime, expiry: datetime) -> int:
    """Trading sessions strictly after ``session`` up to and including ``expiry``
    (0 when they are the same day, negative when expiry is before session)."""
    a = session.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    b = expiry.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    if b <= a:
        return -1 if b < a else 0
    n, day = 0, a
    while day < b:
        day = day + pd.Timedelta(days=1)
        if is_trading_session(day):
            n += 1
    return n


class MultiDteOptionsLoader:
    """``load_option_bars`` for one declared tenor from the multi-DTE archive.

    A contract is first served only at the declared tenor. Once served, it stays
    available through its expiry so a position held overnight can be priced.

    Counters (for coverage reporting): ``served``, ``missing`` (no file / no bars
    that session), ``refused_wrong_dte`` (contract first requested away from
    the declared tenor, or after its expiry).
    """

    def __init__(
        self, cache_dir: str, target_dte_sessions: int, underlying: str = "QQQ"
    ):
        if int(target_dte_sessions) < 1:
            raise ValueError(
                f"target_dte_sessions must be >= 1 for the multi-DTE archive, got {target_dte_sessions}"
            )
        if not os.path.isdir(cache_dir):
            raise FileNotFoundError(f"multi-DTE archive not found: {cache_dir}")
        self.cache_dir = cache_dir
        self.target_dte_sessions = int(target_dte_sessions)

        self._inner = ThetaDataOptionsLoader(cache_dir=cache_dir, underlying=underlying)
        self.served = 0
        self.missing = 0
        self.refused_wrong_dte = 0
        self._opened: set[str] = set()

    def load_option_bars(self, symbol: str, start, end) -> pd.DataFrame:
        expiry = _expiry_from_symbol(symbol)
        session = pd.Timestamp(start if start is not None else end)
        if session.tz is not None:
            session = session.tz_convert("America/New_York")
        n = sessions_between(session.to_pydatetime(), expiry)
        held = symbol in self._opened and 0 <= n < self.target_dte_sessions
        if n != self.target_dte_sessions and not held:
            self.refused_wrong_dte += 1
            logger.warning(
                "multi-DTE loader refused %s on %s: %d sessions to expiry, declared tenor %d",
                symbol.strip(),
                session.date(),
                n,
                self.target_dte_sessions,
            )
            return pd.DataFrame()
        df = self._inner.load_option_bars(symbol, start=start, end=end)
        if df.empty:
            self.missing += 1
        else:
            self.served += 1
            self._opened.add(symbol)
        return df

    def get_contract_definition(self, ts, strike, expiry, option_type):
        return None
