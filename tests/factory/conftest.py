from __future__ import annotations

import pandas as pd

NY = "America/New_York"


def make_bars(session_specs: dict[str, list[tuple]]) -> pd.DataFrame:
    rows = []
    for session_date, bars in session_specs.items():
        session = pd.Timestamp(session_date).normalize()
        for time_str, o, h, l, c, v in bars:
            ts = pd.Timestamp(f"{session_date} {time_str}", tz=NY)
            rows.append(
                {
                    "timestamp": ts,
                    "session": session,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": v,
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sort_values("timestamp").reset_index(drop=True)
