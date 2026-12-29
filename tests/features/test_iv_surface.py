from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import iv_surface as ivs
from src.options.option_pricer import black_scholes_price

SIGMA = 0.20
SPOT = 400.0
R = 0.05


def _expiry_close(expiry: date) -> pd.Timestamp:
    return pd.Timestamp(
        datetime.combine(expiry, datetime.min.time()), tz="America/New_York"
    ).replace(hour=16)


def _chain(
    minutes,
    session: date,
    expiry: date,
    strikes=None,
    sigma: float = SIGMA,
    spot: float = SPOT,
):
    strikes = strikes if strikes is not None else np.arange(380.0, 421.0, 1.0)
    rows = []
    for minute in minutes:
        ts = pd.Timestamp(datetime.combine(session, minute), tz="America/New_York")
        T = ivs.years_to_expiry(ts, _expiry_close(expiry))
        for k in strikes:
            for right, tag in (("CALL", "C"), ("PUT", "P")):
                price = black_scholes_price(spot, float(k), T, sigma, R, tag)
                rows.append(
                    {
                        "symbol": "QQQ",
                        "expiration": expiry.isoformat(),
                        "strike": float(k),
                        "right": right,
                        "timestamp": ts.isoformat(),
                        "bid_size": 10,
                        "bid_exchange": 1,
                        "bid": round(price - 0.01, 4),
                        "bid_condition": 50,
                        "ask_size": 20,
                        "ask_exchange": 1,
                        "ask": round(price + 0.01, 4),
                        "ask_condition": 50,
                    }
                )
    return pd.DataFrame(rows)


def _write_spot(
    spot_dir: Path,
    session: date,
    close: float = SPOT,
    ramp: float = 0.0,
    symbol: str = "QQQ",
) -> None:
    idx = pd.date_range(
        pd.Timestamp(
            datetime.combine(session, datetime.min.time()), tz="America/New_York"
        ).replace(hour=9, minute=0),
        periods=420,
        freq="1min",
    )
    closes = close + ramp * np.arange(len(idx), dtype=float)
    df = pd.DataFrame(
        {
            "timestamp": idx.tz_convert("UTC"),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": 1000,
        }
    )
    out = spot_dir / f"{session.year}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{symbol}_1min_{session:%Y%m}.csv", index=False)


def test_nearest_atm_strike_picks_closest():
    assert ivs.nearest_atm_strike(np.array([395.0, 399.0, 402.0]), 400.0) == 399.0


def test_nearest_atm_strike_empty_returns_nan():
    assert np.isnan(ivs.nearest_atm_strike(np.array([]), 400.0))


def test_solve_iv_recovers_the_generating_sigma():
    T = 3 / 365
    mid = black_scholes_price(SPOT, 400.0, T, SIGMA, R, "C")
    assert ivs.solve_iv(mid, SPOT, 400.0, T, "C") == pytest.approx(SIGMA, abs=1e-3)


def test_solve_iv_returns_nan_below_intrinsic():

    assert np.isnan(ivs.solve_iv(1.0, SPOT, 300.0, 3 / 365, "C"))


def test_solve_iv_returns_nan_outside_bs_range(caplog):

    with caplog.at_level(logging.DEBUG, logger="src.features.iv_surface"):
        assert np.isnan(ivs.solve_iv(399.0, SPOT, 400.0, 3 / 365, "C"))


def test_abs_delta_is_positive_for_both_rights():
    T = 3 / 365
    assert ivs.abs_delta(SPOT, 400.0, T, SIGMA, "C") == pytest.approx(0.5, abs=0.1)
    assert ivs.abs_delta(SPOT, 400.0, T, SIGMA, "P") == pytest.approx(0.5, abs=0.1)


def test_abs_delta_nan_iv_returns_nan():
    assert np.isnan(ivs.abs_delta(SPOT, 400.0, 3 / 365, float("nan"), "C"))


def test_prepare_quotes_normalises_and_filters():
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    raw = _chain(
        [pd.Timestamp("09:30").time(), pd.Timestamp("09:31").time()], session, expiry
    )
    clean = ivs.prepare_quotes(raw)

    assert clean["minute"].dt.time.unique().tolist() == [pd.Timestamp("09:31").time()]
    assert set(clean["right"].unique()) == {"C", "P"}
    assert (clean["mid"] > 0).all()


def test_prepare_quotes_drops_crossed_and_missing():
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    raw = _chain(
        [pd.Timestamp("09:31").time()],
        session,
        expiry,
        strikes=np.array([399.0, 400.0, 401.0]),
    )
    raw.loc[0, "ask"] = raw.loc[0, "bid"] - 0.5
    raw.loc[1, "bid"] = np.nan
    raw.loc[2, "bid"] = 0.0
    clean = ivs.prepare_quotes(raw)
    anomalies = ivs.quote_anomalies(raw)
    assert len(clean) == len(raw) - 3
    assert anomalies["n_crossed"] == 1
    assert anomalies["n_missing"] == 1
    assert anomalies["n_zero_bid"] == 1


def test_build_tenor_frame_recovers_flat_surface():
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    minutes = [pd.Timestamp(f"09:{m}").time() for m in (31, 32, 33)]
    quotes = ivs.prepare_quotes(_chain(minutes, session, expiry))
    spot = pd.Series(
        SPOT,
        index=pd.DatetimeIndex(sorted(quotes["minute"].unique())),
    )
    out = ivs.build_tenor_frame(
        quotes, spot, session=session, expiry=expiry, tenor_dte=2
    )

    assert len(out) == 3
    assert out["atm_strike"].unique().tolist() == [400.0]
    assert out["iv_atm"].to_numpy() == pytest.approx(SIGMA, abs=2e-3)
    assert out["iv_call_25d"].to_numpy() == pytest.approx(SIGMA, abs=2e-3)
    assert out["iv_put_25d"].to_numpy() == pytest.approx(SIGMA, abs=2e-3)

    assert (out["k_call_25d"] > SPOT).all()
    assert (out["k_put_25d"] < SPOT).all()
    assert out["absdelta_call_25d"].to_numpy() == pytest.approx(0.25, abs=0.06)
    assert out["absdelta_put_25d"].to_numpy() == pytest.approx(0.25, abs=0.06)
    assert (out["n_strikes"] == 41).all()
    assert (out["tenor_dte"] == 2).all()

    assert not out["wing_edge_c"].any()
    assert not out["wing_edge_p"].any()


def test_build_tenor_frame_flags_a_truncated_wing():
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    minutes = [pd.Timestamp("09:31").time()]
    quotes = ivs.prepare_quotes(
        _chain(minutes, session, expiry, strikes=np.arange(399.0, 402.0, 1.0))
    )
    spot = pd.Series(SPOT, index=pd.DatetimeIndex(sorted(quotes["minute"].unique())))
    out = ivs.build_tenor_frame(
        quotes, spot, session=session, expiry=expiry, tenor_dte=2
    )
    assert out["k_call_25d"].iloc[0] == 401.0
    assert bool(out["wing_edge_c"].iloc[0])


def test_near_atm_iv_failures_exclude_deep_itm():
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    minutes = [pd.Timestamp("09:31").time()]
    raw = _chain(
        minutes, session, expiry, strikes=np.array([300.0, 399.0, 400.0, 401.0])
    )
    deep = raw["strike"] == 300.0
    raw.loc[deep & (raw["right"] == "CALL"), ["bid", "ask"]] = [99.0, 100.0]
    quotes = ivs.prepare_quotes(raw)
    spot = pd.Series(SPOT, index=pd.DatetimeIndex(sorted(quotes["minute"].unique())))
    out = ivs.build_tenor_frame(
        quotes, spot, session=session, expiry=expiry, tenor_dte=2
    )
    assert out["n_iv_fail"].iloc[0] >= 1
    assert out["n_iv_fail_near"].iloc[0] == 0


def test_build_tenor_frame_skips_minutes_without_spot():
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    minutes = [pd.Timestamp(f"09:{m}").time() for m in (31, 32)]
    quotes = ivs.prepare_quotes(_chain(minutes, session, expiry))
    keep = sorted(quotes["minute"].unique())[:1]
    spot = pd.Series(SPOT, index=pd.DatetimeIndex(keep))
    out = ivs.build_tenor_frame(
        quotes, spot, session=session, expiry=expiry, tenor_dte=2
    )
    assert len(out) == 1


def test_build_tenor_frame_empty_quotes_returns_empty_schema():
    out = ivs.build_tenor_frame(
        ivs.prepare_quotes(pd.DataFrame(columns=ivs.RAW_COLUMNS)),
        pd.Series(dtype=float),
        session=date(2023, 1, 3),
        expiry=date(2023, 1, 5),
        tenor_dte=2,
    )
    assert out.empty
    assert list(out.columns) == ivs.OUTPUT_COLUMNS


def test_session_expiries_uses_trading_day_offsets():
    sessions = [date(2023, 1, d) for d in (3, 4, 5, 6, 9, 10, 11)]
    exp = ivs.session_expiries(date(2023, 1, 3), sessions, tenors=(0, 2, 3, 5))
    assert exp == {
        0: date(2023, 1, 3),
        2: date(2023, 1, 5),
        3: date(2023, 1, 6),
        5: date(2023, 1, 10),
    }


def test_session_expiries_drops_tenors_past_the_end_of_the_list():
    sessions = [date(2023, 1, 3), date(2023, 1, 4)]
    assert ivs.session_expiries(date(2023, 1, 3), sessions, tenors=(0, 2, 5)) == {
        0: date(2023, 1, 3)
    }


def test_build_session_uses_prior_minute_close_as_spot(tmp_path):
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    sessions = [session, date(2023, 1, 4), expiry, date(2023, 1, 6)]
    q0, qm, spot_dir = tmp_path / "q0", tmp_path / "qm", tmp_path / "spot"
    q0.mkdir()
    qm.mkdir()
    minutes = [pd.Timestamp("09:31").time(), pd.Timestamp("09:32").time()]
    _chain(minutes, session, expiry).to_csv(
        qm / f"QQQ_{expiry:%Y%m%d}_{session:%Y%m%d}_NBBO_1min.csv.gz", index=False
    )

    _write_spot(spot_dir, session, close=SPOT, ramp=0.01)

    df, report = ivs.build_session(
        session,
        sessions=sessions,
        quotes_dir=q0,
        multidte_dir=qm,
        spot_dir=spot_dir,
        tenors=(0, 2),
    )
    assert set(df["tenor_dte"]) == {2}

    got = df.set_index(df["minute"].dt.strftime("%H:%M"))["spot"]
    assert got["09:31"] == pytest.approx(400.30)
    assert got["09:32"] == pytest.approx(400.31)
    assert report["missing"][0] == "quote file absent"
    assert report["built"][2] == 2


def test_load_spot_series_default_symbol_reads_qqq_file(tmp_path):
    session = date(2023, 1, 3)
    _write_spot(tmp_path, session, close=SPOT)
    series = ivs.load_spot_series(session, tmp_path)
    assert not series.empty
    with pytest.raises(FileNotFoundError):
        ivs.load_spot_series(session, tmp_path, symbol="SPY")


def test_load_spot_series_symbol_reads_that_symbols_file_only(tmp_path):
    session = date(2023, 1, 3)
    _write_spot(tmp_path, session, close=100.0, symbol="SPY")
    _write_spot(tmp_path, session, close=400.0, symbol="QQQ")
    spy = ivs.load_spot_series(session, tmp_path, symbol="SPY")
    qqq = ivs.load_spot_series(session, tmp_path, symbol="QQQ")
    assert spy.iloc[0] == pytest.approx(100.0)
    assert qqq.iloc[0] == pytest.approx(400.0)


def test_build_session_symbol_reads_that_symbols_quotes_and_spot(tmp_path):
    session, expiry = date(2023, 1, 3), date(2023, 1, 5)
    sessions = [session, date(2023, 1, 4), expiry, date(2023, 1, 6)]
    q0, qm, spot_dir = tmp_path / "q0", tmp_path / "qm", tmp_path / "spot"
    q0.mkdir()
    qm.mkdir()
    minutes = [pd.Timestamp("09:31").time(), pd.Timestamp("09:32").time()]
    _chain(minutes, session, expiry).to_csv(
        qm / f"SPY_{expiry:%Y%m%d}_{session:%Y%m%d}_NBBO_1min.csv.gz", index=False
    )

    _chain(minutes, session, expiry).to_csv(
        qm / f"QQQ_{expiry:%Y%m%d}_{session:%Y%m%d}_NBBO_1min.csv.gz", index=False
    )
    _write_spot(spot_dir, session, close=SPOT, ramp=0.01, symbol="SPY")

    df, report = ivs.build_session(
        session,
        sessions=sessions,
        quotes_dir=q0,
        multidte_dir=qm,
        spot_dir=spot_dir,
        tenors=(0, 2),
        symbol="SPY",
    )
    assert set(df["tenor_dte"]) == {2}
    assert report["missing"][0] == "quote file absent"
    assert report["built"][2] == 2


def test_build_session_missing_spot_file_reports_and_returns_empty(tmp_path):
    session = date(2023, 1, 3)
    q0, qm, spot_dir = tmp_path / "q0", tmp_path / "qm", tmp_path / "spot"
    for d in (q0, qm, spot_dir):
        d.mkdir()
    df, report = ivs.build_session(
        session,
        sessions=[session],
        quotes_dir=q0,
        multidte_dir=qm,
        spot_dir=spot_dir,
        tenors=(0,),
    )
    assert df.empty
    assert "spot" in report["skip_reason"]


SESSION_0DTE = date(2023, 1, 3)
LATER_EXPIRY = date(2023, 1, 5)
SESSIONS_0DTE = [SESSION_0DTE, date(2023, 1, 4), LATER_EXPIRY, date(2023, 1, 6)]
MINUTES_0DTE = [pd.Timestamp("09:31").time(), pd.Timestamp("09:32").time()]


def _test_chain(expiry: date, sigma: float) -> pd.DataFrame:
    raw = _chain(MINUTES_0DTE, SESSION_0DTE, expiry, sigma=sigma)
    raw["symbol"] = "TEST"
    return raw


def _build_0dte(tmp_path, raw: pd.DataFrame):
    tmp_path.mkdir(parents=True, exist_ok=True)
    q0, qm, spot_dir = tmp_path / "q0", tmp_path / "qm", tmp_path / "spot"
    for d in (q0, qm, spot_dir):
        d.mkdir(exist_ok=True)
    raw.to_csv(q0 / f"TEST_{SESSION_0DTE:%Y%m%d}_NBBO_1min.csv.gz", index=False)
    _write_spot(spot_dir, SESSION_0DTE, close=SPOT, symbol="TEST")
    return ivs.build_session(
        SESSION_0DTE,
        sessions=SESSIONS_0DTE,
        quotes_dir=q0,
        multidte_dir=qm,
        spot_dir=spot_dir,
        tenors=(0,),
        symbol="TEST",
    )


def test_build_session_uses_only_the_tenor_expiry_from_a_multi_expiry_file(tmp_path):
    wanted = _test_chain(SESSION_0DTE, SIGMA)
    raw = pd.concat([wanted, _test_chain(LATER_EXPIRY, 0.40)], ignore_index=True)
    df, report = _build_0dte(tmp_path / "mixed", raw)
    ref, ref_report = _build_0dte(tmp_path / "single", wanted)

    pd.testing.assert_frame_equal(df, ref)
    assert report["built"] == ref_report["built"] == {0: 2}
    assert df["iv_atm"].to_numpy() == pytest.approx(SIGMA, abs=2e-3)
    assert df["iv_call_25d"].to_numpy() == pytest.approx(SIGMA, abs=2e-3)
    assert df["iv_put_25d"].to_numpy() == pytest.approx(SIGMA, abs=2e-3)
    assert report["anomalies"][0]["n_raw"] == 41 * 2 * 2


def test_build_session_single_expiry_file_is_unchanged(tmp_path):
    raw = _test_chain(SESSION_0DTE, SIGMA)
    df, report = _build_0dte(tmp_path, raw)

    spot = ivs.lag_spot(
        ivs.load_spot_series(SESSION_0DTE, tmp_path / "spot", symbol="TEST")
    )
    expected = ivs.build_tenor_frame(
        ivs.prepare_quotes(raw.drop(columns=["expiration"])),
        spot,
        session=SESSION_0DTE,
        expiry=SESSION_0DTE,
        tenor_dte=0,
    )
    pd.testing.assert_frame_equal(df, expected)
    assert report["built"] == {0: 2}
    assert report["anomalies"][0] == ivs.quote_anomalies(raw)


def test_prepare_quotes_single_expiry_column_matches_no_column():
    raw = _test_chain(SESSION_0DTE, SIGMA)
    pd.testing.assert_frame_equal(
        ivs.prepare_quotes(raw),
        ivs.prepare_quotes(raw.drop(columns=["expiration"])),
    )


def test_build_session_file_without_the_tenor_expiry_reports_missing(
    tmp_path, caplog
):
    raw = _test_chain(LATER_EXPIRY, 0.40)
    with caplog.at_level(logging.WARNING, logger="src.features.iv_surface"):
        df, report = _build_0dte(tmp_path, raw)
    assert df.empty
    assert 0 not in report["built"]
    assert "expiry" in report["missing"][0]
    assert SESSION_0DTE.isoformat() in caplog.text


def test_build_session_unparseable_expiration_raises(tmp_path):
    raw = _test_chain(SESSION_0DTE, SIGMA)
    raw.loc[0, "expiration"] = "not-a-date"
    with pytest.raises(ValueError, match="expiration"):
        _build_0dte(tmp_path, raw)


@pytest.mark.parametrize(
    "form",
    [
        lambda d: d.isoformat(),
        lambda d: f"{d:%Y%m%d}",
        lambda d: int(f"{d:%Y%m%d}"),
        lambda d: pd.Timestamp(d),
        lambda d: f"{d.isoformat()}T16:00:00-05:00",
    ],
    ids=["iso", "yyyymmdd-str", "yyyymmdd-int", "timestamp", "iso-timestamp-tz"],
)
def test_prepare_quotes_filters_to_the_requested_expiry(form):
    wanted = _test_chain(SESSION_0DTE, SIGMA)
    other = _test_chain(LATER_EXPIRY, 0.40)
    wanted["expiration"] = [form(SESSION_0DTE)] * len(wanted)
    other["expiration"] = [form(LATER_EXPIRY)] * len(other)
    raw = pd.concat([other, wanted], ignore_index=True)

    clean = ivs.prepare_quotes(raw, expiry=SESSION_0DTE)
    expected = ivs.prepare_quotes(wanted.drop(columns=["expiration"]))
    pd.testing.assert_frame_equal(clean, expected)


def test_an_early_close_expiry_is_priced_to_its_real_close(tmp_path):
    day = date(2023, 11, 24)
    close = pd.Timestamp("2023-11-24 13:00", tz="America/New_York")
    assert ivs.expiry_close_ts(day) == close

    rows = []
    for clock in ("12:00", "12:59", "13:00", "14:00"):
        ts = pd.Timestamp(f"2023-11-24 {clock}", tz="America/New_York")
        t_years = ivs.years_to_expiry(ts, close)
        for strike in np.arange(395.0, 406.0):
            for right in ("CALL", "PUT"):
                price = black_scholes_price(SPOT, strike, t_years, SIGMA, R, right[0])
                rows.append(
                    dict(
                        symbol="QQQ", expiration=day.isoformat(), strike=strike,
                        right=right, timestamp=ts.isoformat(),
                        bid_size=10, bid_exchange=1, bid=price + 0.01, bid_condition=50,
                        ask_size=10, ask_exchange=1, ask=price + 0.01, ask_condition=50,
                    )
                )
    quotes = ivs.prepare_quotes(pd.DataFrame(rows))
    assert sorted(set(quotes["minute"].dt.strftime("%H:%M"))) == ["12:00", "12:59"]

    _write_spot(tmp_path, day)
    spot = ivs.load_spot_series(day, tmp_path)
    assert spot.index[-1].strftime("%H:%M") == "12:59"

    surface = ivs.build_tenor_frame(
        quotes, ivs.lag_spot(spot), session=day, expiry=day, tenor_dte=0
    )
    assert surface["iv_atm"].iloc[0] == pytest.approx(SIGMA, abs=0.02)
