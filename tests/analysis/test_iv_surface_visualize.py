from __future__ import annotations

import gzip

import pandas as pd
import pytest

from src.analysis.iv_surface_visualize import (
    create_iv_surface_figure,
    load_surface_session,
    write_iv_surface_html,
)


def _surface_frame() -> pd.DataFrame:
    minutes = pd.to_datetime(
        ["2026-09-18 10:00", "2026-09-18 10:01"],
    ).tz_localize("America/New_York")
    rows = []
    for minute_offset, minute in enumerate(minutes):
        for dte in (0, 2):
            base = 0.20 + minute_offset * 0.01 + dte * 0.005
            rows.append(
                {
                    "session": pd.Timestamp("2026-09-18").date(),
                    "minute": minute,
                    "tenor_dte": dte,
                    "iv_atm": base,
                    "iv_put_25d": base + 0.04,
                    "iv_call_25d": base + 0.02,
                    "k_put_25d": 590.0 + dte,
                    "atm_strike": 600.0,
                    "k_call_25d": 610.0 + dte,
                    "wing_edge_p": dte == 2,
                    "wing_edge_c": False,
                }
            )
    return pd.DataFrame(rows)


def test_create_figure_contains_snapshot_surface_heatmap_and_edge_markers():
    fig = create_iv_surface_figure(_surface_frame(), snapshot_minute="10:00")

    assert [trace.type for trace in fig.data] == ["surface", "scatter3d", "heatmap"]
    assert list(fig.data[0].x) == [-0.25, 0.0, 0.25]
    assert list(fig.data[0].y) == [0, 2]
    assert list(fig.data[0].z[0]) == pytest.approx([24.0, 20.0, 22.0])
    assert list(fig.data[2].y) == [0, 2]
    assert "10:00 ET" in fig.layout.scene.annotations[0].text
    assert len(fig.data[1].x) == 1


def test_create_figure_uses_nearest_available_minute():
    fig = create_iv_surface_figure(_surface_frame(), snapshot_minute="10:00:40")

    assert "10:01 ET" in fig.layout.scene.annotations[0].text
    assert list(fig.data[0].z[0]) == pytest.approx([25.0, 21.0, 23.0])


def test_create_figure_rejects_snapshot_with_no_finite_iv():
    frame = _surface_frame()
    frame[["iv_atm", "iv_put_25d", "iv_call_25d"]] = float("nan")

    with pytest.raises(ValueError, match="no finite IV"):
        create_iv_surface_figure(frame, snapshot_minute="10:00")


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(), "empty"),
        (pd.DataFrame({"minute": ["2026-09-18 10:00"]}), "missing required columns"),
    ],
)
def test_create_figure_rejects_unusable_frames(frame, message):
    with pytest.raises(ValueError, match=message):
        create_iv_surface_figure(frame)


def test_load_surface_session_reads_csv_gzip_fallback(tmp_path):
    session = "2026-09-18"
    partition = tmp_path / "year=2026"
    partition.mkdir()
    path = partition / "iv_surface_1min_20260918.csv.gz"
    with gzip.open(path, "wt") as stream:
        _surface_frame().to_csv(stream, index=False)

    loaded = load_surface_session(tmp_path, session)

    assert len(loaded) == 4
    assert str(loaded["minute"].dt.tz) == "America/New_York"


def test_load_surface_session_raises_when_partition_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError) as exc_info:
        load_surface_session(tmp_path, "2026-09-18")

    message = str(exc_info.value)
    assert "20260918" in message
    assert "CSV or Parquet" in message


def test_write_iv_surface_html_creates_interactive_document(tmp_path):
    output = tmp_path / "surface.html"
    fig = create_iv_surface_figure(_surface_frame())

    result = write_iv_surface_html(fig, output)

    assert result == output
    html = output.read_text()
    assert "plotly" in html.lower()
    assert "IV Surface" in html
