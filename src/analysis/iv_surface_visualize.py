"""Interactive visualizations for the ``iv_surface_1min`` feature store."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NY = "America/New_York"
REQUIRED_COLUMNS = {
    "minute",
    "tenor_dte",
    "iv_atm",
    "iv_put_25d",
    "iv_call_25d",
    "k_put_25d",
    "atm_strike",
    "k_call_25d",
}


def load_surface_session(store_dir: Path, session: str) -> pd.DataFrame:
    """Load one session from a partitioned IV-surface store."""
    day = pd.Timestamp(session)
    stamp = day.strftime("%Y%m%d")
    base = Path(store_dir) / f"year={day.year}" / f"iv_surface_1min_{stamp}"
    parquet_path = base.with_suffix(".parquet")
    csv_path = base.with_suffix(".csv.gz")
    if parquet_path.exists():
        try:
            frame = pd.read_parquet(parquet_path)
        except ImportError as exc:
            raise ImportError(
                "Install quantengine[analysis] to read Parquet sessions"
            ) from exc
    elif csv_path.exists():
        frame = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"IV-surface session {stamp} not found at {parquet_path} or {csv_path}. "
            "Supply a local CSV or Parquet surface partition."
        )
    frame = frame.copy()
    frame["minute"] = pd.to_datetime(
        frame["minute"], utc=True, format="mixed"
    ).dt.tz_convert(NY)
    logger.info("Loaded %d IV-surface rows from %s", len(frame), parquet_path.parent)
    return frame


def _normalise_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("IV-surface frame is empty")
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(
            f"IV-surface frame is missing required columns: {', '.join(missing)}"
        )
    out = frame.copy()
    out["minute"] = pd.to_datetime(
        out["minute"], utc=True, format="mixed"
    ).dt.tz_convert(NY)
    for column in REQUIRED_COLUMNS.difference({"minute"}):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in ("wing_edge_p", "wing_edge_c"):
        if column not in out:
            out[column] = False
        out[column] = out[column].fillna(False).astype(bool)
    return out.sort_values(["minute", "tenor_dte"], ignore_index=True)


def _select_snapshot_minute(frame: pd.DataFrame, requested: str | None) -> pd.Timestamp:
    available = pd.DatetimeIndex(frame["minute"].dropna().unique()).sort_values()
    if available.empty:
        raise ValueError("IV-surface frame has no valid minutes")
    if requested is None:
        return available[-1]
    day = available[0].tz_convert(NY).date()
    try:
        target = pd.Timestamp(f"{day.isoformat()} {requested}", tz=NY)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid snapshot minute {requested!r}; expected HH:MM or HH:MM:SS"
        ) from exc
    distances = np.abs((available - target).asi8)
    return available[int(np.argmin(distances))]


def create_iv_surface_figure(
    frame: pd.DataFrame,
    *,
    snapshot_minute: str | None = None,
    title: str | None = None,
):
    """Build a 3-D delta/tenor snapshot plus an intraday ATM-IV heatmap."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError("Install quantengine[analysis] to plot IV surfaces") from exc
    data = _normalise_frame(frame)
    selected_minute = _select_snapshot_minute(data, snapshot_minute)
    snapshot = (
        data[data["minute"] == selected_minute]
        .drop_duplicates("tenor_dte", keep="last")
        .sort_values("tenor_dte")
    )
    if snapshot.empty:
        raise ValueError("IV-surface frame has no rows at the selected minute")

    delta_axis = np.array([-0.25, 0.0, 0.25])
    tenors = snapshot["tenor_dte"].astype(int).to_numpy()
    iv_grid = (
        snapshot[["iv_put_25d", "iv_atm", "iv_call_25d"]].to_numpy(dtype=float) * 100.0
    )
    if not np.isfinite(iv_grid).any():
        raise ValueError("selected IV-surface snapshot has no finite IV values")
    strike_grid = snapshot[["k_put_25d", "atm_strike", "k_call_25d"]].to_numpy(
        dtype=float
    )
    edge_grid = np.column_stack(
        [
            snapshot["wing_edge_p"].to_numpy(dtype=bool),
            np.zeros(len(snapshot), dtype=bool),
            snapshot["wing_edge_c"].to_numpy(dtype=bool),
        ]
    )
    custom = np.empty((*iv_grid.shape, 2), dtype=object)
    custom[:, :, 0] = strike_grid
    custom[:, :, 1] = np.where(edge_grid, "archive boundary", "covered")

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "heatmap"}]],
        column_widths=[0.58, 0.42],
        horizontal_spacing=0.06,
        subplot_titles=("Delta × tenor snapshot", "ATM IV through the session"),
    )
    fig.add_trace(
        go.Surface(
            x=delta_axis,
            y=tenors,
            z=iv_grid,
            customdata=custom,
            colorbar={"title": "IV (%)", "x": 0.51, "len": 0.68},
            colorscale="Viridis",
            hovertemplate=(
                "Delta: %{x:+.2f}<br>DTE: %{y}<br>IV: %{z:.2f}%"
                "<br>Strike: %{customdata[0]:.2f}<br>Wing: %{customdata[1]}<extra></extra>"
            ),
            name="IV surface",
            showscale=True,
        ),
        row=1,
        col=1,
    )

    edge_x, edge_y, edge_z, edge_text = [], [], [], []
    for row in snapshot.itertuples(index=False):
        if row.wing_edge_p and np.isfinite(row.iv_put_25d):
            edge_x.append(-0.25)
            edge_y.append(int(row.tenor_dte))
            edge_z.append(float(row.iv_put_25d) * 100.0)
            edge_text.append("Put wing is at archive boundary")
        if row.wing_edge_c and np.isfinite(row.iv_call_25d):
            edge_x.append(0.25)
            edge_y.append(int(row.tenor_dte))
            edge_z.append(float(row.iv_call_25d) * 100.0)
            edge_text.append("Call wing is at archive boundary")
    fig.add_trace(
        go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            text=edge_text,
            mode="markers",
            marker={"color": "#ef553b", "size": 5, "symbol": "x"},
            hovertemplate="%{text}<br>DTE: %{y}<br>IV: %{z:.2f}%<extra></extra>",
            name="Wing boundary",
        ),
        row=1,
        col=1,
    )

    heatmap = (
        data.pivot_table(
            index="tenor_dte", columns="minute", values="iv_atm", aggfunc="last"
        ).sort_index()
        * 100.0
    )
    fig.add_trace(
        go.Heatmap(
            x=heatmap.columns,
            y=heatmap.index.astype(int),
            z=heatmap.to_numpy(dtype=float),
            colorscale="Viridis",
            colorbar={"title": "ATM IV (%)", "x": 1.02, "len": 0.68},
            hovertemplate="Time: %{x|%H:%M}<br>DTE: %{y}<br>ATM IV: %{z:.2f}%<extra></extra>",
            name="ATM IV",
        ),
        row=1,
        col=2,
    )

    label = selected_minute.tz_convert(NY).strftime("%H:%M ET")
    session_label = selected_minute.tz_convert(NY).strftime("%Y-%m-%d")
    figure_title = title or f"IV Surface — {session_label}"
    fig.update_layout(
        title={"text": figure_title, "x": 0.5},
        template="plotly_white",
        height=680,
        margin={"l": 30, "r": 45, "t": 90, "b": 45},
        legend={"orientation": "h", "y": -0.08},
        scene={
            "xaxis_title": "Option delta",
            "yaxis_title": "DTE (trading sessions)",
            "zaxis_title": "Implied volatility (%)",
            "annotations": [
                {
                    "x": float(delta_axis[0]),
                    "y": float(tenors.min()),
                    "z": float(np.nanmax(iv_grid)),
                    "text": label,
                    "showarrow": False,
                }
            ],
        },
    )
    fig.update_xaxes(title_text="Time (ET)", row=1, col=2)
    fig.update_yaxes(title_text="DTE (trading sessions)", row=1, col=2)
    return fig


def write_iv_surface_html(figure, output_path: Path) -> Path:
    """Write a Plotly figure as a standalone interactive HTML document."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        output,
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True, "displaylogo": False},
    )
    logger.info("Wrote interactive IV-surface chart to %s", output)
    return output
