"""Layer 5: Extensible PlotTypeRegistry and Plotly payload builders for all 18 plot types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from plotscope.adapters.base import DatasetContent, _py_scalar
from plotscope.datasets.downsampling import select_downsampled_indices, viewport_indices
from plotscope.datasets.manager import DatasetManager
from plotscope.plots.spec import PlotSpec
from plotscope.transforms.pipeline import TransformManager, apply_filter_conditions

import colorsys

# 24 high-contrast perceptually distinct colors (designed for both dark & light themes)
PALETTE = [
    "#38bdf8",  # 0 sky blue
    "#f97316",  # 1 vivid orange
    "#22c55e",  # 2 emerald green
    "#e879f9",  # 3 orchid magenta
    "#ef4444",  # 4 coral red
    "#facc15",  # 5 bright yellow
    "#14b8a6",  # 6 teal
    "#818cf8",  # 7 periwinkle indigo
    "#fb7185",  # 8 rose pink
    "#84cc16",  # 9 lime
    "#06b6d4",  # 10 cyan
    "#fb923c",  # 11 warm amber-orange
    "#a855f7",  # 12 royal purple
    "#34d399",  # 13 mint
    "#f43f5e",  # 14 crimson
    "#fde047",  # 15 lemon
    "#60a5fa",  # 16 cornflower
    "#c084fc",  # 17 lavender
    "#2dd4bf",  # 18 turquoise
    "#f59e0b",  # 19 gold
    "#4ade80",  # 20 spring green
    "#f472b6",  # 21 hot pink
    "#93c5fd",  # 22 ice blue
    "#a3e635",  # 23 chartreuse
]

MARKER_SYMBOLS = [
    "circle",
    "diamond",
    "square",
    "triangle-up",
    "cross",
    "x",
    "triangle-down",
    "star",
]


def get_series_color(idx: int) -> str:
    """Return a high-contrast color; uses curated 24-color palette then golden-angle HSL."""
    if idx < len(PALETTE):
        return PALETTE[idx]
    hue = ((idx * 137.50776405) % 360.0) / 360.0
    band = (idx - len(PALETTE)) % 3
    lightness = (0.62, 0.50, 0.72)[band]
    saturation = (0.85, 0.75, 0.90)[band]
    r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def get_marker_symbol(idx: int, total_groups: int, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    if total_groups > 12:
        return MARKER_SYMBOLS[(idx // 12) % len(MARKER_SYMBOLS)]
    return "circle"


_HOVER_PRIORITY_COLS = (
    "name", "sample_name", "filename", "file", "path", "id", "sample_id",
    "label", "digit", "class", "category", "cluster", "target",
    "dataset", "domain", "experiment", "model", "run", "seed", "split",
    "timestamp", "time", "epoch", "step",
)


def _select_hover_columns(c: DatasetContent, exclude: set[str], max_cols: int = 6) -> list[str]:
    col_lower = {col.lower(): col for col in c.column_names}
    chosen: list[str] = []
    for key in _HOVER_PRIORITY_COLS:
        col = col_lower.get(key)
        if col and col not in exclude and col not in chosen and not col.startswith("_"):
            chosen.append(col)
            if len(chosen) >= max_cols:
                return chosen
    for col in c.column_names:
        if col not in exclude and col not in chosen and not col.startswith("_"):
            chosen.append(col)
            if len(chosen) >= max_cols:
                break
    return chosen


def _build_scatter_hovertext(
    c: DatasetContent,
    indices: np.ndarray,
    *,
    exclude_cols: set[str],
    highlight_col: str | None = None,
) -> list[str]:
    """Generate informative per-point hover text showing Sample ID + key metadata columns."""
    hover_cols = _select_hover_columns(c, exclude=exclude_cols, max_cols=6)
    if highlight_col and highlight_col in c.columns and highlight_col not in hover_cols and not highlight_col.startswith("_"):
        hover_cols = [highlight_col] + hover_cols[:5]

    has_orig_sid = "_original_sample_id" in c.columns
    has_src_ds = "_source_dataset_id" in c.columns

    texts: list[str] = []
    for i in indices.tolist():
        sid = int(c.sample_ids[i])
        parts = [f"<b>Sample #{sid}</b>"]
        if has_orig_sid and has_src_ds:
            parts[0] = f"<b>Sample #{int(c.columns['_original_sample_id'][i])}</b> ({_py_scalar(c.columns['_source_dataset_id'][i])})"
        for col in hover_cols:
            v = _py_scalar(c.columns[col][i])
            if v is None or v == "":
                continue
            if isinstance(v, float):
                val_s = f"{v:.4g}"
            else:
                val_s = str(v)
                if len(val_s) > 48:
                    val_s = val_s[:45] + "..."
            parts.append(f"{col}: {val_s}")
        texts.append("<br>".join(parts))
    return texts


def _hex_to_rgba(hex_color: str, alpha: float = 0.18) -> str:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    return f"rgba(56,189,248,{alpha})"


def _to_json_list(arr: np.ndarray) -> list[Any]:
    if np.issubdtype(arr.dtype, np.floating):
        return [None if (np.isnan(x) or np.isinf(x)) else float(x) for x in arr.tolist()]
    if np.issubdtype(arr.dtype, np.integer):
        return [int(x) for x in arr.tolist()]
    if np.issubdtype(arr.dtype, np.bool_):
        return [bool(x) for x in arr.tolist()]
    return [_py_scalar(x) for x in arr.tolist()]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class RenderContext:
    dataset_manager: DatasetManager
    transform_manager: TransformManager
    x_min: float | None = None
    x_max: float | None = None
    max_points: int | None = None
    annotations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RenderResult:
    traces: list[dict[str, Any]]
    layout: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)
    downsampled: bool = False
    warnings: list[str] = field(default_factory=list)
    active_dataset_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "traces": self.traces,
            "layout": self.layout,
            "meta": self.meta,
            "downsampled": self.downsampled,
            "warnings": self.warnings,
            "active_dataset_id": self.active_dataset_id,
        }


BuilderFn = Callable[[PlotSpec, RenderContext], RenderResult]


class PlotTypeRegistry:
    """Extensible registry mapping plot_type -> builder function."""

    def __init__(self) -> None:
        self._builders: dict[str, BuilderFn] = {}

    def register(self, plot_type: str, builder: BuilderFn | None = None) -> Any:
        if builder is not None:
            self._builders[plot_type] = builder
            return builder

        def _decorator(fn: BuilderFn) -> BuilderFn:
            self._builders[plot_type] = fn
            return fn

        return _decorator

    def get(self, plot_type: str) -> BuilderFn:
        if plot_type not in self._builders:
            raise ValueError(f"Unsupported plot type: '{plot_type}'")
        return self._builders[plot_type]

    def list_types(self) -> list[str]:
        return sorted(self._builders.keys())


def _resolve_primary_content(
    spec: PlotSpec, ctx: RenderContext
) -> tuple[DatasetContent, str, dict[str, Any] | None]:
    entry = ctx.dataset_manager.resolve_source(dataset_id=spec.dataset_id, source=spec.source)
    active_id = entry.dataset_id
    provenance = entry.provenance
    steps = spec.normalized_transforms()

    # Joint multi-dataset embedding if `series` are provided on an embedding plot
    extra_ids: list[str] = []
    if spec.type == "embedding" and spec.series:
        for s in spec.series:
            se = ctx.dataset_manager.resolve_source(dataset_id=s.dataset_id, source=s.source)
            if se.dataset_id != active_id:
                extra_ids.append(se.dataset_id)

    if steps:
        job = ctx.transform_manager.run_pipeline(
            active_id, steps, async_mode=False, extra_dataset_ids=extra_ids or None
        )
        if job.status != "completed" or not job.derived_dataset_id:
            raise ValueError(f"Transform failed: {job.error or job.message}")
        active_id = job.derived_dataset_id
        entry = ctx.dataset_manager.get(active_id)
        provenance = entry.provenance

    content = entry.content
    if spec.filter:
        content = apply_filter_conditions(
            content, [f.model_dump() for f in spec.filter]
        )
    return content, active_id, provenance


def _axis_title(col: str | None, custom: str | None, unit: str | None, content: DatasetContent | None = None) -> str:
    label = custom or (col or "")
    u = unit or (content.units.get(col) if (content and col) else None)
    if u and label and f"[{u}]" not in label and f"({u})" not in label:
        return f"{label} [{u}]"
    return label


def _base_layout(spec: PlotSpec, content: DatasetContent | None = None, *, is_3d: bool = False) -> dict[str, Any]:
    x_label = _axis_title(spec.x, spec.axis_label.x, spec.unit.x, content)
    y_col = spec.y[0] if isinstance(spec.y, list) and spec.y else (spec.y if isinstance(spec.y, str) else None)
    y_label = _axis_title(y_col, spec.axis_label.y, spec.unit.y, content)
    z_label = _axis_title(spec.z, spec.axis_label.z, spec.unit.z, content)

    legend_cfg: dict[str, Any] = {"orientation": spec.legend.orientation}
    if spec.legend.position == "top":
        legend_cfg.update({"orientation": "h", "y": 1.08, "x": 0.0})
    elif spec.legend.position == "bottom":
        legend_cfg.update({"orientation": "h", "y": -0.18, "x": 0.0})
    elif spec.legend.position == "inside_tr":
        legend_cfg.update({"x": 0.98, "xanchor": "right", "y": 0.98, "yanchor": "top"})
    elif spec.legend.position == "inside_tl":
        legend_cfg.update({"x": 0.02, "xanchor": "left", "y": 0.98, "yanchor": "top"})

    layout: dict[str, Any] = {
        "title": {"text": spec.title or spec.plot_id, "x": 0.02, "xanchor": "left"},
        "showlegend": spec.legend.show,
        "legend": legend_cfg,
        "hovermode": spec.interaction.hovermode,
        "dragmode": spec.interaction.dragmode,
        "uirevision": spec.plot_id,
        "margin": {"l": 64, "r": 28, "t": 54, "b": 54},
    }

    if is_3d:
        scene: dict[str, Any] = {
            "xaxis": {"title": x_label, **({"type": "log"} if spec.axis_scale.x == "log" else {})},
            "yaxis": {"title": y_label, **({"type": "log"} if spec.axis_scale.y == "log" else {})},
            "zaxis": {"title": z_label, **({"type": "log"} if spec.axis_scale.z == "log" else {})},
        }
        if spec.axis_range.x:
            scene["xaxis"]["range"] = spec.axis_range.x
        if spec.axis_range.y:
            scene["yaxis"]["range"] = spec.axis_range.y
        if spec.axis_range.z:
            scene["zaxis"]["range"] = spec.axis_range.z
        if spec.view_state and spec.view_state.camera:
            scene["camera"] = spec.view_state.camera
        layout["scene"] = scene
    else:
        xaxis: dict[str, Any] = {
            "title": x_label,
            **({"type": "log"} if spec.axis_scale.x == "log" else {}),
            "showspikes": spec.interaction.crosshair,
            "spikemode": "across",
            "spikesnap": "cursor",
            "spikethickness": 1,
            "spikedash": "dot",
        }
        yaxis: dict[str, Any] = {
            "title": y_label,
            **({"type": "log"} if spec.axis_scale.y == "log" else {}),
            "showspikes": spec.interaction.crosshair,
            "spikemode": "across",
            "spikesnap": "cursor",
            "spikethickness": 1,
            "spikedash": "dot",
        }
        if spec.axis_range.x:
            xaxis["range"] = spec.axis_range.x
        if spec.axis_range.y:
            yaxis["range"] = spec.axis_range.y
        if spec.view_state:
            if spec.view_state.x_range:
                xaxis["range"] = spec.view_state.x_range
            if spec.view_state.y_range:
                yaxis["range"] = spec.view_state.y_range
        layout["xaxis"] = xaxis
        layout["yaxis"] = yaxis

    return layout


def _apply_annotations_to_layout(layout: dict[str, Any], annotations: list[dict[str, Any]]) -> None:
    if not annotations:
        return
    plotly_anns = list(layout.get("annotations") or [])
    plotly_shapes = list(layout.get("shapes") or [])

    for ann in annotations:
        kind = ann.get("kind", "point")
        color = ann.get("color", "#f59e0b")
        text = ann.get("text", "")
        if kind == "vline" and ann.get("x") is not None:
            plotly_shapes.append(
                {
                    "type": "line",
                    "xref": "x",
                    "yref": "paper",
                    "x0": ann["x"],
                    "x1": ann["x"],
                    "y0": 0,
                    "y1": 1,
                    "line": {"color": color, "width": 2, "dash": "dash"},
                }
            )
            if text:
                plotly_anns.append(
                    {
                        "x": ann["x"],
                        "y": 0.98,
                        "xref": "x",
                        "yref": "paper",
                        "text": text,
                        "showarrow": False,
                        "bgcolor": "rgba(15,23,42,0.85)",
                        "bordercolor": color,
                        "font": {"color": "#f8fafc", "size": 11},
                    }
                )
        elif kind == "hline" and ann.get("y") is not None:
            plotly_shapes.append(
                {
                    "type": "line",
                    "xref": "paper",
                    "yref": "y",
                    "x0": 0,
                    "x1": 1,
                    "y0": ann["y"],
                    "y1": ann["y"],
                    "line": {"color": color, "width": 2, "dash": "dash"},
                }
            )
            if text:
                plotly_anns.append(
                    {
                        "x": 0.98,
                        "y": ann["y"],
                        "xref": "paper",
                        "yref": "y",
                        "text": text,
                        "showarrow": False,
                        "bgcolor": "rgba(15,23,42,0.85)",
                        "bordercolor": color,
                        "font": {"color": "#f8fafc", "size": 11},
                    }
                )
        elif kind == "region" and ann.get("x0") is not None and ann.get("x1") is not None:
            plotly_shapes.append(
                {
                    "type": "rect",
                    "xref": "x",
                    "yref": "paper",
                    "x0": ann["x0"],
                    "x1": ann["x1"],
                    "y0": 0,
                    "y1": 1,
                    "fillcolor": _hex_to_rgba(color, 0.18),
                    "line": {"color": color, "width": 1},
                }
            )
            if text:
                plotly_anns.append(
                    {
                        "x": ann["x0"],
                        "y": 0.97,
                        "xref": "x",
                        "yref": "paper",
                        "xanchor": "left",
                        "text": text,
                        "showarrow": False,
                        "bgcolor": "rgba(15,23,42,0.85)",
                        "bordercolor": color,
                        "font": {"color": "#f8fafc", "size": 11},
                    }
                )
        elif ann.get("x") is not None and ann.get("y") is not None:
            plotly_anns.append(
                {
                    "x": ann["x"],
                    "y": ann["y"],
                    "text": text or "Note",
                    "showarrow": kind == "point",
                    "arrowhead": 2,
                    "arrowcolor": color,
                    "bgcolor": "rgba(15,23,42,0.88)",
                    "bordercolor": color,
                    "font": {"color": "#f8fafc", "size": 11},
                }
            )

    if plotly_anns:
        layout["annotations"] = plotly_anns
    if plotly_shapes:
        layout["shapes"] = plotly_shapes


def _make_customdata(
    sample_ids: np.ndarray,
    timestamps: np.ndarray | None = None,
) -> list[list[Any]]:
    if timestamps is not None:
        return [
            [int(sid), _py_scalar(ts)]
            for sid, ts in zip(sample_ids.tolist(), timestamps.tolist())
        ]
    return [[int(sid), None] for sid in sample_ids.tolist()]


def _apply_backend_overrides(result: RenderResult, spec: PlotSpec) -> RenderResult:
    if not spec.backend_options:
        return result
    if isinstance(spec.backend_options.get("layout"), dict):
        result.layout = _deep_merge(result.layout, spec.backend_options["layout"])
    if isinstance(spec.backend_options.get("trace"), dict):
        t_ov = spec.backend_options["trace"]
        result.traces = [_deep_merge(t, t_ov) for t in result.traces]
    return result


def _downsample_xy(
    x: np.ndarray,
    y: np.ndarray,
    sample_ids: np.ndarray,
    timestamps: np.ndarray | None,
    spec: PlotSpec,
    ctx: RenderContext,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool]:
    idx = viewport_indices(x, x_min=ctx.x_min, x_max=ctx.x_max)
    max_pts = ctx.max_points or spec.interaction.max_points
    method = spec.interaction.downsample
    if method == "auto":
        method = "minmax"
    downsampled = False
    if method != "none" and len(idx) > max_pts and np.issubdtype(y.dtype, np.number):
        sub_idx, downsampled = select_downsampled_indices(
            x[idx], [y[idx]], method=method, max_points=max_pts
        )
        idx = idx[sub_idx]
    ts_out = timestamps[idx] if timestamps is not None else None
    return x[idx], y[idx], sample_ids[idx], ts_out, downsampled


# ---------------------------------------------------------------------------
# Plot Builders
# ---------------------------------------------------------------------------

def _build_line_or_timeseries(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    traces: list[dict[str, Any]] = []
    any_downsampled = False
    warnings: list[str] = []
    primary_content: DatasetContent | None = None
    active_dataset_id: str | None = None
    total_raw_points = 0

    if spec.series:
        for idx, s in enumerate(spec.series):
            entry = ctx.dataset_manager.resolve_source(
                dataset_id=s.dataset_id or spec.dataset_id,
                source=s.source or spec.source,
            )
            c = entry.content
            if primary_content is None:
                primary_content = c
                active_dataset_id = entry.dataset_id
            if s.filter:
                c = apply_filter_conditions(c, [f.model_dump() for f in s.filter])
            x_col = s.x or spec.x or c.timestamp_col
            y_col = s.y
            if not y_col:
                continue
            x_arr = c.columns[x_col] if (x_col and x_col in c.columns) else np.arange(c.row_count)
            y_arr = c.columns[y_col]
            ts_col = s.timestamp_col or spec.timestamp_col or c.timestamp_col
            ts_arr = c.columns[ts_col] if (ts_col and ts_col in c.columns) else None
            total_raw_points += len(y_arr)
            xd, yd, sid, tsd, ds = _downsample_xy(x_arr, y_arr, c.sample_ids, ts_arr, spec, ctx)
            any_downsampled = any_downsampled or ds
            color = (s.line_style.color if s.line_style and s.line_style.color else get_series_color(idx))
            line_cfg: dict[str, Any] = {"color": color, "width": (s.line_style.width if s.line_style and s.line_style.width else 2)}
            if s.line_style and s.line_style.dash:
                line_cfg["dash"] = s.line_style.dash
            if s.line_style and s.line_style.shape:
                line_cfg["shape"] = s.line_style.shape
            trace: dict[str, Any] = {
                "type": "scatter",
                "mode": "lines",
                "name": s.name or f"{entry.name}:{y_col}",
                "x": _to_json_list(xd),
                "y": _to_json_list(yd),
                "customdata": _make_customdata(sid, tsd),
                "line": line_cfg,
            }
            if s.error_y and s.error_y in c.columns and not ds:
                trace["error_y"] = {"type": "data", "array": _to_json_list(c.columns[s.error_y]), "visible": True}
            traces.append(trace)
    else:
        c, active_dataset_id, _ = _resolve_primary_content(spec, ctx)
        primary_content = c
        x_col = spec.x or c.timestamp_col
        y_cols = (
            spec.y
            if isinstance(spec.y, list)
            else ([spec.y] if isinstance(spec.y, str) else [col for col in c.numeric_columns() if col != x_col][:4])
        )
        ts_col = spec.timestamp_col or c.timestamp_col
        ts_arr_full = c.columns[ts_col] if (ts_col and ts_col in c.columns) else None

        if spec.group and spec.group in c.columns:
            groups = list(dict.fromkeys(_py_scalar(v) for v in c.columns[spec.group]))
            color_idx = 0
            for gval in groups:
                mask = np.array([_py_scalar(v) == gval for v in c.columns[spec.group]], dtype=bool)
                x_g = c.columns[x_col][mask] if (x_col and x_col in c.columns) else np.arange(int(mask.sum()))
                sid_g = c.sample_ids[mask]
                ts_g = ts_arr_full[mask] if ts_arr_full is not None else None
                for yc in y_cols:
                    y_g = c.columns[yc][mask]
                    total_raw_points += len(y_g)
                    xd, yd, sid, tsd, ds = _downsample_xy(x_g, y_g, sid_g, ts_g, spec, ctx)
                    any_downsampled = any_downsampled or ds
                    col_hex = get_series_color(color_idx)
                    color_idx += 1
                    trace_name = f"{gval}" if len(y_cols) == 1 else f"{gval} · {yc}"
                    traces.append(
                        {
                            "type": "scatter",
                            "mode": "lines",
                            "name": trace_name,
                            "x": _to_json_list(xd),
                            "y": _to_json_list(yd),
                            "customdata": _make_customdata(sid, tsd),
                            "line": {
                                "color": col_hex,
                                "width": spec.line_style.width or 2,
                                **({"dash": spec.line_style.dash} if spec.line_style.dash else {}),
                            },
                        }
                    )
        else:
            x_arr = c.columns[x_col] if (x_col and x_col in c.columns) else np.arange(c.row_count)
            for idx, yc in enumerate(y_cols):
                y_arr = c.columns[yc]
                total_raw_points += len(y_arr)
                xd, yd, sid, tsd, ds = _downsample_xy(x_arr, y_arr, c.sample_ids, ts_arr_full, spec, ctx)
                any_downsampled = any_downsampled or ds
                col_hex = get_series_color(idx)
                trace = {
                    "type": "scatter",
                    "mode": "lines",
                    "name": yc,
                    "x": _to_json_list(xd),
                    "y": _to_json_list(yd),
                    "customdata": _make_customdata(sid, tsd),
                    "line": {
                        "color": col_hex,
                        "width": spec.line_style.width or 2,
                        **({"dash": spec.line_style.dash} if spec.line_style.dash else {}),
                    },
                }
                if spec.error_y and spec.error_y in c.columns and not ds:
                    trace["error_y"] = {
                        "type": "data",
                        "array": _to_json_list(c.columns[spec.error_y]),
                        "visible": True,
                    }
                traces.append(trace)

            # Optional confidence band (lower_y / upper_y)
            if spec.lower_y and spec.upper_y and spec.lower_y in c.columns and spec.upper_y in c.columns:
                xl = _to_json_list(x_arr)
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{spec.upper_y}",
                        "x": xl,
                        "y": _to_json_list(c.columns[spec.upper_y]),
                        "line": {"width": 0},
                        "showlegend": False,
                        "hoverinfo": "skip",
                    }
                )
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": "Confidence Band",
                        "x": xl,
                        "y": _to_json_list(c.columns[spec.lower_y]),
                        "line": {"width": 0},
                        "fill": "tonexty",
                        "fillcolor": _hex_to_rgba(PALETTE[0], 0.2),
                        "hoverinfo": "skip",
                    }
                )

    layout = _base_layout(spec, primary_content)
    if spec.type == "synced_timeseries":
        layout["hovermode"] = "x unified"
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(
        traces=traces,
        layout=layout,
        meta={
            "plot_type": spec.type,
            "raw_points": total_raw_points,
            "timestamp_col": spec.timestamp_col or (primary_content.timestamp_col if primary_content else None),
        },
        downsampled=any_downsampled,
        warnings=warnings,
        active_dataset_id=active_dataset_id,
    )


def _build_error_band(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    x_col = spec.x or c.timestamp_col
    y_col = spec.y if isinstance(spec.y, str) else (spec.y[0] if isinstance(spec.y, list) and spec.y else c.numeric_columns()[0])
    x_arr = c.columns[x_col] if (x_col and x_col in c.columns) else np.arange(c.row_count)
    y_arr = np.asarray(c.columns[y_col], dtype=np.float64)

    if spec.lower_y and spec.upper_y and spec.lower_y in c.columns and spec.upper_y in c.columns:
        lo = np.asarray(c.columns[spec.lower_y], dtype=np.float64)
        hi = np.asarray(c.columns[spec.upper_y], dtype=np.float64)
    elif spec.error_y and spec.error_y in c.columns:
        err = np.asarray(c.columns[spec.error_y], dtype=np.float64)
        lo = y_arr - err
        hi = y_arr + err
    else:
        return _build_line_or_timeseries(spec, ctx)

    xl = _to_json_list(x_arr)
    col_hex = PALETTE[0]
    traces = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"{y_col} upper",
            "x": xl,
            "y": _to_json_list(hi),
            "line": {"width": 0},
            "showlegend": False,
            "hoverinfo": "skip",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"{y_col} ± band",
            "x": xl,
            "y": _to_json_list(lo),
            "line": {"width": 0},
            "fill": "tonexty",
            "fillcolor": _hex_to_rgba(col_hex, 0.22),
            "hoverinfo": "skip",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": y_col,
            "x": xl,
            "y": _to_json_list(y_arr),
            "customdata": _make_customdata(c.sample_ids),
            "line": {"color": col_hex, "width": 2.2},
        },
    ]
    layout = _base_layout(spec, c)
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(traces=traces, layout=layout, meta={"plot_type": "error_band"}, active_dataset_id=active_id)


def _build_learning_curve(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    """Multi-experiment, multi-seed learning curve with mean line and ±1σ shaded band."""
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    x_col = spec.x or next((k for k in ("epoch", "step", "iteration") if k in c.columns), c.column_names[0])
    y_cols = (
        spec.y
        if isinstance(spec.y, list)
        else ([spec.y] if isinstance(spec.y, str) else [col for col in c.numeric_columns() if col != x_col and "seed" not in col.lower()][:2])
    )
    group_col = spec.group or next((k for k in ("experiment", "model", "run", "method") if k in c.columns), None)

    traces: list[dict[str, Any]] = []
    color_idx = 0

    groups = (
        list(dict.fromkeys(_py_scalar(v) for v in c.columns[group_col]))
        if (group_col and group_col in c.columns)
        else [None]
    )

    for gval in groups:
        if gval is not None:
            gmask = np.array([_py_scalar(v) == gval for v in c.columns[group_col]], dtype=bool)
        else:
            gmask = np.ones(c.row_count, dtype=bool)
        xs_all = np.asarray(c.columns[x_col][gmask], dtype=np.float64)
        uniq_x = np.unique(xs_all[np.isfinite(xs_all)])
        uniq_x.sort()

        for yi, yc in enumerate(y_cols):
            ys_all = np.asarray(c.columns[yc][gmask], dtype=np.float64)
            means = []
            stds = []
            counts = []
            for xv in uniq_x:
                vals = ys_all[xs_all == xv]
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    means.append(float(np.mean(vals)))
                    stds.append(float(np.std(vals)))
                    counts.append(len(vals))
                else:
                    means.append(np.nan)
                    stds.append(0.0)
                    counts.append(0)
            m_arr = np.asarray(means, dtype=np.float64)
            s_arr = np.asarray(stds, dtype=np.float64)
            hi = m_arr + s_arr
            lo = np.maximum(m_arr - s_arr, 1e-12) if spec.axis_scale.y == "log" else (m_arr - s_arr)

            col_hex = get_series_color(color_idx)
            dash = "solid" if yi == 0 else "dash"
            color_idx += 1
            label = f"{gval} ({yc})" if gval is not None and len(y_cols) > 1 else (str(gval) if gval is not None else yc)
            xl = _to_json_list(uniq_x)

            has_spread = bool(np.any(s_arr > 0))
            if has_spread:
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{label} +std",
                        "x": xl,
                        "y": _to_json_list(hi),
                        "line": {"width": 0},
                        "showlegend": False,
                        "hoverinfo": "skip",
                        "legendgroup": label,
                    }
                )
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{label} ±std",
                        "x": xl,
                        "y": _to_json_list(lo),
                        "line": {"width": 0},
                        "fill": "tonexty",
                        "fillcolor": _hex_to_rgba(col_hex, 0.18),
                        "showlegend": False,
                        "hoverinfo": "skip",
                        "legendgroup": label,
                    }
                )

            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": label,
                    "legendgroup": label,
                    "x": xl,
                    "y": _to_json_list(m_arr),
                    "customdata": [[int(i), float(sd)] for i, sd in enumerate(s_arr.tolist())],
                    "line": {"color": col_hex, "width": 2.2, "dash": dash},
                    "hovertemplate": f"<b>{label}</b><br>{x_col}: %{{x}}<br>{yc}: %{{y:.5g}} ± %{{customdata[1]:.4g}}<extra></extra>",
                }
            )

    layout = _base_layout(spec, c)
    layout["hovermode"] = "x unified"
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(
        traces=traces,
        layout=layout,
        meta={"plot_type": "learning_curve", "groups": [str(g) for g in groups if g is not None]},
        active_dataset_id=active_id,
    )


def _build_scatter_or_embedding(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, provenance = _resolve_primary_content(spec, ctx)
    x_col = spec.x or next((col for col in c.column_names if col.endswith("_0")), c.numeric_columns()[0])
    y_col = (
        spec.y
        if isinstance(spec.y, str)
        else (
            spec.y[0]
            if isinstance(spec.y, list) and spec.y
            else next((col for col in c.column_names if col.endswith("_1")), c.numeric_columns()[min(1, len(c.numeric_columns()) - 1)])
        )
    )
    z_col = spec.z
    is_3d = bool(z_col and z_col in c.columns) or spec.type == "scatter_3d"
    if is_3d and not z_col:
        z_col = next((col for col in c.column_names if col.endswith("_2")), c.numeric_columns()[min(2, len(c.numeric_columns()) - 1)])

    n = c.row_count
    use_webgl = (
        spec.interaction.use_webgl
        if spec.interaction.use_webgl is not None
        else (n > 5000 and not is_3d)
    )
    trace_type = "scatter3d" if is_3d else ("scattergl" if use_webgl else "scatter")
    warnings: list[str] = []
    if trace_type in ("scattergl", "scatter3d"):
        warnings.append("webgl_rasterized_in_svg")

    ts_col = spec.timestamp_col or c.timestamp_col
    ts_arr = c.columns[ts_col] if (ts_col and ts_col in c.columns) else None
    color_col = spec.color
    group_col = spec.group

    traces: list[dict[str, Any]] = []
    # Split into discrete traces when color or group is categorical / low-cardinality integer
    # (e.g. MNIST digit 0..9, labels, clusters -> separate color + legend toggle per class!)
    split_col = None
    if color_col and color_col in c.columns:
        arr = c.columns[color_col]
        n_uniq = len(np.unique(arr.astype(str))) if len(arr) > 0 else 0
        is_str_or_bool = arr.dtype.kind in ("U", "S", "O", "b")
        is_int_class = np.issubdtype(arr.dtype, np.integer) and n_uniq <= 40
        is_low_card = n_uniq <= 24
        if is_str_or_bool or is_int_class or color_col in c.categorical_columns() or is_low_card:
            split_col = color_col
    elif group_col and group_col in c.columns:
        split_col = group_col

    marker_size = spec.marker.size or (4 if is_3d else 7)
    marker_opacity = spec.marker.opacity if spec.marker.opacity is not None else 0.85
    coord_exclude = {col for col in (x_col, y_col, z_col) if col}
    coord_tpl = (
        f"{x_col}: %{{x:.4g}}, {y_col}: %{{y:.4g}}, {z_col}: %{{z:.4g}}"
        if is_3d
        else f"{x_col}: %{{x:.4g}}, {y_col}: %{{y:.4g}}"
    )
    hover_tpl = f"%{{hovertext}}<br><span style='opacity:0.75'>{coord_tpl}</span><extra>%{{fullData.name}}</extra>"

    if split_col:
        raw_vals = [_py_scalar(v) for v in c.columns[split_col]]
        uniq_vals = list(dict.fromkeys(raw_vals))
        try:
            if all(isinstance(v, (int, float)) for v in uniq_vals if v is not None):
                uniq_vals.sort(key=lambda v: (v is None, v))
        except TypeError:
            pass
        total_groups = len(uniq_vals)
        for idx, val in enumerate(uniq_vals):
            mask = np.array([v == val for v in raw_vals], dtype=bool)
            pos_idx = np.flatnonzero(mask)
            htext = _build_scatter_hovertext(
                c, pos_idx, exclude_cols=coord_exclude, highlight_col=split_col
            )
            tr: dict[str, Any] = {
                "type": trace_type,
                "mode": "markers",
                "name": str(val),
                "x": _to_json_list(c.columns[x_col][mask]),
                "y": _to_json_list(c.columns[y_col][mask]),
                "customdata": _make_customdata(
                    c.sample_ids[mask], ts_arr[mask] if ts_arr is not None else None
                ),
                "hovertext": htext,
                "hovertemplate": hover_tpl,
                "marker": {
                    "color": get_series_color(idx),
                    "size": _resolve_marker_size(c, spec.size, mask, marker_size),
                    "opacity": marker_opacity,
                    "symbol": get_marker_symbol(idx, total_groups, spec.marker.symbol),
                },
            }
            if is_3d and z_col:
                tr["z"] = _to_json_list(c.columns[z_col][mask])
            traces.append(tr)
    else:
        marker: dict[str, Any] = {
            "size": _resolve_marker_size(c, spec.size, None, marker_size),
            "opacity": marker_opacity,
        }
        if color_col and color_col in c.columns:
            marker["color"] = _to_json_list(c.columns[color_col])
            marker["colorscale"] = spec.marker.colorscale or "Viridis"
            marker["showscale"] = True
            marker["colorbar"] = {"title": color_col}
        else:
            marker["color"] = spec.marker.color or get_series_color(0)
        htext = _build_scatter_hovertext(
            c, np.arange(n, dtype=np.int64), exclude_cols=coord_exclude, highlight_col=color_col
        )
        tr = {
            "type": trace_type,
            "mode": "markers",
            "name": spec.title or y_col,
            "x": _to_json_list(c.columns[x_col]),
            "y": _to_json_list(c.columns[y_col]),
            "customdata": _make_customdata(c.sample_ids, ts_arr),
            "hovertext": htext,
            "hovertemplate": hover_tpl,
            "marker": marker,
        }
        if is_3d and z_col:
            tr["z"] = _to_json_list(c.columns[z_col])
        traces.append(tr)

    layout = _base_layout(spec, c, is_3d=is_3d)
    if spec.type == "embedding" and not is_3d and spec.interaction.dragmode == "zoom":
        layout["dragmode"] = "lasso"
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(
        traces=traces,
        layout=layout,
        meta={
            "plot_type": spec.type,
            "is_3d": is_3d,
            "raw_points": n,
            "provenance": provenance,
            "explained_variance_ratio": c.metadata.get("pca_explained_variance_ratio"),
            "anchormap_info": c.metadata.get("anchormap_info"),
            "available_columns": [col for col in c.column_names if not col.startswith("_")],
            "categorical_columns": c.categorical_columns(),
            "color_mode": "discrete" if split_col else ("continuous" if color_col else "single"),
            "color_col": color_col or split_col,
        },
        warnings=warnings,
        active_dataset_id=active_id,
    )


def _resolve_marker_size(
    c: DatasetContent,
    size_spec: str | int | float | None,
    mask: np.ndarray | None,
    default_size: int | float,
) -> Any:
    if size_spec is None:
        return default_size
    if isinstance(size_spec, (int, float)):
        return size_spec
    if size_spec in c.columns:
        arr = np.asarray(c.columns[size_spec], dtype=np.float64)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        sub = arr[mask] if mask is not None else arr
        if hi > lo:
            scaled = 6.0 + 18.0 * (sub - lo) / (hi - lo)
            return [float(v) if np.isfinite(v) else float(default_size) for v in scaled]
    return default_size


def _build_trajectory_2d(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    traces: list[dict[str, Any]] = []
    primary_c: DatasetContent | None = None
    active_id: str | None = None

    items: list[tuple[str, DatasetContent, str, str, str | None, dict[str, Any]]] = []
    if spec.series:
        for idx, s in enumerate(spec.series):
            entry = ctx.dataset_manager.resolve_source(
                dataset_id=s.dataset_id or spec.dataset_id,
                source=s.source or spec.source,
            )
            c = entry.content
            if primary_c is None:
                primary_c = c
                active_id = entry.dataset_id
            items.append(
                (
                    s.name or entry.name,
                    c,
                    s.x or spec.x or "x",
                    s.y or (spec.y if isinstance(spec.y, str) else "y"),
                    s.timestamp_col or spec.timestamp_col or c.timestamp_col,
                    {
                        "color": (s.line_style.color if s.line_style and s.line_style.color else get_series_color(idx)),
                        "width": (s.line_style.width if s.line_style and s.line_style.width else 2.4),
                        **({"dash": s.line_style.dash} if s.line_style and s.line_style.dash else {}),
                    },
                )
            )
    else:
        c, active_id, _ = _resolve_primary_content(spec, ctx)
        primary_c = c
        x_col = spec.x or "x"
        y_col = spec.y if isinstance(spec.y, str) else "y"
        items.append((spec.title or "Trajectory", c, x_col, y_col, spec.timestamp_col or c.timestamp_col, {"color": PALETTE[0], "width": 2.4}))

    for name, c, x_col, y_col, ts_col, line_cfg in items:
        xs = c.columns[x_col]
        ys = c.columns[y_col]
        ts = c.columns[ts_col] if (ts_col and ts_col in c.columns) else None
        cd = _make_customdata(c.sample_ids, ts)
        traces.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": name,
                "x": _to_json_list(xs),
                "y": _to_json_list(ys),
                "customdata": cd,
                "line": line_cfg,
                "marker": {"size": 3, "color": line_cfg["color"], "opacity": 0.65},
                "hovertemplate": f"<b>{name}</b><br>{x_col}: %{{x:.3f}}<br>{y_col}: %{{y:.3f}}<br>t: %{{customdata[1]}}<extra></extra>",
            }
        )
        if len(xs) > 0:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{name} start",
                    "x": [_py_scalar(xs[0])],
                    "y": [_py_scalar(ys[0])],
                    "marker": {"size": 10, "symbol": "circle", "color": "#22c55e", "line": {"color": "#ffffff", "width": 1.5}},
                    "showlegend": False,
                }
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{name} end",
                    "x": [_py_scalar(xs[-1])],
                    "y": [_py_scalar(ys[-1])],
                    "marker": {"size": 10, "symbol": "x", "color": "#ef4444", "line": {"color": "#ffffff", "width": 1.5}},
                    "showlegend": False,
                }
            )

    layout = _base_layout(spec, primary_c)
    layout["yaxis"]["scaleanchor"] = "x"
    layout["yaxis"]["scaleratio"] = 1
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(
        traces=traces,
        layout=layout,
        meta={"plot_type": "trajectory_2d", "timestamp_col": primary_c.timestamp_col if primary_c else None},
        active_dataset_id=active_id,
    )


def _build_trajectory_3d(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    traces: list[dict[str, Any]] = []
    primary_c: DatasetContent | None = None
    active_id: str | None = None

    items: list[tuple[str, DatasetContent, str, str, str, str | None, str]] = []
    if spec.series:
        for idx, s in enumerate(spec.series):
            entry = ctx.dataset_manager.resolve_source(
                dataset_id=s.dataset_id or spec.dataset_id,
                source=s.source or spec.source,
            )
            c = entry.content
            if primary_c is None:
                primary_c = c
                active_id = entry.dataset_id
            items.append(
                (
                    s.name or entry.name,
                    c,
                    s.x or spec.x or "x",
                    s.y or (spec.y if isinstance(spec.y, str) else "y"),
                    s.z or spec.z or "z",
                    s.timestamp_col or spec.timestamp_col or c.timestamp_col,
                    s.line_style.color if s.line_style and s.line_style.color else get_series_color(idx),
                )
            )
    else:
        c, active_id, _ = _resolve_primary_content(spec, ctx)
        primary_c = c
        items.append((spec.title or "3D Trajectory", c, spec.x or "x", spec.y if isinstance(spec.y, str) else "y", spec.z or "z", spec.timestamp_col or c.timestamp_col, PALETTE[0]))

    for name, c, xc, yc, zc, ts_col, color in items:
        ts = c.columns[ts_col] if (ts_col and ts_col in c.columns) else None
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": name,
                "x": _to_json_list(c.columns[xc]),
                "y": _to_json_list(c.columns[yc]),
                "z": _to_json_list(c.columns[zc]),
                "customdata": _make_customdata(c.sample_ids, ts),
                "line": {"color": color, "width": 4},
            }
        )

    layout = _base_layout(spec, primary_c, is_3d=True)
    return RenderResult(
        traces=traces,
        layout=layout,
        meta={"plot_type": "trajectory_3d", "is_3d": True},
        warnings=["webgl_rasterized_in_svg"],
        active_dataset_id=active_id,
    )


def _build_bar(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    x_col = spec.x or c.column_names[0]
    y_cols = spec.y if isinstance(spec.y, list) else ([spec.y] if isinstance(spec.y, str) else [c.numeric_columns()[0]])
    traces = []
    for idx, yc in enumerate(y_cols):
        traces.append(
            {
                "type": "bar",
                "name": yc,
                "x": _to_json_list(c.columns[x_col]),
                "y": _to_json_list(c.columns[yc]),
                "customdata": _make_customdata(c.sample_ids),
                "marker": {"color": get_series_color(idx)},
            }
        )
    layout = _base_layout(spec, c)
    layout["barmode"] = "group"
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(traces=traces, layout=layout, meta={"plot_type": "bar"}, active_dataset_id=active_id)


def _build_histogram(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    x_col = spec.x or (spec.y if isinstance(spec.y, str) else c.numeric_columns()[0])
    traces: list[dict[str, Any]] = []
    if spec.group and spec.group in c.columns:
        groups = list(dict.fromkeys(_py_scalar(v) for v in c.columns[spec.group]))
        for idx, g in enumerate(groups):
            mask = np.array([_py_scalar(v) == g for v in c.columns[spec.group]], dtype=bool)
            traces.append(
                {
                    "type": "histogram",
                    "name": str(g),
                    "x": _to_json_list(c.columns[x_col][mask]),
                    "opacity": 0.68,
                    "marker": {"color": get_series_color(idx)},
                }
            )
    else:
        traces.append(
            {
                "type": "histogram",
                "name": x_col,
                "x": _to_json_list(c.columns[x_col]),
                "marker": {"color": PALETTE[0]},
            }
        )
    layout = _base_layout(spec, c)
    layout["barmode"] = "overlay"
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(traces=traces, layout=layout, meta={"plot_type": "histogram"}, active_dataset_id=active_id)


def _build_box_or_violin(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    y_col = spec.y if isinstance(spec.y, str) else (spec.y[0] if isinstance(spec.y, list) and spec.y else c.numeric_columns()[0])
    x_col = spec.x or spec.group or spec.color
    kind = "violin" if spec.type == "violin" else "box"
    traces: list[dict[str, Any]] = []

    if x_col and x_col in c.columns:
        groups = list(dict.fromkeys(_py_scalar(v) for v in c.columns[x_col]))
        for idx, g in enumerate(groups):
            mask = np.array([_py_scalar(v) == g for v in c.columns[x_col]], dtype=bool)
            tr: dict[str, Any] = {
                "type": kind,
                "name": str(g),
                "y": _to_json_list(c.columns[y_col][mask]),
                "marker": {"color": get_series_color(idx)},
            }
            if kind == "violin":
                tr["box"] = {"visible": True}
                tr["meanline"] = {"visible": True}
            traces.append(tr)
    else:
        tr = {"type": kind, "name": y_col, "y": _to_json_list(c.columns[y_col]), "marker": {"color": PALETTE[0]}}
        if kind == "violin":
            tr["box"] = {"visible": True}
        traces.append(tr)

    layout = _base_layout(spec, c)
    _apply_annotations_to_layout(layout, [a.model_dump() for a in spec.annotation] + ctx.annotations)
    return RenderResult(traces=traces, layout=layout, meta={"plot_type": spec.type}, active_dataset_id=active_id)


def _build_heatmap(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    colorscale = spec.marker.colorscale or "Viridis"
    if spec.z and spec.z in c.arrays:
        mat = np.asarray(c.arrays[spec.z], dtype=np.float64)
        trace = {"type": "heatmap", "z": mat.tolist(), "colorscale": colorscale}
    elif spec.x and spec.y and spec.z and isinstance(spec.y, str):
        # Pivot (x, y, z) into matrix
        xs = list(dict.fromkeys(_py_scalar(v) for v in c.columns[spec.x]))
        ys = list(dict.fromkeys(_py_scalar(v) for v in c.columns[spec.y]))
        xi = {v: i for i, v in enumerate(xs)}
        yi = {v: i for i, v in enumerate(ys)}
        grid = np.full((len(ys), len(xs)), np.nan, dtype=np.float64)
        for xv, yv, zv in zip(c.columns[spec.x], c.columns[spec.y], c.columns[spec.z]):
            grid[yi[_py_scalar(yv)], xi[_py_scalar(xv)]] = float(zv)
        trace = {
            "type": "heatmap",
            "x": xs,
            "y": ys,
            "z": [[None if np.isnan(v) else float(v) for v in row] for row in grid],
            "colorscale": colorscale,
        }
    elif c.arrays:
        first_arr = next(iter(c.arrays.values()))
        mat = np.asarray(first_arr, dtype=np.float64)
        trace = {"type": "heatmap", "z": mat.tolist(), "colorscale": colorscale}
    else:
        num_cols = c.numeric_columns()
        mat = np.column_stack([np.asarray(c.columns[col], dtype=np.float64) for col in num_cols])
        trace = {"type": "heatmap", "x": num_cols, "z": mat.tolist(), "colorscale": colorscale}

    layout = _base_layout(spec, c)
    return RenderResult(traces=[trace], layout=layout, meta={"plot_type": "heatmap"}, active_dataset_id=active_id)


def _build_correlation_matrix(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    cols = spec.y if isinstance(spec.y, list) and spec.y else c.numeric_columns()
    cols = [col for col in cols if col in c.columns]

    if cols:
        # Cap huge wide tables to 64 columns to keep heatmap responsive
        if len(cols) > 64:
            cols = cols[:64]
        mat = np.column_stack([np.asarray(c.columns[col], dtype=np.float64) for col in cols])
    elif c.arrays:
        # Fallback for NPY/NPZ 2D numeric arrays without scalar columns
        arr_name, arr = next(iter(c.arrays.items()))
        arr2d = np.asarray(arr, dtype=np.float64)
        if arr2d.ndim != 2 or arr2d.shape[1] == 0:
            raise ValueError(f"Cannot compute correlation matrix from array '{arr_name}' with shape {arr2d.shape}.")
        d = min(arr2d.shape[1], 64)
        mat = arr2d[:, :d]
        cols = [f"{arr_name}_{i}" for i in range(d)]
    else:
        raise ValueError("No numeric columns available to compute correlation matrix.")

    if mat.shape[0] < 2:
        corr = np.eye(len(cols), dtype=np.float64)
    else:
        col_means = np.nanmean(mat, axis=0)
        inds = np.where(~np.isfinite(mat))
        if len(inds[0]) > 0:
            mat = mat.copy()
            mat[inds] = np.take(np.nan_to_num(col_means, nan=0.0), inds[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.atleast_2d(np.corrcoef(mat, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)

    z_list = np.round(corr, 3).tolist()
    trace: dict[str, Any] = {
        "type": "heatmap",
        "x": cols,
        "y": cols,
        "z": z_list,
        "zmin": -1,
        "zmax": 1,
        "colorscale": spec.marker.colorscale or "RdBu",
        "reversescale": True,
        "hovertemplate": "<b>%{y}</b> vs <b>%{x}</b><br>r = %{z:.3f}<extra></extra>",
    }
    if len(cols) <= 20:
        trace["text"] = [[f"{val:.2f}" for val in row] for row in z_list]
        trace["texttemplate"] = "%{text}"
        trace["textfont"] = {"size": 10}

    layout = _base_layout(spec, c)
    layout["xaxis"] = {
        **(layout.get("xaxis") or {}),
        "type": "category",
        "tickangle": -45 if len(cols) > 6 else 0,
        "automargin": True,
    }
    layout["yaxis"] = {
        **(layout.get("yaxis") or {}),
        "type": "category",
        "autorange": "reversed",
        "automargin": True,
    }
    layout["margin"] = {"l": 90, "r": 28, "t": 54, "b": 90}
    return RenderResult(traces=[trace], layout=layout, meta={"plot_type": "correlation_matrix", "columns": cols}, active_dataset_id=active_id)


def _build_confusion_matrix(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    pred_col = spec.x
    true_col = spec.y if isinstance(spec.y, str) else None
    if not pred_col or not true_col:
        raise ValueError("confusion_matrix requires 'x' (predicted) and 'y' (true) columns.")
    preds = [str(_py_scalar(v)) for v in c.columns[pred_col]]
    trues = [str(_py_scalar(v)) for v in c.columns[true_col]]
    labels = sorted(set(preds) | set(trues))
    idx_map = {lb: i for i, lb in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(trues, preds):
        cm[idx_map[t], idx_map[p]] += 1
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums
    text = [[f"{cm[i, j]}\n({norm[i, j]*100:.1f}%)" for j in range(len(labels))] for i in range(len(labels))]
    trace = {
        "type": "heatmap",
        "x": labels,
        "y": labels,
        "z": norm.tolist(),
        "text": text,
        "texttemplate": "%{text}",
        "colorscale": spec.marker.colorscale or "Blues",
        "zmin": 0,
        "zmax": 1,
    }
    layout = _base_layout(spec, c)
    layout["xaxis"] = {**(layout.get("xaxis") or {}), "type": "category", "title": spec.axis_label.x or f"Predicted ({pred_col})", "automargin": True}
    layout["yaxis"] = {**(layout.get("yaxis") or {}), "type": "category", "title": spec.axis_label.y or f"True ({true_col})", "autorange": "reversed", "automargin": True}
    return RenderResult(traces=[trace], layout=layout, meta={"plot_type": "confusion_matrix", "labels": labels}, active_dataset_id=active_id)


def _compute_pareto_indices(
    xs: np.ndarray, ys: np.ndarray, obj_x: str = "min", obj_y: str = "max"
) -> np.ndarray:
    """Return sorted indices of non-dominated Pareto optimal points."""
    sx = xs if obj_x == "min" else -xs
    sy = ys if obj_y == "min" else -ys
    n = len(xs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not (np.isfinite(sx[i]) and np.isfinite(sy[i])):
            is_pareto[i] = False
            continue
        dominated = (sx <= sx[i]) & (sy <= sy[i]) & ((sx < sx[i]) | (sy < sy[i]))
        if np.any(dominated):
            is_pareto[i] = False
    idx = np.flatnonzero(is_pareto)
    order = np.argsort(xs[idx])
    return idx[order]


def _build_pareto_front(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    x_col = spec.x or c.numeric_columns()[0]
    y_col = spec.y if isinstance(spec.y, str) else c.numeric_columns()[1]
    obj_x = spec.pareto_objectives.get("x", "min")
    obj_y = spec.pareto_objectives.get("y", "max")

    xs = np.asarray(c.columns[x_col], dtype=np.float64)
    ys = np.asarray(c.columns[y_col], dtype=np.float64)
    pareto_idx = _compute_pareto_indices(xs, ys, obj_x=obj_x, obj_y=obj_y)

    # Build base scatter traces (grouped by color if categorical)
    scatter_res = _build_scatter_or_embedding(spec, ctx)
    traces = list(scatter_res.traces)
    # Add text labels for models if a model/name column exists
    label_col = next((k for k in ("model", "name", "arch", "experiment") if k in c.columns), None)
    if label_col and len(traces) == 1:
        traces[0]["text"] = [str(_py_scalar(v)) for v in c.columns[label_col]]
        traces[0]["mode"] = "markers+text"
        traces[0]["textposition"] = "top center"

    # Overlay Pareto frontier line
    frontier_labels = (
        [str(_py_scalar(c.columns[label_col][i])) for i in pareto_idx]
        if label_col
        else [f"#{int(c.sample_ids[i])}" for i in pareto_idx]
    )
    traces.append(
        {
            "type": "scatter",
            "mode": "lines+markers+text",
            "name": "Pareto Front",
            "x": _to_json_list(xs[pareto_idx]),
            "y": _to_json_list(ys[pareto_idx]),
            "text": frontier_labels,
            "textposition": "top center",
            "customdata": _make_customdata(c.sample_ids[pareto_idx]),
            "line": {"color": "#f59e0b", "width": 2.5, "dash": "dash"},
            "marker": {"color": "#f59e0b", "size": 11, "symbol": "star", "line": {"color": "#0f172a", "width": 1}},
        }
    )

    layout = scatter_res.layout
    return RenderResult(
        traces=traces,
        layout=layout,
        meta={
            "plot_type": "pareto_front",
            "pareto_objectives": {"x": obj_x, "y": obj_y},
            "pareto_sample_ids": [int(c.sample_ids[i]) for i in pareto_idx],
            "pareto_count": int(len(pareto_idx)),
        },
        active_dataset_id=active_id,
    )


def _build_table(spec: PlotSpec, ctx: RenderContext) -> RenderResult:
    c, active_id, _ = _resolve_primary_content(spec, ctx)
    max_rows = min(c.row_count, 500)
    cols = list(c.columns.keys())
    header_vals = ["_sample_id"] + cols
    cell_vals = [[int(v) for v in c.sample_ids[:max_rows]]] + [
        _to_json_list(c.columns[col][:max_rows]) for col in cols
    ]
    trace = {
        "type": "table",
        "header": {"values": header_vals, "align": "left"},
        "cells": {"values": cell_vals, "align": "left"},
    }
    layout = {"title": {"text": spec.title or spec.plot_id}, "margin": {"l": 16, "r": 16, "t": 44, "b": 16}}
    return RenderResult(
        traces=[trace],
        layout=layout,
        meta={"plot_type": "table", "shown_rows": max_rows, "total_rows": c.row_count},
        active_dataset_id=active_id,
    )


def build_default_plot_registry() -> PlotTypeRegistry:
    reg = PlotTypeRegistry()
    reg.register("line", _build_line_or_timeseries)
    reg.register("synced_timeseries", _build_line_or_timeseries)
    reg.register("error_band", _build_error_band)
    reg.register("learning_curve", _build_learning_curve)
    reg.register("scatter", _build_scatter_or_embedding)
    reg.register("scatter_3d", _build_scatter_or_embedding)
    reg.register("embedding", _build_scatter_or_embedding)
    reg.register("trajectory_2d", _build_trajectory_2d)
    reg.register("trajectory_3d", _build_trajectory_3d)
    reg.register("bar", _build_bar)
    reg.register("histogram", _build_histogram)
    reg.register("box", _build_box_or_violin)
    reg.register("violin", _build_box_or_violin)
    reg.register("heatmap", _build_heatmap)
    reg.register("correlation_matrix", _build_correlation_matrix)
    reg.register("confusion_matrix", _build_confusion_matrix)
    reg.register("pareto_front", _build_pareto_front)
    reg.register("table", _build_table)
    return reg
