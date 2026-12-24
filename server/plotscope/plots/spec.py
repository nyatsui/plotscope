"""Layer 4: Declarative PlotSpec v1, SeriesSpec, and strict schema validation."""

from __future__ import annotations

import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from plotscope.datasets.manager import DatasetManager
from plotscope.security import SecurityManager

PLOT_TYPES = (
    "line",
    "scatter",
    "bar",
    "histogram",
    "box",
    "violin",
    "heatmap",
    "error_band",
    "table",
    "trajectory_2d",
    "trajectory_3d",
    "scatter_3d",
    "synced_timeseries",
    "correlation_matrix",
    "confusion_matrix",
    "pareto_front",
    "learning_curve",
    "embedding",
)

PlotTypeLiteral = Literal[
    "line",
    "scatter",
    "bar",
    "histogram",
    "box",
    "violin",
    "heatmap",
    "error_band",
    "table",
    "trajectory_2d",
    "trajectory_3d",
    "scatter_3d",
    "synced_timeseries",
    "correlation_matrix",
    "confusion_matrix",
    "pareto_front",
    "learning_curve",
    "embedding",
]

PLOT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


class AxisDict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    x: Any = None
    y: Any = None
    z: Any = None


class AxisScale(BaseModel):
    model_config = ConfigDict(extra="ignore")
    x: Literal["linear", "log"] = "linear"
    y: Literal["linear", "log"] = "linear"
    z: Literal["linear", "log"] = "linear"


class MarkerSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    size: int | float | None = None
    symbol: str | None = None
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    color: str | None = None
    colorscale: str | None = None


class LineStyleSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    width: float | None = Field(default=None, gt=0)
    dash: Literal["solid", "dot", "dash", "longdash", "dashdot", "longdashdot"] | None = None
    shape: Literal["linear", "spline", "hv", "vh", "hvh", "vhv"] | None = None
    color: str | None = None


class LegendSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    show: bool = True
    position: Literal["top", "bottom", "right", "inside_tr", "inside_tl"] = "right"
    orientation: Literal["v", "h"] = "v"


class FilterCondition(BaseModel):
    column: str
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "between"] = "=="
    value: Any


class AnnotationSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    annotation_id: str = Field(default_factory=lambda: f"ann_{uuid.uuid4().hex[:8]}")
    kind: Literal["point", "text", "vline", "hline", "region"] = "point"
    text: str = ""
    x: float | str | None = None
    y: float | str | None = None
    x0: float | str | None = None
    x1: float | str | None = None
    y0: float | str | None = None
    y1: float | str | None = None
    color: str = "#f59e0b"
    author: str = "user"


class InteractionConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    crosshair: bool = True
    dragmode: Literal["zoom", "pan", "select", "lasso", "orbit", "turntable"] = "zoom"
    sync_group: str | None = None
    hovermode: Literal["closest", "x unified", "x", "y", False] = "closest"
    max_points: int = Field(default=4000, ge=50, le=200000)
    downsample: Literal["auto", "minmax", "lttb", "none"] = "auto"
    use_webgl: bool | None = None


class ExportDefaults(BaseModel):
    model_config = ConfigDict(extra="ignore")
    format: Literal["png", "svg"] = "png"
    width: int = Field(default=1200, ge=100, le=8000)
    height: int = Field(default=800, ge=100, le=8000)
    scale: float = Field(default=2.0, ge=0.5, le=6.0)
    background: str | None = None
    font_size: int | None = Field(default=None, ge=6, le=48)
    show_legend: bool | None = None


class ViewState(BaseModel):
    model_config = ConfigDict(extra="allow")
    x_range: list[float] | None = None
    y_range: list[float] | None = None
    z_range: list[float] | None = None
    camera: dict[str, Any] | None = None
    hidden_traces: list[str] = Field(default_factory=list)


class SeriesSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    dataset_id: str | None = None
    source: str | None = None
    x: str | None = None
    y: str | None = None
    z: str | None = None
    color: str | None = None
    error_y: str | None = None
    lower_y: str | None = None
    upper_y: str | None = None
    timestamp_col: str | None = None
    marker: MarkerSpec | None = None
    line_style: LineStyleSpec | None = None
    filter: list[FilterCondition] = Field(default_factory=list)
    transform: dict[str, Any] | list[dict[str, Any]] | None = None


class PlotSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    schema_version: Literal[1] = 1
    plot_id: str = Field(default_factory=lambda: f"plot_{uuid.uuid4().hex[:8]}")
    dataset_id: str | None = None
    source: str | None = None
    title: str = ""
    type: PlotTypeLiteral = Field(alias="plot_type", default="line")
    x: str | None = None
    y: str | list[str] | None = None
    z: str | None = None
    series: list[SeriesSpec] = Field(default_factory=list)
    color: str | None = None
    group: str | None = None
    size: str | int | float | None = None
    error_y: str | None = None
    lower_y: str | None = None
    upper_y: str | None = None
    timestamp_col: str | None = None
    marker: MarkerSpec = Field(default_factory=MarkerSpec)
    line_style: LineStyleSpec = Field(default_factory=LineStyleSpec)
    axis_label: AxisDict = Field(default_factory=AxisDict)
    unit: AxisDict = Field(default_factory=AxisDict)
    axis_scale: AxisScale = Field(default_factory=AxisScale)
    axis_range: AxisDict = Field(default_factory=AxisDict)
    legend: LegendSpec = Field(default_factory=LegendSpec)
    transform: dict[str, Any] | list[dict[str, Any]] | None = None
    filter: list[FilterCondition] = Field(default_factory=list)
    annotation: list[AnnotationSpec] = Field(default_factory=list)
    interaction: InteractionConfig = Field(default_factory=InteractionConfig)
    export: ExportDefaults = Field(default_factory=ExportDefaults)
    view_state: ViewState | None = None
    pareto_objectives: dict[str, Literal["min", "max"]] = Field(default_factory=dict)
    backend_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize_shorthands(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        # Allow both `type` and `plot_type`
        if "type" in out and "plot_type" not in out:
            out["plot_type"] = out["type"]
        # Shorthand x_scale / y_scale / z_scale -> axis_scale
        scale = dict(out.get("axis_scale") or {})
        for axis in ("x", "y", "z"):
            shorthand = f"{axis}_scale"
            if shorthand in out and out[shorthand]:
                scale[axis] = out.pop(shorthand)
        if scale:
            out["axis_scale"] = scale
        return out

    @field_validator("plot_id")
    @classmethod
    def _validate_plot_id(cls, v: str) -> str:
        if not PLOT_ID_RE.match(v):
            raise ValueError("plot_id must match ^[a-zA-Z0-9_-]{1,128}$")
        return v

    @model_validator(mode="after")
    def _validate_sources_and_backend(self) -> PlotSpec:
        if not self.dataset_id and not self.source and not self.series:
            raise ValueError("PlotSpec must specify 'dataset_id', 'source', or non-empty 'series'.")
        if self.backend_options:
            SecurityManager.validate_safe_backend_options(self.backend_options)
        return self

    def normalized_transforms(self) -> list[dict[str, Any]]:
        if self.transform is None:
            return []
        if isinstance(self.transform, list):
            return list(self.transform)
        return [dict(self.transform)]

    def to_public_dict(self) -> dict[str, Any]:
        d = self.model_dump(by_alias=False, mode="json")
        return d


class PlotValidationError(ValueError):
    """Raised when PlotSpec references invalid columns or incompatible configuration."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def validate_plot_spec_against_datasets(
    spec: PlotSpec,
    dataset_manager: DatasetManager,
) -> dict[str, str]:
    """Validate that all referenced sources exist and referenced columns exist (pre-transform or post-transform).

    Returns mapping of primary/series keys to resolved dataset_ids.
    """
    errors: list[str] = []
    resolved: dict[str, str] = {}
    has_transform = bool(spec.normalized_transforms())

    def _check_col(col: str | None, valid_cols: set[str], label: str) -> None:
        if not col:
            return
        if col in valid_cols or col == "_sample_id":
            return
        # If transforms will synthesize columns (e.g. tsne_0, pca_0, frequency, *_ma5, *_diff), allow post-transform names
        if has_transform:
            return
        errors.append(
            f"Column '{col}' for '{label}' not found. Available columns: {sorted(valid_cols)}"
        )

    if spec.dataset_id or spec.source:
        entry = dataset_manager.resolve_source(dataset_id=spec.dataset_id, source=spec.source)
        resolved["primary"] = entry.dataset_id
        cols = set(entry.content.column_names) | set(entry.content.array_names)

        # Basic required fields per type (when not using multi-series)
        if not spec.series:
            if spec.type in ("trajectory_3d", "scatter_3d") and not has_transform:
                for ax, val in (("x", spec.x), ("y", spec.y if isinstance(spec.y, str) else None), ("z", spec.z)):
                    if not val:
                        errors.append(f"Plot type '{spec.type}' requires '{ax}' column.")
            if spec.type == "confusion_matrix":
                if not spec.x or not spec.y:
                    errors.append("Plot type 'confusion_matrix' requires 'x' (predicted) and 'y' (true) columns.")

        _check_col(spec.x, cols, "x")
        if isinstance(spec.y, list):
            for yc in spec.y:
                _check_col(yc, cols, "y")
        else:
            _check_col(spec.y, cols, "y")
        _check_col(spec.z, cols, "z")
        _check_col(spec.color, cols, "color")
        _check_col(spec.group, cols, "group")
        if isinstance(spec.size, str):
            _check_col(spec.size, cols, "size")
        _check_col(spec.error_y, cols, "error_y")
        _check_col(spec.lower_y, cols, "lower_y")
        _check_col(spec.upper_y, cols, "upper_y")
        _check_col(spec.timestamp_col, cols, "timestamp_col")
        for fcond in spec.filter:
            if fcond.column not in entry.content.columns and not has_transform:
                errors.append(f"Filter column '{fcond.column}' not found in dataset '{entry.dataset_id}'.")

    for idx, s in enumerate(spec.series):
        ds_id = s.dataset_id or spec.dataset_id
        src = s.source or spec.source
        if not ds_id and not src:
            errors.append(f"series[{idx}] must specify 'dataset_id' or 'source'.")
            continue
        entry = dataset_manager.resolve_source(dataset_id=ds_id, source=src)
        resolved[f"series_{idx}"] = entry.dataset_id
        cols = set(entry.content.column_names) | set(entry.content.array_names)
        if not (s.transform or has_transform):
            _check_col(s.x or spec.x, cols, f"series[{idx}].x")
            _check_col(s.y, cols, f"series[{idx}].y")
            _check_col(s.z or spec.z, cols, f"series[{idx}].z")
            _check_col(s.color, cols, f"series[{idx}].color")
            _check_col(s.error_y, cols, f"series[{idx}].error_y")
            _check_col(s.timestamp_col, cols, f"series[{idx}].timestamp_col")

    if errors:
        raise PlotValidationError(errors)
    return resolved
