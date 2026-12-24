# PlotScope — PlotSpec & DashboardSpec Specification (v1)

## 1. Overview

`PlotSpec` and `DashboardSpec` are renderer-agnostic, JSON-serializable declarative specifications shared by the Web UI, CLI, Python scripts, Neovim plugin, and AI agents.

Design goals:
- **Serializable & Reproducible**: Saving a `PlotSpec` + `DashboardSpec` reproduces the visualization identically.
- **Strictly Validated**: Invalid column names, unsupported plot types, or mismatched multi-dataset references fail fast with structured field-level errors.
- **Safe Extensibility**: `backend_options` allows passing declarative Plotly layout/trace tweaks without ever executing arbitrary JavaScript or Python.
- **Separation of Spec vs. Ephemeral UI State**: `PlotSpec` describes *what* to visualize; live zoom/selection lives in `InteractionState` (and can optionally be snapshotted into `view_state` for reproducible exports).

---

## 2. PlotSpec Schema (`schema_version: 1`)

JSON Schema: [schemas/plot_spec.v1.json](../schemas/plot_spec.v1.json)

### Top-Level Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `schema_version` | `int` (literal `1`) | No (default `1`) | Schema version for forward compatibility |
| `plot_id` | `string` | No (auto-generated) | Stable identifier (alphanumeric, `-`, `_`) |
| `dataset_id` | `string \| null` | One of `dataset_id`, `source`, or `series` | Registered dataset ID |
| `source` | `string \| null` | One of `dataset_id`, `source`, or `series` | Workspace-relative file path (auto-registered on creation) |
| `title` | `string` | No | Chart title |
| `type` (alias `plot_type`) | `PlotType` | Yes | Plot type identifier (see Section 3) |
| `x` | `string \| null` | Depends on type | Column name for X axis |
| `y` | `string \| string[] \| null` | Depends on type | Column name(s) for Y axis |
| `z` | `string \| null` | For 3D / heatmap | Column name for Z axis or matrix value |
| `series` | `SeriesSpec[]` | No | Multi-dataset / multi-trace definitions (overrides/augments top-level `source`/`x`/`y`) |
| `color` | `string \| null` | No | Column name for color encoding |
| `group` | `string \| null` | No | Column name for grouping / trace splitting / seed aggregation |
| `size` | `string \| number \| null` | No | Column name or constant marker size |
| `error_y` | `string \| null` | No | Column name for Y error bars / std |
| `lower_y` / `upper_y` | `string \| null` | No | Columns for confidence interval / shaded band |
| `timestamp_col` | `string \| null` | No | Explicit timestamp column for cross-plot time sync |
| `marker` | `MarkerSpec` | No | `{size, symbol, opacity, colorscale}` |
| `line_style` | `LineStyleSpec` | No | `{width, dash, shape}` (`solid\|dash\|dot\|dashdot`) |
| `axis_label` | `{x?, y?, z?}` | No | Custom axis titles |
| `unit` | `{x?, y?, z?}` | No | Units appended to axis labels and hover tooltips |
| `axis_scale` | `{x?, y?, z?}` | No | `linear \| log` (shorthand `x_scale`, `y_scale`, `z_scale` also accepted) |
| `axis_range` | `{x?, y?, z?}` | No | `[min, max]` explicit bounds |
| `legend` | `LegendSpec` | No | `{show, position, orientation}` |
| `transform` | `TransformStep \| TransformStep[]` | No | Non-destructive transform pipeline applied prior to plotting |
| `filter` | `FilterCondition[]` | No | Row filters `{column, op, value}` (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not_in`, `between`) |
| `annotation` | `AnnotationSpec[]` | No | Initial persistent annotations (point, text, vertical line, shaded region) |
| `interaction` | `InteractionConfig` | No | `{crosshair, dragmode, sync_group, hovermode, max_points, downsample}` |
| `export` | `ExportDefaults` | No | `{format, width, height, scale, background, font_size, show_legend}` |
| `view_state` | `ViewState \| null` | No | Optional saved viewport ranges / 3D camera / hidden traces for reproducibility |
| `backend_options` | `{layout?, trace?}` | No | Pure declarative overrides validated against a safe allow/deny policy |

---

## 3. Supported Plot Types (`PlotType`)

### Basic Types
- `line` — Single or multi-series line plot (with optional error bars or shaded bands)
- `scatter` — 2D scatter plot (auto-upgrades to WebGL `scattergl` above threshold, configurable)
- `bar` — Bar chart (grouped or stacked)
- `histogram` — 1D distribution histogram
- `box` — Box plot grouped by category
- `violin` — Violin distribution plot
- `heatmap` — 2D matrix / pivot heatmap
- `error_band` — Mean ± std / confidence band line chart
- `table` — Interactive tabular view with sorting/filtering

### Research Types
- `trajectory_2d` — Equal-aspect 2D path plot with start/end markers & timestamp hover
- `trajectory_3d` — 3D spatial trajectory with timestamp color/hover
- `scatter_3d` — 3D feature / point cloud scatter
- `synced_timeseries` — Multi-channel time-series optimized for timestamp synchronization
- `correlation_matrix` — Computed Pearson/Spearman correlation heatmap across numeric columns
- `confusion_matrix` — Normalized or count confusion matrix heatmap (from `x=pred, y=true` or precomputed matrix)
- `pareto_front` — 2D/3D tradeoff scatter with automatically computed non-dominated Pareto frontier overlay (`pareto_objectives`: `min`/`max` per axis)
- `learning_curve` — Multi-experiment, multi-seed aggregation (mean line + ±std shaded band, log-scale friendly)
- `embedding` — 2D or 3D dimensionality reduction scatter (PCA / t-SNE / UMAP or precomputed coordinates) with class toggle & sample-ID back-reference

### Adding New Plot Types
Each plot type is registered via `@PlotTypeRegistry.register("my_plot_type")` implementing `build(spec, resolved_datasets, context) -> RenderResult`. No router, frontend switch, or API schema rewrite is required as long as it outputs standard Plotly traces + layout.

---

## 4. Multi-Dataset Support (`series`)

To compare multiple experiments or overlay Ground Truth vs. Estimated trajectories on one chart:

```json
{
  "schema_version": 1,
  "plot_id": "imu-traj-compare",
  "type": "trajectory_2d",
  "title": "GT vs Estimated Trajectory",
  "series": [
    {
      "name": "Ground Truth",
      "source": "demo2_imu_analysis/gt_trajectory.csv",
      "x": "x",
      "y": "y",
      "timestamp_col": "timestamp",
      "line_style": { "color": "#22c55e", "width": 2.5 }
    },
    {
      "name": "EKF Estimate",
      "source": "demo2_imu_analysis/est_trajectory.csv",
      "x": "x",
      "y": "y",
      "timestamp_col": "timestamp",
      "line_style": { "color": "#ef4444", "dash": "dash", "width": 2.0 }
    }
  ],
  "unit": { "x": "m", "y": "m" }
}
```

When comparing feature distributions from multiple datasets in a shared embedding space (`type: "embedding"` with multiple `series`), the backend concatenates the shared feature columns with a `_source_dataset` tag and runs a **single joint PCA/t-SNE/UMAP fit** so coordinates lie in the same embedding space while preserving `(dataset_id, _sample_id)` provenance for every point.

---

## 5. Safe `backend_options` Policy

`backend_options` accepts nested JSON dictionaries (`layout` and `trace`) merged non-destructively into the generated Plotly payload.
Security guardrails:
- Only JSON primitives (`str`, `int`, `float`, `bool`, `null`), lists, and dicts are accepted.
- Keys containing dangerous patterns (`__proto__`, `constructor`, `prototype`, `onclick`, `onerror`, `onload`, `javascript:`, `<script`) are rejected with HTTP `422`.
- Maximum nesting depth is 6 and maximum total keys is 100.

---

## 6. DashboardSpec Schema (`schema_version: 1`)

JSON Schema: [schemas/dashboard_spec.v1.json](../schemas/dashboard_spec.v1.json)

```json
{
  "schema_version": 1,
  "dashboard_id": "imu-diagnostics",
  "title": "IMU Odometry Diagnostics",
  "tabs": [
    {
      "tab_id": "overview",
      "title": "Trajectory & Error",
      "columns": 12,
      "items": [
        { "plot_id": "imu-traj", "x": 0, "y": 0, "w": 6, "h": 2 },
        { "plot_id": "imu-pos-err", "x": 6, "y": 0, "w": 6, "h": 1 },
        { "plot_id": "imu-accel", "x": 6, "y": 1, "w": 6, "h": 1 }
      ]
    }
  ],
  "sync_groups": [
    {
      "group_id": "imu-time",
      "mode": ["timestamp", "viewport", "selection", "cursor"],
      "plot_ids": ["imu-traj", "imu-pos-err", "imu-accel", "imu-gyro"]
    }
  ]
}
```

---

## 7. Example PlotSpecs

### Training Curve (Shorthand)
```json
{
  "schema_version": 1,
  "source": "results/train.csv",
  "type": "line",
  "title": "Training Curve",
  "x": "epoch",
  "y": ["train_loss", "val_loss"],
  "y_scale": "log"
}
```

### Feature Embedding with t-SNE
```json
{
  "schema_version": 1,
  "source": "results/features.npz",
  "transform": {
    "type": "tsne",
    "columns": "features",
    "n_components": 2,
    "perplexity": 30,
    "random_state": 42
  },
  "type": "scatter",
  "x": "tsne_0",
  "y": "tsne_1",
  "color": "label"
}
```
