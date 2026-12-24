# PlotScope — API, CLI, Neovim & Agent Integration Reference

## 1. HTTP REST API (`/api/v1`)

Base URL (default): `http://127.0.0.1:8765`
Authentication (optional): `Authorization: Bearer <token>` when started with `--token` or `PLOTSCOPE_TOKEN`.

### System
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Liveness check (`status`, `version`, `workspace_roots`, `uptime_s`) |
| `GET` | `/api/v1/capabilities` | Supported adapters, plot types, transforms, headless export availability, security flags |

### Datasets
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/datasets` | Register dataset from workspace path (`{path, name?, watch?}`) |
| `GET` | `/api/v1/datasets` | List registered datasets |
| `GET` | `/api/v1/datasets/{id}/schema` | Column names, types, array shapes, numeric/categorical lists, timestamp col, units, row count, missing counts |
| `GET` | `/api/v1/datasets/{id}/summary` | Numeric stats (min/max/mean/std/quantiles), categorical value counts, and head sample rows (AI-friendly compact payload) |
| `GET` | `/api/v1/datasets/{id}/data` | Slice rows with `offset`, `limit`, `columns`, `sample_ids`, `x_col`, `x_min`, `x_max`, `downsample` (`none\|minmax\|lttb`), `max_points` |
| `POST` | `/api/v1/datasets/{id}/suggest` | Auto Mode plot suggestions with heuristic reasons & confidence scores |
| `POST` | `/api/v1/datasets/{id}/watch` | Start/stop incremental live-log tailing (`{enabled, poll_interval_ms?}`) |

### Transforms (Sync & Async Jobs)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/transforms` | Execute a transform pipeline (`{dataset_id, steps, async_mode?}`). Returns job status + `derived_dataset_id` + provenance. |
| `GET` | `/api/v1/transforms/{id}` | Query job status (`pending\|running\|completed\|failed\|cancelled`), progress (`0..1`), result dataset ID, provenance |
| `POST` | `/api/v1/transforms/{id}/cancel` | Cancel a running transform job |

### Plots
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/plots` | Validate `PlotSpec` and create plot |
| `GET` | `/api/v1/plots` | List all plots |
| `GET` | `/api/v1/plots/{id}` | Get plot spec, metadata, and current interaction state |
| `GET` | `/api/v1/plots/{id}/render` | Get rendered Plotly payload (`traces`, `layout`, `meta`, `downsampled`, `warnings`). Supports viewport query params `x_min`, `x_max`, `max_points`. |
| `PATCH` | `/api/v1/plots/{id}` | Update `PlotSpec` fields with re-validation |
| `DELETE` | `/api/v1/plots/{id}` | Delete plot |

### Dashboards
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/dashboards` | Create dashboard from `DashboardSpec` |
| `GET` | `/api/v1/dashboards` | List dashboards |
| `GET` | `/api/v1/dashboards/{id}` | Get dashboard spec + resolved plots |
| `PATCH` | `/api/v1/dashboards/{id}` | Update tabs, grid layout, or sync groups |
| `DELETE` | `/api/v1/dashboards/{id}` | Delete dashboard |

### Interactions, Selections & Annotations
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/plots/{id}/selection` | Current selection (sample IDs, timestamp range, x/y box, lasso polygon, source) |
| `POST` | `/api/v1/plots/{id}/selection` | Update selection and propagate to sync group |
| `GET` | `/api/v1/plots/{id}/selected-data` | Drill-down: fetch **original raw rows** corresponding to selected sample IDs or time range (including back-mapping through PCA/t-SNE/UMAP) |
| `POST` | `/api/v1/plots/{id}/viewport` | Update active viewport / 3D camera state |
| `GET` | `/api/v1/plots/{id}/annotations` | List plot annotations |
| `POST` | `/api/v1/plots/{id}/annotations` | Create annotation (`point\|text\|vline\|hline\|region`) |
| `PATCH` | `/api/v1/plots/{id}/annotations/{ann_id}` | Edit annotation |
| `DELETE` | `/api/v1/plots/{id}/annotations/{ann_id}` | Delete annotation |

### Exports
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/exports` | Export plot PNG/SVG, dashboard PNG, or reproducible JSON bundle. Supports `mode: "reproducible_spec" \| "live_view" \| "dashboard_screenshot"`, `output_path` (saved on server inside workspace), `overwrite: false`, or direct binary/base64 download. |
| `GET` | `/api/v1/exports/{id}` | Fetch export status & metadata (or download artifact via `/api/v1/exports/{id}/file`) |

---

## 2. WebSocket Protocol (`/api/v1/ws`)

Connect to `ws://127.0.0.1:8765/api/v1/ws` (with optional `?token=...`). Origin header is validated against allowed localhost origins.

### Server -> Client Events
Every event envelope has `{ "event": "<name>", "timestamp": <iso8601>, "data": { ... } }`:
- `dataset_updated` — New rows appended or file reloaded (`dataset_id`, `new_rows`, `total_rows`, `reset`)
- `transform_progress` — Progress update (`job_id`, `status`, `progress`, `message`, `derived_dataset_id`)
- `plot_created` — New plot registered (`plot_id`, `spec`)
- `plot_updated` — Plot spec modified (`plot_id`, `spec`)
- `plot_deleted` — Plot removed (`plot_id`)
- `selection_changed` — Selection updated (`plot_id`, `sync_group`, `selection`)
- `viewport_changed` — Viewport / cursor / timestamp updated (`plot_id`, `sync_group`, `viewport`)
- `annotation_created` — Annotation added/updated (`plot_id`, `annotation`)
- `export_completed` — Export finished (`export_id`, `path`, `format`, `warnings`)
- `export_failed` — Export failed (`export_id`, `error`)
- `capture_request` — Server asks an active browser client to upload a `live_view` capture

### Client -> Server Messages
- `{"action": "ping"}`
- `{"action": "viewport_update", "plot_id": "...", "viewport": {...}}`
- `{"action": "cursor_update", "plot_id": "...", "timestamp": 12.34, "x": 12.34, "y": 0.5}`
- `{"action": "capture_response", "request_id": "...", "image_base64": "...", "format": "png"}`

---

## 3. CLI (`plotscope`)

All commands accept `--server http://127.0.0.1:8765`, `--token`, and `--json` for machine-readable output.

```bash
plotscope serve --root . --host 127.0.0.1 --port 8765 [--token ...] [--daemon]
plotscope status [--json]
plotscope inspect results.csv [--json]
plotscope suggest results.csv [--json]
plotscope open results.csv [--plot-type line] [--watch] [--no-browser] [--json]
plotscope plot --spec plot.json [--json]
plotscope dashboard --spec dashboard.json [--json]
plotscope list [--kind plots|datasets|dashboards] [--json]
plotscope selection --plot-id imu-error [--with-data] [--limit 100] [--json]
plotscope annotate --plot-id imu-error --text "Drift onset" --x 42.5 [--json]
plotscope export --plot-id training-loss --format png --width 1600 --height 1200 --output figures/loss.png [--overwrite] [--json]
```

---

## 4. Neovim Plugin (`lua/plotscope`)

### Commands
`:VizStart`, `:VizStop`, `:VizStatus`, `:VizOpen`, `:VizFile [path]`, `:VizPlot [spec.json]`, `:VizDashboard [spec.json]`, `:VizList`, `:VizSelection [plot_id]`, `:VizExport [plot_id] [output_path]`

### Lua API (Asynchronous with optional callbacks)
```lua
local viz = require("plotscope")

viz.setup({
  auto_start = true,
  host = "127.0.0.1",
  port = 8765,
  detach_on_exit = true,   -- Keep server & dashboards alive after Neovim quits
  python_cmd = nil,        -- Optional explicit path to plotscope / python
  copy_url_on_ssh = true,
})

viz.open_file("results/loss.csv", { watch = true }, function(err, res) ... end)
viz.plot({ source = "results/loss.csv", type = "line", x = "epoch", y = { "train_loss", "val_loss" } }, cb)
viz.get_selection("imu-error", { with_data = true }, cb)
viz.export({ plot_id = "imu-error", path = "figures/imu-error.png", width = 1600, height = 1200 }, cb)
```

---

## 5. AI Agent Tools

Available via `plotscope.agents.PlotScopeToolkit` (Python), CLI (`--json`), and optional MCP stdio server (`python -m plotscope.agents.mcp_server`):

| Tool | Description |
|---|---|
| `viz_inspect(path)` | Register file and return schema + statistical summary + sample rows |
| `viz_suggest(path_or_dataset_id)` | Return Auto Mode plot candidates with reasoning |
| `viz_create(spec)` | Create a plot (or dashboard) and return `plot_id` + browser URL |
| `viz_update(plot_id, patch)` | Update an existing plot's `PlotSpec` |
| `viz_list(kind="plots")` | List plots, datasets, or dashboards |
| `viz_get_selection(plot_id)` | Retrieve user's current selection (sample IDs, time/x/y ranges) |
| `viz_get_selected_data(plot_id, limit=200)` | Drill down into original raw dataset rows for selected points |
| `viz_annotate(plot_id, annotation)` | Attach explanation, marker, or highlighted interval to a plot |
| `viz_export(plot_id, output_path, ...)` | Export PNG/SVG/dashboard screenshot |
