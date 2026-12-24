# PlotScope — Implementation Roadmap

## Phase 0: Detailed Design (Complete)
- Technology evaluation (Plotly.js vs ECharts vs uPlot) and `opentick` architecture review.
- 12-layer architecture definition, security design, remote SSH design, export design.
- Documentation: `DESIGN.md`, `PLOT_SPEC.md`, `API.md`, `ROADMAP.md`, `TEST_PLAN.md`.
- JSON Schemas: `schemas/plot_spec.v1.json`, `schemas/dashboard_spec.v1.json`.

## Phase 1: Minimum Viable Daily-Driver System
- Core FastAPI server with workspace security sandbox (`127.0.0.1`, path traversal protection, optional bearer token, WS origin checks).
- Initial Data Adapters: CSV, TSV, JSON, JSONL, NPY, NPZ (`allow_pickle=False`).
- Dataset Manager: schema, summary stats, row slicing, stable `_sample_id`.
- PlotSpec v1 validation & Auto Mode heuristic plot recommender with reasoning.
- Basic Visualization Backend: `line`, `scatter`, `bar`, `histogram`, `box`, `violin`, `heatmap`, `error_band`, `table`.
- Offline Web UI with locally served `plotly.min.js`: zoom, pan, hover, crosshair, legend toggle, manual plot builder, Auto Mode picker, PNG export.
- Standalone CLI (`serve`, `status`, `inspect`, `suggest`, `open`, `plot`, `list`, `export`, `--json`, SSH-aware URL handling).
- Non-blocking Neovim Lua plugin (`:VizStart`..`:VizExport`, `require("plotscope")`, detached server mode).

## Phase 2: Full Research Capability (Initial Practical Release Target)
- Additional Data Adapters: Parquet, HDF5, TensorBoard Event File (lightweight protobuf reader), TUM trajectory, KITTI trajectory, PyTorch Tensor helper.
- Composable Data Transform Pipeline with provenance, caching, and non-blocking async job runner with progress & cancellation:
  - `filter`, `group`, `sort`, `aggregate`, `normalize`, `standardize`, `moving_average`, `diff`, `resample`, `fft`, `psd`, `pca`, `tsne`, `umap`.
- Research Plot Types: `trajectory_2d`, `trajectory_3d`, `scatter_3d`, `synced_timeseries`, `correlation_matrix`, `confusion_matrix`, `pareto_front`, `learning_curve`, `embedding`.
- Multi-dataset plots and joint-space feature embedding comparison.
- Interactive Dashboard Manager (`DashboardSpec`, tabs, grid layout, resize, save/restore JSON).
- Cross-plot synchronization: timestamp-based sync (multi-rate safe), viewport sync, selection sync, cursor sync, model/experiment sync.
- Sample-ID back-reference from PCA/t-SNE/UMAP lasso/box selections to original rows + drill-down plot creation.
- Real-time training log watcher (incremental byte-offset tailing for CSV/JSONL, partial lines, truncation/resume handling, non-intrusive viewport updates).
- Large dataset engine: Min-Max Envelope & LTTB server-side downsampling + zoom re-fetch.
- Full Export Manager: PNG, SVG (with WebGL caveat reporting), Dashboard PNG screenshot, Reproducible JSON bundle, and optional headless Playwright/Chrome export.

## Phase 3: AI Agent Integration
- Complete external control APIs (`selection`, `selected-data`, `annotations`, `exports`, WebSocket events).
- `PlotScopeToolkit` implementing `viz_inspect`, `viz_suggest`, `viz_create`, `viz_update`, `viz_list`, `viz_get_selection`, `viz_get_selected_data`, `viz_annotate`, `viz_export`.
- Decoupled human-in-the-loop workflow (user selects anomaly -> agent queries selection -> analyzes raw data -> plots + annotates -> exports).
- Standalone integration adapter examples for `coagent` (Python) and `luafx` (Lua) without modifying those external repositories.
- Optional lightweight MCP stdio server (`python -m plotscope.agents.mcp_server`).

## Future Extensions (Post-v1)
- Binary WebSocket / Arrow IPC streaming for >100 Hz live telemetry.
- Optional uPlot fast-path renderer for extreme multi-channel 2D time-series dashboards.
- Multi-user read-only sharing snapshots.
- Native TensorBoard histogram & image summary extraction.
