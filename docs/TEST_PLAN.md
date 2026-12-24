# PlotScope — Test Plan & Acceptance Criteria

## 1. Automated Test Suite (`pytest`)

| Test Module | Coverage |
|---|---|
| `tests/test_adapters.py` | CSV, TSV, JSON, JSONL, NPY, NPZ, Parquet (when pyarrow installed), HDF5 (when h5py installed), TUM, KITTI, TensorBoard event parsing, PyTorch tensor conversion, missing values, units, stable `_sample_id`, `allow_pickle=False` safety on malicious pickled NPY/NPZ. |
| `tests/test_plotspec.py` | Valid/invalid `PlotSpec` and `DashboardSpec`, missing columns, unsupported plot types, multi-dataset `series` validation, `backend_options` safety filter. |
| `tests/test_auto_suggest.py` | Auto Mode heuristics: timestamp+numerics -> time series, epoch+loss -> learning curve, x/y -> trajectory/scatter, x/y/z -> 3D, category+numeric -> bar, high-dim array -> dimensionality reduction candidate (never silent transform). |
| `tests/test_transforms.py` | All transforms (filter, group, sort, aggregate, normalize, standardize, moving_average, diff, resample, fft, psd, pca, tsne, umap/fallback), pipeline composition, provenance recording, cache hit reuse, async job progress & cancellation, **sample-ID preservation through PCA/t-SNE/UMAP**, joint multi-dataset embedding. |
| `tests/test_api.py` | Full `/api/v1/*` lifecycle: health, capabilities, datasets, schema, summary, data slicing, transforms, plots, render, dashboards, selection, selected-data drill-down, annotations, exports, CLI `--json` commands. |
| `tests/test_websocket.py` | Real-time event delivery for `plot_created`, `plot_updated`, `plot_deleted`, `selection_changed`, `viewport_changed`, `annotation_created`, `dataset_updated`, `transform_progress`, `export_completed`. |
| `tests/test_watcher.py` | Incremental CSV & JSONL tailing, partial line buffering, file truncation reset, resumed run duplicate steps, multiple concurrent watched files. |
| `tests/test_exports.py` | Headless PNG & SVG export (no open browser required), dashboard PNG screenshot, reproducible JSON bundle round-trip, overwrite protection, WebGL-in-SVG warning reporting. |
| `tests/test_security.py` | Path traversal (`../`), symlink outside workspace, export overwrite block, oversized request rejection, bearer token auth enforcement, WebSocket Origin rejection, malicious `backend_options` rejection, NPY pickle rejection. |
| `tests/test_agents.py` | Full human-AI collaborative loop using `viz_inspect`, `viz_suggest`, `viz_create`, `viz_get_selection`, `viz_get_selected_data`, `viz_annotate`, `viz_export`. |
| `tests/test_nvim_plugin.py` | Headless `nvim --headless` verification of plugin loading, commands registration, `setup()`, Lua module API, SSH detection, and live server round-trip. |
| `tests/test_e2e_browser.py` | Playwright/Chrome E2E: offline asset loading (zero external network requests), rendering all 4 demos, interactive zoom/pan/selection propagation to server, dashboard tabs & sync, screenshot capture. |
| `tests/test_performance.py` | Benchmarks on 100,000 and 1,000,000 row time-series datasets measuring load time, downsampling latency, payload size, zoom re-fetch latency, and peak memory, plus spike preservation verification. |

## 2. Demo Acceptance Criteria

All 4 demos (`Demo 1: Learning Curve`, `Demo 2: IMU Analysis`, `Demo 3: Feature Embedding`, `Demo 4: DNN Optimization`) must verify:
1. Renders cleanly in Chrome/Playwright with zero console/network errors and zero external CDN requests.
2. Interactive controls (zoom, pan, hover, selection, sync) function as designed.
3. Identical visualization reproducible via both CLI and REST API.
4. `PlotSpec` / `DashboardSpec` saved to JSON and reloaded faithfully.
5. Selection state retrievable via API/CLI/Agent toolkit and mapped back to raw data rows.
6. PNG (and SVG where applicable) exported both via live view and headless without an open browser.
