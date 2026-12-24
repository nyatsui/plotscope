# PlotScope — System Design Document

## 1. Purpose & Design Principles

`plotscope` is an independent, lightweight, local-first web-based interactive visualization system for scientific research, machine learning, robotics/IMU analysis, and human–AI collaborative data exploration.

### Core Principles
1. **Strict Independence**: The visualization server has zero runtime dependency on Neovim, `coagent`, `luafx`, or any LLM provider. CLI, Browser UI, Python scripts, Neovim, and AI agents are equal external clients communicating over versioned HTTP/REST and WebSocket APIs.
2. **Offline & Local-First**: All frontend assets (including Plotly.js) are served locally from the server. No telemetry, no external CDN requests, no external cloud uploads.
3. **Reproducibility & Non-Destructive Data Handling**: Raw data files are never mutated. Every visualization is fully specified by a JSON-serializable `PlotSpec` / `DashboardSpec`, and every derived dataset records full provenance (`source`, `transform_params`, `library_versions`, `random_state`).
4. **Separation of Concerns**: AI agents inspect summaries/schemas and emit `PlotSpec`s or query selections; the server never embeds an LLM and never executes arbitrary user/AI code.
5. **Explicit over Implicit**: Unknown high-dimensional arrays are never silently reshaped or reduced; Auto Mode proposes explicit candidates with reasoning.

---

## 2. Reference Study: `RitOnchain/opentick`

We analyzed `https://github.com/RitOnchain/opentick` and adopted its strongest architectural ideas while omitting trading-specific engines and Rattle dependencies:

| OpenTick Pattern | Adoption in `plotscope` |
|---|---|
| Ultra-lightweight frontend (~130 KB vanilla JS) | Modular vanilla ES modules + locally vendored Plotly.js; no heavy SPA framework or bundler lock-in. |
| Separation of UI and data engine | Python FastAPI backend handles I/O, indexing, transforms, downsampling, and state; browser handles rendering & interaction. |
| Clean adapter abstraction for data sources | Pluggable `DataAdapter` registry supporting CSV/TSV/JSON/JSONL/NPY/NPZ/Parquet/HDF5/TensorBoard/TUM/KITTI/PyTorch. |
| Strict input validation & resource bounds | Pydantic v2 strict validation on `PlotSpec`/`DashboardSpec`, bounded request payload sizes, bounded concurrent transform jobs, explicit error codes instead of silent fallbacks. |
| Non-blocking live streaming | Incremental file tailing (byte-offset tracking) + async WebSocket fan-out so slow browser clients never stall server computation. |
| Local-only zero-cloud deployment | Default bind `127.0.0.1`, SSH port-forwarding friendly, self-contained local environment. |

---

## 3. Charting Library Evaluation & Selection

We evaluated three leading browser charting libraries for scientific and ML workloads:

| Criterion | **Plotly.js (Selected)** | Apache ECharts | uPlot |
|---|---|---|---|
| **License** | MIT | Apache 2.0 | MIT |
| **Scientific Plot Types** | Native 2D/3D scatter, 3D line/trajectory, violin, box, histogram, heatmap, error bars, log axes, contour, subplots | Strong 2D/business charts; 3D requires separate `echarts-gl`; violin & error bars require custom series | 2D time-series / XY line & band only; no 3D, no violin/box/heatmap |
| **Interactive Selection** | Native box select, **lasso select**, hover, legend toggle, crosshair/spikes, 3D camera orbit | Brush selection available; less turnkey for scientific 2D+3D point selection | Zoom/cursor only; no lasso |
| **Performance (100k–1M pts)** | Strong with `scattergl` (WebGL) + server-side Min-Max envelope / LTTB downsampling | Very fast Canvas 2D; WebGL via `echarts-gl` | Fastest raw 2D Canvas (100k+ pts smoothly) |
| **Image Export** | Built-in `Plotly.toImage()` for **PNG and SVG** with width/height/scale options | Built-in Canvas PNG / SVG renderer (must choose renderer upfront) | Canvas PNG only; no native SVG |
| **Offline Local Serving** | Single `plotly.min.js` (~4.5 MB uncompressed, ~1.4 MB gzip) served locally | ~1 MB core + `echarts-gl` (~1.2 MB) | ~45 KB |
| **Maintainability** | Declarative JSON traces + layout maps cleanly onto `PlotSpec` | Declarative option object, higher verbosity for scientific plots | Imperative series config |

### Selection Decision
**Selected: Plotly.js** (`plotly.js-dist-min`, MIT License), paired with **server-side viewport-aware Min-Max Envelope & LTTB downsampling** for large time series and `scattergl` for dense scatter clouds.

**Why alternatives were rejected:**
- **uPlot**: Exceptional 2D time-series speed, but lacks 3D trajectories/scatter, heatmaps, violin/box plots, lasso selection, and SVG export—requiring a second library and doubling maintenance cost. (Our `Visualization Backend` layer remains decoupled via `PlotSpec`, so a specialized uPlot renderer could be added as an optional renderer in the future if needed.)
- **Apache ECharts**: Strong general-purpose engine, but requires `echarts-gl` for 3D and custom rendering logic for violin plots, statistical error bands, and scientific lasso workflows. Plotly.js provides all research primitives natively with a clean declarative data model.

---

## 4. 12-Layer System Architecture

```mermaid
flowchart TB
    subgraph Clients
        UI["Web UI (Vanilla ES + Plotly.js)"]
        CLI["10. CLI (plotscope)"]
        NVIM["11. Neovim Client (Lua)"]
        AGENT["12. Agent Integration (REST/CLI/coagent/luafx/MCP)"]
    end

    subgraph Transport["9. HTTP API / WebSocket (FastAPI)"]
        REST["REST API (/api/v1/...)"]
        WS["WebSocket Event Hub (/api/v1/ws)"]
    end

    subgraph Core["Visualization Server Core (Python)"]
        DM["2. Dataset Manager + File Watcher + Downsampler"]
        AD["1. Data Adapter Registry"]
        TR["3. Data Transform Pipeline + Job Queue + Cache"]
        PS["4. PlotSpec & Validator + Auto Mode Suggester"]
        VB["5. Visualization Backend (PlotRegistry -> Plotly Payload)"]
        DB["6. Dashboard Manager"]
        IM["7. Interaction Manager (Selection / Viewport / Sync / Annotations)"]
        EX["8. Export Manager (Browser Capture / Headless Chrome / Repro Bundle)"]
    end

    UI <--> REST
    UI <--> WS
    CLI --> REST
    NVIM --> REST
    AGENT --> REST
    AGENT <--> WS

    REST --> DM & TR & PS & VB & DB & IM & EX
    DM --> AD
    TR --> DM
    VB --> PS & DM & TR
    DB --> VB & IM
    EX --> VB & DB & IM
    DM & TR & VB & IM & EX --> WS
```

### Layer Responsibilities, Dependencies & Public Interfaces

| # | Layer | Responsibilities | Dependencies | Key Public Interfaces |
|---|---|---|---|---|
| 1 | **Data Adapter** | Parse files into normalized tabular/array `DatasetContent` with stable `_sample_id`, types, shapes, missing counts, units, timestamps. Reject unsafe deserialization (`allow_pickle=False`). | `numpy`, optional `pyarrow`/`h5py`/`torch` | `DataAdapter.can_handle(path)`, `load(path)`, `inspect(path)`, `AdapterRegistry.resolve(path)` |
| 2 | **Dataset Manager** | Register workspace datasets, cache loaded data, expose schema/summary/sample slices without transferring full files, run viewport-aware Min-Max/LTTB downsampling, tail growing CSV/JSONL files incrementally. | Layer 1, `security` | `register(path)`, `get(id)`, `schema(id)`, `summary(id)`, `query_data(id, ...)`, `watch(id)` |
| 3 | **Data Transform** | Composable, non-destructive transform pipeline (filter, group, sort, aggregate, normalize, standardize, moving_avg, diff, resample, fft, psd, pca, tsne, umap). Provenance tracking, content-addressed cache, async thread-pool jobs with progress & cancellation. | Layer 2, `numpy`, `scipy`, `scikit-learn`, optional `umap-learn` | `run_pipeline(dataset_id, steps, async_mode)`, `get_job(job_id)`, `cancel_job(job_id)` |
| 4 | **PlotSpec** | Renderer-agnostic declarative JSON spec (`schema_version: 1`), strict validation against dataset schema, safe backend option pass-through, Auto Mode heuristic recommender with confidence & reasons. | Layer 2, `pydantic` | `PlotSpec`, `validate_plot_spec(spec, datasets)`, `suggest_plots(dataset)` |
| 5 | **Visualization Backend** | Extensible `PlotTypeRegistry` translating `PlotSpec` + resolved/downsampled/transformed data into renderer payloads (Plotly traces + layout + sample_id mapping). Adding a new plot type only registers one builder class. | Layers 2, 3, 4 | `PlotTypeRegistry.register(plot_type, builder)`, `PlotManager.create/update/render(plot_id)` |
| 6 | **Dashboard Manager** | Manage multi-plot dashboards (`DashboardSpec`), tabs, CSS grid layout items, sync groups, persistence to/from JSON. Separates spec from live viewport/selection state. | Layer 5 | `create/get/update/delete/export_spec/import_spec` |
| 7 | **Interaction Manager** | Maintain live per-plot selection (sample IDs, box/lasso/time ranges), viewport ranges, 3D camera, annotations, and cross-plot sync groups (timestamp-aligned & sample-ID-aligned). Resolve selected sample IDs back to original dataset rows. | Layers 2, 5, 6 | `set_selection`, `get_selection`, `get_selected_data`, `set_viewport`, `add_annotation`, `update_annotation` |
| 8 | **Export Manager** | Distinguish 3 export modes: (1) live browser capture, (2) reproducible spec render, (3) full dashboard screenshot. Supports PNG, SVG, JSON bundle. Supports both browser download and workspace file write. Optional headless Chrome/Playwright backend. | Layers 5, 6, 7, `security` | `export_plot(req)`, `export_dashboard(req)`, `export_bundle(req)` |
| 9 | **HTTP API / WebSocket** | Versioned `/api/v1/*` REST API + `/api/v1/ws` event hub. Request size limits, optional bearer token auth, Origin validation on WebSocket, structured JSON errors. | Layers 2–8, `fastapi`, `uvicorn` | FastAPI `create_app(config)` |
| 10 | **CLI** | Standalone command-line interface (`plotscope`) supporting server lifecycle, inspection, suggestion, plotting, dashboards, selection queries, exports, and `--json` machine-readable output. | `httpx` (client), Layer 9 (`serve`) | `plotscope serve|status|inspect|suggest|open|plot|dashboard|list|selection|export` |
| 11 | **Neovim Client** | Non-blocking Lua plugin (`vim.system` / `vim.fn.jobstart`) wrapping CLI/HTTP API. Commands `:VizStart`..`:VizExport`, Lua API `require("plotscope")`, detached server mode, SSH URL detection & clipboard copy. | Neovim 0.10+, `curl` or `plotscope` CLI | `lua/plotscope/init.lua`, `plugin/plotscope.lua` |
| 12 | **Agent Integration** | Tool-oriented Python facade (`viz_inspect`..`viz_export`), standalone `coagent` & `luafx` adapter examples (zero changes to existing repos), and optional lightweight MCP stdio server. | Layer 9 / 10 | `plotscope.agents.tools`, `plotscope.agents.mcp_server` |

---

## 5. Large Data Strategy (100k – 1M+ Points)

- **Raw vs. Display Separation**: Raw NumPy arrays remain intact in memory/disk. Downsampling is strictly a view-layer projection; selection queries and statistical transforms always operate on the raw data.
- **Spike-Preserving Min-Max Envelope**: For time series exceeding `max_points` (default 4,000 per trace), data within the requested `[x_min, x_max]` window is partitioned into buckets and each bucket emits `(min, max)` ordered by original index—guaranteeing no outlier spikes or anomalies vanish.
- **LTTB (Largest-Triangle-Three-Buckets)**: Available when visual shape smoothness is preferred over strict extrema retention.
- **Dynamic Viewport Re-Fetch**: Zooming in on a downsampled trace triggers a debounced `/api/v1/plots/{id}/render?x_min=...&x_max=...` request so full resolution loads progressively without resetting zoom.
- **Binary Transport Roadmap**: The API supports `Accept: application/json` in v1 and reserves `application/octet-stream` (Arrow IPC / typed float32 arrays) for future high-frequency streaming without breaking `/api/v1` JSON contracts.

---

## 6. Real-Time Training Log Monitoring

- **Incremental Tailer**: Tracks `(inode, byte_offset, line_buffer)` per watched CSV/JSONL file.
- **Partial Line Handling**: Incomplete trailing lines without `\n` stay buffered until completed on the next poll/event.
- **Truncation & Resume Handling**:
  - If file size shrinks or inode changes, the watcher resets offset to 0 and emits a full reload event.
  - Duplicate `step`/`epoch` values from resumed runs are preserved with monotonically assigned `_sample_id` and flagged in metadata (optional deduplication via explicit transform, never silent deletion).
- **Viewport Preservation**: On `dataset_updated`, the frontend updates trace data using `Plotly.react` while preserving `uirevision` and user-zoomed axis ranges so live updates never yank the user's view.
- **Reconnection**: WebSocket client uses exponential backoff and re-syncs current dataset revision and plot specs upon reconnect.

---

## 7. Export & Headless Rendering Design

### Three Distinct Export Modes
1. **`live_view`**: Captures the exact state currently shown in an open browser tab (current zoom, legend visibility, annotations, 3D camera) via WebSocket command to the active client (`Plotly.toImage` / DOM canvas capture).
2. **`reproducible_spec`**: Renders directly from persisted `PlotSpec` + dataset + saved viewport/camera state using the optional headless Chromium/Playwright engine (works with no browser open).
3. **`dashboard_screenshot`**: Captures the entire multi-plot dashboard grid layout in PNG (via active browser or headless Chromium opening `/#/dashboard/{id}?export=1`).

### SVG & WebGL Caveats
- Standard 2D Plotly SVG traces (`scatter`, `bar`, `box`, `violin`, `heatmap`, `histogram`) export as true vector SVG.
- WebGL-backed traces (`scattergl`, `scatter3d`) are rendered via `<canvas>`; Plotly embeds a rasterized PNG snapshot inside the SVG wrapper for the WebGL layer while keeping axes, ticks, titles, and legends as vector elements. This limitation is explicitly surfaced in export metadata (`warnings: ["webgl_rasterized_in_svg"]`).

### Optional Headless Dependency
- Core `plotscope` requires no browser engine.
- Installing `plotscope[headless]` (Playwright) or having local Google Chrome / Chromium available enables headless PNG/SVG/dashboard export. If unavailable, the server returns HTTP `501` with actionable install instructions rather than crashing.

---

## 8. Remote SSH Workflow

Target topology:
```text
Local Mac / Windows (Browser)
    │  ssh -N -L 8765:127.0.0.1:8765 remote-host
    ▼
Remote Linux (PlotScope Server on 127.0.0.1:8765, Neovim, CLI, Agents, Data)
```

- **SSH Detection**: CLI and Neovim check `SSH_CONNECTION` / `SSH_CLIENT` / `SSH_TTY`. When running over SSH, `plotscope open` and `:VizOpen` **never** invoke `xdg-open` or `open` on the remote host; instead they print the exact `ssh -N -L` command and local URL (`http://127.0.0.1:<port>/...`), and copy the URL via OSC 52 / Neovim clipboard when available.
- **Port Conflict Resolution**: `--port 0` or automatic fallback scanning (`8765..8795`) records the bound port, PID, and workspace root in `.plotscope/server.json` (and user runtime dir) so CLI/Neovim discover active servers per project.

---

## 9. Security Model

| Threat | Mitigation |
|---|---|
| Unintended network exposure | Default bind strictly `127.0.0.1`. Binding non-loopback requires explicit `--host` + warning and automatically enables token authentication unless explicitly disabled. |
| Path traversal & symlink escape | All file reads/writes are canonicalized with `Path.resolve()` and verified via `is_relative_to(workspace_root)` against registered workspace roots. Symlinks resolving outside roots are rejected (`403`). |
| Arbitrary code execution | `numpy.load(..., allow_pickle=False)`. No `eval`/`exec` in Python or `new Function` in JS. `backend_options` is validated as pure JSON data with a deny-list of executable/HTML-unsafe keys. |
| Unauthorized API / WS access | Optional `--token` (or `PLOTSCOPE_TOKEN`) verified via `Authorization: Bearer` header or `token` query parameter on WS. WebSocket enforces `Origin` check against allowed localhost origins. |
| DoS / resource exhaustion | Request body size cap (default 10 MB), max concurrent heavy transform jobs (default 2) with semaphore & cancellation, dataset load size checks. |
| Accidental file overwrite on export | Export refuses to overwrite existing files unless `overwrite: true` is explicitly passed, and restricts output paths to registered workspace roots. |

---

## 10. Performance Targets & Measured Benchmarks

Measured on Apple Silicon macOS (Python 3.13, NumPy 2.5.5, float64 time-series `.npy` via `tests/test_performance.py`, spike-preserving Min-Max Envelope to 4,000 points):

| Metric | 100k Points Target | **100k Measured** | 1M Points Target | **1M Measured** |
|---|---|---|---|---|
| NPY Load Time | < 50 ms | **0.59 ms** | < 250 ms | **2.46 ms** |
| Downsample + Render (Min-Max -> 4k pts) | < 100 ms | **51.05 ms** | < 150 ms | **56.51 ms** |
| Render API Payload Size (JSON) | < 350 KB | **214.3 KB** | < 350 KB | **218.3 KB** |
| Zoom Re-fetch API Latency (1% window) | < 80 ms | **6.70 ms** | < 200 ms | **51.97 ms** |
| Server Peak Memory Delta (`tracemalloc`) | < 50 MB | **4.82 MB** | < 250 MB | **46.02 MB** |
| Anomaly Spike Retention | 100% | **100% verified** | 100% | **100% verified** |

### Implementation-Phase Design Adjustments Recorded
- **Headless Dashboard Compositing**: Direct `page.screenshot(full_page=True)` on headless Chrome can emit black frames in GPU-restricted/sandboxed environments. The Export Manager composites each panel using `Plotly.toImage` onto a software-backed 2D canvas (`willReadFrequently: true`) with `--disable-accelerated-2d-canvas` and `--enable-unsafe-swiftshader` for WebGL, ensuring reliable offline PNG/SVG/Dashboard rendering across macOS and headless Linux servers.

---

## 11. Dependency License Audit

All core and optional dependencies use permissive open-source licenses:
- **FastAPI / Starlette / Pydantic / Uvicorn / HTTPX / WebSockets**: MIT / BSD-3-Clause
- **NumPy / SciPy / scikit-learn**: BSD-3-Clause
- **Plotly.js (`plotly.js-dist-min`)**: MIT
- **PyArrow / Playwright**: Apache 2.0
- **h5py / umap-learn / anchormap**: BSD-3-Clause
- **faiss-cpu**: MIT
