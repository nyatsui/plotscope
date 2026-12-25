# PlotScope

Lightweight, local-first, offline-capable web-based interactive visualization system for scientific research, machine learning, robotics/IMU analysis, and human–AI collaborative exploration.

## Key Features
- **Independent & Local-First**: Zero dependency on Neovim, `coagent`, `luafx`, or any cloud service. `frontend/vendor/plotly.min.js` is bundled locally so the UI runs 100% offline with zero CDN requests and **zero Node.js/npm required on remote Linux servers**.
- **12 Data Formats**: CSV, TSV, JSON, JSONL, NPY, NPZ (`allow_pickle=False`), Parquet, HDF5, TensorBoard Event File (`.tfevents`), TUM trajectory, KITTI poses, and PyTorch Tensor conversion.
- **18 Plot Types**: `line`, `scatter`, `bar`, `histogram`, `box`, `violin`, `heatmap`, `error_band`, `table`, `trajectory_2d`, `trajectory_3d`, `scatter_3d`, `synced_timeseries`, `correlation_matrix`, `confusion_matrix`, `pareto_front`, `learning_curve`, `embedding`.
- **Auto / Manual / Agent Modes**: Heuristic Auto Mode with explicit reasoning & candidates (never silently mutates high-dimensional arrays), live **`Color/Group`** column selector, live **`Params`** hyperparameter tuner, full Manual UI builder, and declarative JSON `PlotSpec` / `DashboardSpec` for AI agents.
- **Composable Data Transforms & Embeddings**: `filter`, `group`, `sort`, `aggregate`, `normalize`, `standardize`, `moving_average`, `diff`, `resample`, `fft`, `psd`, `pca`, `tsne`, `umap`, **`anchormap`** (`jacobgil/anchormap`, 2D/3D) — with provenance tracking, caching, async jobs with cancellation, rich sample hover tooltips, 24+ collision-free palette, and **original `_sample_id` preservation** (including joint multi-dataset embedding spaces).
- **Interactive Dashboards & Timestamp Sync**: Multi-tab 12-column grid, cross-plot timestamp/viewport/selection/cursor synchronization across different sampling rates (e.g. 20 Hz trajectory + 100 Hz IMU).
- **Real-Time Log Watching**: Incremental byte-offset tailing for growing CSV/JSONL training logs with partial-line buffering, truncation recovery, duplicate-step detection, and non-intrusive viewport preservation.
- **Large Data Support (100k – 1M+ pts)**: Spike-preserving Min-Max Envelope & LTTB server-side downsampling with progressive zoom re-fetch.
- **Reproducible Exports**: Live browser capture, headless offline PNG/SVG/Dashboard screenshot export (Playwright/Chrome), and reproducible JSON spec bundles.
- **Clients**: Web UI (with open file path display & copy), CLI (`plotscope` with `--json`), Neovim Lua plugin (`:VizStart`..`:VizExport`), Python Agent Toolkit (`viz_inspect`..`viz_export`), standalone `coagent`/`luafx` adapter examples, and optional MCP stdio server.

## Quickstart & Deployment

### One-Command Install (macOS / Remote Linux)
```bash
./scripts/install_remote.sh
```
*(Or manually with `uv`:)*
```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -e ".[formats,umap,anchormap,headless,dev]"
```

### 1. Local / SSH Port-Forwarding Mode (Default: `127.0.0.1`)
```bash
# On remote Linux:
.venv/bin/plotscope serve --root /path/to/experiments --port 8765

# On local Mac/Windows:
ssh -N -L 8765:127.0.0.1:8765 remote-host
# Open http://127.0.0.1:8765 in browser
```

#### Remote SSH + Direct LAN IP (Simplest — Zero SSH Config / Zero Local Daemon)
If your local browser can reach the remote host directly over LAN, set `lan = true` on the remote Neovim:
```lua
require("plotscope").setup({
  lan = true,     -- binds 0.0.0.0, auto-detects LAN IP from SSH_CONNECTION, never launches remote browser
  no_auth = true, -- optional on trusted LAN: fixed bookmarkable URL without token
})
```
Open `http://<remote-ip>:8765` **once** in your local browser (URL is auto-copied via OSC 52 on first open). Every subsequent plot triggered from `luafx` / `:VizFile` / `coagent` **automatically appears in that open browser tab via WebSocket** — no SSH port forwarding and no local daemon required.

#### Optional: Auto-Pop a New Local Browser Tab Over SSH
If you also want remote Neovim to launch a new browser tab on your local machine automatically:

1. Run the zero-dependency local browser bridge on your **local** machine:
   ```bash
   python3 scripts/local_browser_bridge.py --port 18765
   ```
2. Forward both ports in `~/.ssh/config`:
   ```sshconfig
   Host remote-host
     LocalForward  8765  127.0.0.1:8765
     RemoteForward 18765 127.0.0.1:18765
   ```
3. Point remote Neovim to the bridge (`local_opener_url` or `export PLOTSCOPE_LOCAL_OPENER=http://127.0.0.1:18765`):
   ```lua
   require("plotscope").setup({
     open_browser = "auto",                  -- never opens remote browser over SSH (use false to disable everywhere)
     local_opener_url = "http://127.0.0.1:18765",
     -- browser_base_url = "http://<remote-ip>:8765", -- optional for LAN mode
     -- ssh_open_cmd = { "lemonade", "open" },        -- alternative custom opener
   })
   ```

### 2. Corporate LAN Direct IP Mode (`--host 0.0.0.0`)
```bash
# Auto-generated token (recommended; opens with /?token=<TOKEN> or browser token modal):
./scripts/serve_lan.sh --root /path/to/experiments --port 8765

# Fixed token:
./scripts/serve_lan.sh --root /path/to/experiments --port 8765 --token my-team-token

# Trusted internal LAN without token:
./scripts/serve_lan.sh --root /path/to/experiments --port 8765 --no-auth
```
Open `http://<remote-ip>:8765` directly from any browser on the internal network.

### 3. Persistent Linux Service (`systemd --user`)
See [deploy/plotscope.service](deploy/plotscope.service) for a ready-to-use `systemd --user` unit template.

## CLI Examples

```bash
.venv/bin/plotscope status --json
.venv/bin/plotscope inspect examples/demo1_learning_curve/training_metrics.csv --json
.venv/bin/plotscope suggest examples/demo3_feature_embedding/features_combined.npz
.venv/bin/plotscope open examples/demo1_learning_curve/training_metrics.csv --watch --no-browser
.venv/bin/plotscope plot --spec examples/demo3_feature_embedding/plot_spec_anchormap.json --json
.venv/bin/plotscope dashboard --spec examples/demo2_imu_analysis/dashboard_spec.json --json
.venv/bin/plotscope selection --plot-id imu-pos-error --with-data --json
.venv/bin/plotscope annotate --plot-id imu-pos-error --kind region --x0 18 --x1 24 --text "Drift window"
.venv/bin/plotscope export --plot-id demo4-dnn-pareto --format png --width 1400 --height 820 --output figures/pareto.png
```

## Neovim Setup (`lazy.nvim`)

No absolute paths required — `plotscope` automatically resolves its own `.venv/bin/plotscope` (or falls back to `plotscope` on `$PATH`):

```lua
{
  "nyatsui/plotscope",
  build = "./scripts/install_remote.sh",
  config = function()
    require("plotscope").setup({
      auto_start = true,
      host = "127.0.0.1",
      port = 8765,
      detach_on_exit = true,
    })
  end,
}
```

## Demos & Tests

```bash
# Generate all 4 demos & export screenshots
.venv/bin/python scripts/run_demos.py

# Run full test suite (unit, security, Neovim, offline E2E browser & 100k/1M benchmarks)
.venv/bin/pytest -v -s
```

## Documentation
- [docs/DESIGN.md](docs/DESIGN.md)
- [docs/PLOT_SPEC.md](docs/PLOT_SPEC.md)
- [docs/API.md](docs/API.md)
- [docs/ROADMAP.md](docs/ROADMAP.md)
- [docs/TEST_PLAN.md](docs/TEST_PLAN.md)
