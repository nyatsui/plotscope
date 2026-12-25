/**
 * PlotScope Web UI — Single Plot, Multi-Plot Dashboard, Cross-Plot Sync,
 * Live Log Streaming, Selection Drill-Down, Auto/Manual Modes, and Exports.
 */
import { api, authUrl, onUnauthorized, setToken, WSClient } from "./api.js";

const state = {
  mode: "plot", // "plot" | "dashboard"
  theme: "dark",
  datasets: [],
  plots: [],
  dashboards: [],
  files: [],
  activePlotId: null,
  activePlotSpec: null,
  activeSourcePaths: [],
  activeDashboardId: null,
  activeDashTabIdx: 0,
  dashPlotDivs: new Map(), // plot_id -> HTMLElement
  dashPlotMeta: new Map(), // plot_id -> render payload
  userZoomRanges: new Map(), // plot_id -> [x0, x1] (preserved on live updates)
  syncGuard: false,
  refetchTimers: new Map(),
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 2800) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), ms);
}

function themedLayout(rawLayout) {
  const isLight = state.theme === "light";
  const bg = isLight ? "#ffffff" : "#0f172a";
  const fg = isLight ? "#0f172a" : "#e2e8f0";
  const grid = isLight ? "#e2e8f0" : "#1e293b";
  const layout = {
    ...rawLayout,
    paper_bgcolor: bg,
    plot_bgcolor: bg,
    font: { ...(rawLayout.font || {}), color: fg, family: "Inter, -apple-system, sans-serif", size: 12 },
    autosize: true,
  };
  for (const ax of ["xaxis", "yaxis"]) {
    if (layout[ax]) {
      layout[ax] = { ...layout[ax], gridcolor: grid, zerolinecolor: grid };
    }
  }
  return layout;
}

// ---------------------------------------------------------------------------
// Data Loading & Sidebar Rendering
// ---------------------------------------------------------------------------
async function refreshLists() {
  const [dsRes, plRes, dbRes, flRes] = await Promise.all([
    api("/datasets"),
    api("/plots"),
    api("/dashboards"),
    api("/workspace/files"),
  ]);
  state.datasets = dsRes.datasets || [];
  state.plots = plRes.plots || [];
  state.dashboards = dbRes.dashboards || [];
  state.files = flRes.files || [];
  renderSidebar();
  populateBuilderDatasets();
}

function renderSidebar() {
  const dbList = $("list-dashboards");
  dbList.innerHTML = "";
  for (const db of state.dashboards) {
    const li = document.createElement("li");
    li.className = "nav-item" + (state.mode === "dashboard" && state.activeDashboardId === db.dashboard_id ? " active" : "");
    li.innerHTML = `<span class="nav-label">${escapeHtml(db.spec.title || db.dashboard_id)}</span><span class="nav-sub">${db.spec.tabs.length}t</span>`;
    li.onclick = () => openDashboard(db.dashboard_id);
    dbList.appendChild(li);
  }
  if (!state.dashboards.length) dbList.innerHTML = `<li class="nav-item muted">No dashboards yet</li>`;

  const plList = $("list-plots");
  plList.innerHTML = "";
  for (const pl of state.plots) {
    const li = document.createElement("li");
    li.className = "nav-item" + (state.mode === "plot" && state.activePlotId === pl.plot_id ? " active" : "");
    li.innerHTML = `<span class="nav-label">${escapeHtml(pl.spec.title || pl.plot_id)}</span><span class="nav-sub">${pl.spec.type}</span>`;
    li.onclick = () => openPlot(pl.plot_id);
    plList.appendChild(li);
  }
  if (!state.plots.length) plList.innerHTML = `<li class="nav-item muted">No plots yet</li>`;

  const dsList = $("list-datasets");
  dsList.innerHTML = "";
  for (const ds of state.datasets) {
    const li = document.createElement("li");
    li.className = "nav-item";
    const watchTag = ds.watching ? "LIVE" : `${ds.row_count}r`;
    li.innerHTML = `<span class="nav-label">${escapeHtml(ds.name)}</span><span class="nav-sub">${watchTag}</span>`;
    li.onclick = () => inspectDataset(ds.dataset_id);
    dsList.appendChild(li);
  }

  const flList = $("list-files");
  flList.innerHTML = "";
  const activeRels = new Set((state.activeSourcePaths || []).map((p) => p.relative));
  for (const f of state.files.slice(0, 60)) {
    const li = document.createElement("li");
    li.className = "nav-item" + (activeRels.has(f.path) ? " active" : "");
    li.innerHTML = `<span class="nav-label" title="${escapeHtml(f.path)}">${escapeHtml(f.path)}</span>`;
    li.onclick = () => registerAndInspectFile(f.path);
    flList.appendChild(li);
  }
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------------------------------------------------------------------------
// Single Plot Rendering & Interactions
// ---------------------------------------------------------------------------
async function openPlot(plotId, { preserveRange = false } = {}) {
  state.mode = "plot";
  state.activePlotId = plotId;
  window.location.hash = `#/plot/${encodeURIComponent(plotId)}`;
  $("view-plot").classList.remove("hidden");
  $("view-dashboard").classList.add("hidden");
  $("btn-mode-plot").classList.add("active");
  $("btn-mode-dash").classList.remove("active");
  $("empty-state").classList.add("hidden");
  renderSidebar();

  const zoomRange = preserveRange ? state.userZoomRanges.get(plotId) : null;
  const qs = zoomRange ? `?x_min=${encodeURIComponent(zoomRange[0])}&x_max=${encodeURIComponent(zoomRange[1])}` : "";
  const [plotInfo, rendered] = await Promise.all([
    api(`/plots/${encodeURIComponent(plotId)}`),
    api(`/plots/${encodeURIComponent(plotId)}/render${qs}`),
  ]);

  $("active-plot-title").textContent = plotInfo.spec.title || plotId;
  $("active-plot-meta").textContent = `${plotInfo.spec.type}${rendered.downsampled ? " · downsampled (zoom for full detail)" : ""}`;
  $("sel-dragmode").value = plotInfo.spec.interaction?.dragmode || "zoom";
  state.activePlotSpec = plotInfo.spec;
  state.activeSourcePaths = plotInfo.source_paths || [];
  renderSidebar();

  const srcEl = $("active-plot-source");
  if (state.activeSourcePaths.length) {
    const relText = state.activeSourcePaths.map((p) => p.relative).join(" + ");
    const absText = state.activeSourcePaths.map((p) => p.absolute).join("\n");
    srcEl.textContent = `File: ${relText}`;
    srcEl.title = `${absText}\n(Click to copy path)`;
    srcEl.classList.remove("hidden");
    srcEl.onclick = async () => {
      try {
        await navigator.clipboard.writeText(state.activeSourcePaths.map((p) => p.absolute).join("\n"));
        showToast("Copied file path to clipboard");
      } catch (_) {
        showToast(absText, 4000);
      }
    };
  } else {
    srcEl.classList.add("hidden");
  }
  await populateActivePlotControls(plotInfo, rendered);

  const layout = themedLayout(rendered.layout);
  if (preserveRange && zoomRange && layout.xaxis) {
    layout.xaxis = { ...layout.xaxis, range: zoomRange, autorange: false };
  }

  const gd = $("single-plot-canvas");
  await Plotly.react(gd, rendered.traces, layout, { responsive: true, displaylogo: false });
  bindPlotEvents(gd, plotId, rendered);
  loadAnnotationsList(plotId);
}

function extractSelectionFromPlotlyEvent(ev) {
  const sampleIds = [];
  const timestamps = [];
  if (ev && Array.isArray(ev.points)) {
    for (const pt of ev.points) {
      if (Array.isArray(pt.customdata)) {
        if (pt.customdata[0] != null) sampleIds.push(Number(pt.customdata[0]));
        if (pt.customdata[1] != null) timestamps.push(Number(pt.customdata[1]));
      }
    }
  }
  let x_range = null;
  let y_range = null;
  let lasso_polygon = null;
  let kind = "points";
  if (ev?.range) {
    kind = "box";
    if (ev.range.x) x_range = [Number(ev.range.x[0]), Number(ev.range.x[1])];
    if (ev.range.y) y_range = [Number(ev.range.y[0]), Number(ev.range.y[1])];
  } else if (ev?.lassoPoints) {
    kind = "lasso";
    if (Array.isArray(ev.lassoPoints.x) && Array.isArray(ev.lassoPoints.y)) {
      lasso_polygon = ev.lassoPoints.x.map((x, i) => [Number(x), Number(ev.lassoPoints.y[i])]);
    }
  }
  const tsRange = timestamps.length ? [Math.min(...timestamps), Math.max(...timestamps)] : null;
  return {
    kind,
    sample_ids: [...new Set(sampleIds)],
    x_range,
    y_range,
    timestamp_range: tsRange,
    timestamps: timestamps.slice(0, 50),
    lasso_polygon,
    source: "browser",
  };
}

function bindPlotEvents(gd, plotId, rendered) {
  if (gd._rvizBoundPlotId === plotId) return;
  gd._rvizBoundPlotId = plotId;

  gd.on("plotly_selected", async (ev) => {
    if (!ev) return;
    const payload = extractSelectionFromPlotlyEvent(ev);
    if (!payload.sample_ids.length && !payload.x_range) return;
    try {
      await api(`/plots/${encodeURIComponent(plotId)}/selection`, { method: "POST", body: payload });
      if (state.mode === "plot" && state.activePlotId === plotId) {
        await showSelectionDrawer(plotId);
      }
    } catch (err) {
      showToast(`Selection error: ${err.message}`);
    }
  });

  gd.on("plotly_click", async (ev) => {
    if (!ev || !ev.points || !ev.points.length) return;
    const pt = ev.points[0];
    const sid = Array.isArray(pt.customdata) ? pt.customdata[0] : null;
    const ts = Array.isArray(pt.customdata) ? pt.customdata[1] : null;
    wsClient.send({ action: "cursor_update", plot_id: plotId, timestamp: ts, x: pt.x, y: pt.y });
    if (sid != null) {
      await api(`/plots/${encodeURIComponent(plotId)}/selection`, {
        method: "POST",
        body: {
          kind: "points",
          sample_ids: [Number(sid)],
          timestamps: ts != null ? [Number(ts)] : [],
          timestamp_range: ts != null ? [Number(ts), Number(ts)] : null,
          source: "browser_click",
        },
      });
      if (state.mode === "plot" && state.activePlotId === plotId) {
        await showSelectionDrawer(plotId);
      }
    }
  });

  gd.on("plotly_relayout", (ev) => {
    if (state.syncGuard || !ev) return;
    const x0 = ev["xaxis.range[0]"] ?? ev["xaxis.range"]?.[0];
    const x1 = ev["xaxis.range[1]"] ?? ev["xaxis.range"]?.[1];
    const y0 = ev["yaxis.range[0]"] ?? ev["yaxis.range"]?.[0];
    const y1 = ev["yaxis.range[1]"] ?? ev["yaxis.range"]?.[1];

    if (ev["xaxis.autorange"] === true) {
      state.userZoomRanges.delete(plotId);
      wsClient.send({ action: "viewport_update", plot_id: plotId, viewport: { x_range: null, y_range: null } });
      if (rendered.downsampled) scheduleDetailRefetch(plotId, gd, null);
      return;
    }

    const vp = {};
    if (x0 != null && x1 != null) {
      vp.x_range = [Number(x0), Number(x1)];
      state.userZoomRanges.set(plotId, vp.x_range);
    }
    if (y0 != null && y1 != null) vp.y_range = [Number(y0), Number(y1)];
    if (ev["scene.camera"]) vp.camera = ev["scene.camera"];

    if (Object.keys(vp).length) {
      wsClient.send({ action: "viewport_update", plot_id: plotId, viewport: vp });
      // Progressive full-detail refetch when zooming into downsampled time series
      if (vp.x_range && rendered.downsampled) {
        scheduleDetailRefetch(plotId, gd, vp.x_range);
      }
    }
  });
}

function scheduleDetailRefetch(plotId, gd, xRange) {
  clearTimeout(state.refetchTimers.get(plotId));
  const t = setTimeout(async () => {
    try {
      const qs = xRange ? `?x_min=${encodeURIComponent(xRange[0])}&x_max=${encodeURIComponent(xRange[1])}` : "";
      const fresh = await api(`/plots/${encodeURIComponent(plotId)}/render${qs}`);
      const layout = themedLayout(fresh.layout);
      if (xRange && layout.xaxis) layout.xaxis = { ...layout.xaxis, range: xRange, autorange: false };
      state.syncGuard = true;
      await Plotly.react(gd, fresh.traces, layout, { responsive: true, displaylogo: false });
      state.syncGuard = false;
    } catch (_) {}
  }, 160);
  state.refetchTimers.set(plotId, t);
}

async function showSelectionDrawer(plotId) {
  const data = await api(`/plots/${encodeURIComponent(plotId)}/selected-data?limit=50`);
  const drawer = $("selection-drawer");
  if (!data.count) {
    drawer.classList.add("hidden");
    return;
  }
  drawer.classList.remove("hidden");
  const ts = data.selection?.timestamp_range;
  $("selection-summary").textContent =
    `${data.total_selected} point(s) from ${data.source_dataset_id}` +
    (ts ? ` · t ∈ [${ts[0].toFixed(3)}, ${ts[1].toFixed(3)}]` : "");

  const wrap = $("selection-table-wrap");
  const rows = data.rows || [];
  if (!rows.length) {
    wrap.innerHTML = `<p class="muted">No raw rows mapped.</p>`;
    return;
  }
  const cols = Object.keys(rows[0]);
  let html = `<table class="data-table"><thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>`;
  for (const r of rows.slice(0, 30)) {
    html += `<tr>${cols.map((c) => `<td>${escapeHtml(r[c])}</td>`).join("")}</tr>`;
  }
  html += `</tbody></table>`;
  wrap.innerHTML = html;
}

// ---------------------------------------------------------------------------
// Dashboard View & Cross-Plot Synchronization
// ---------------------------------------------------------------------------
async function openDashboard(dashboardId, tabIdx = 0) {
  state.mode = "dashboard";
  state.activeDashboardId = dashboardId;
  state.activeDashTabIdx = tabIdx;
  window.location.hash = `#/dashboard/${encodeURIComponent(dashboardId)}`;
  $("view-plot").classList.add("hidden");
  $("view-dashboard").classList.remove("hidden");
  $("btn-mode-plot").classList.remove("active");
  $("btn-mode-dash").classList.add("active");
  renderSidebar();

  const dash = await api(`/dashboards/${encodeURIComponent(dashboardId)}`);
  $("dash-title").textContent = dash.spec.title || dashboardId;

  const tabsEl = $("dash-tabs");
  tabsEl.innerHTML = "";
  dash.spec.tabs.forEach((tab, idx) => {
    const btn = document.createElement("button");
    btn.className = "btn btn-xs" + (idx === tabIdx ? " active" : "");
    btn.textContent = tab.title;
    btn.onclick = () => openDashboard(dashboardId, idx);
    tabsEl.appendChild(btn);
  });

  const grid = $("dashboard-grid");
  grid.innerHTML = "";
  state.dashPlotDivs.clear();
  state.dashPlotMeta.clear();

  const tab = dash.spec.tabs[tabIdx];
  if (!tab) return;
  grid.style.gridTemplateColumns = `repeat(${tab.columns || 12}, minmax(0, 1fr))`;

  for (const item of tab.items) {
    const card = document.createElement("div");
    card.className = "dash-card";
    card.style.gridColumn = `${item.x + 1} / span ${item.w}`;
    card.style.gridRow = `${item.y + 1} / span ${item.h}`;
    card.style.height = `${Math.max(300, item.h * 240)}px`;

    const hdr = document.createElement("div");
    hdr.className = "dash-card-header";
    hdr.innerHTML = `<span><strong>${escapeHtml(item.plot_id)}</strong></span><div><button class="btn btn-xs" data-focus="${escapeHtml(item.plot_id)}">Focus</button></div>`;
    hdr.querySelector("button").onclick = () => openPlot(item.plot_id);

    const body = document.createElement("div");
    body.className = "dash-card-body";
    card.appendChild(hdr);
    card.appendChild(body);
    grid.appendChild(card);

    state.dashPlotDivs.set(item.plot_id, body);
    const rendered = await api(`/plots/${encodeURIComponent(item.plot_id)}/render`);
    state.dashPlotMeta.set(item.plot_id, rendered);
    await Plotly.newPlot(body, rendered.traces, themedLayout(rendered.layout), { responsive: true, displaylogo: false });
    bindPlotEvents(body, item.plot_id, rendered);
  }
}

function applyCrossPlotSync(eventType, data) {
  const targets = data.sync_targets || [];
  if (!targets.length) return;

  if (eventType === "viewport_changed" && data.viewport) {
    const vp = data.viewport;
    state.syncGuard = true;
    for (const pid of targets) {
      const div = state.dashPlotDivs.get(pid);
      if (!div) continue;
      const meta = state.dashPlotMeta.get(pid)?.meta || {};
      // Sync X range across time-series plots
      if (vp.x_range && meta.plot_type !== "trajectory_2d" && meta.plot_type !== "trajectory_3d") {
        Plotly.relayout(div, { "xaxis.range": vp.x_range }).catch(() => {});
      }
      // Sync timestamp cursor line across all time-series plots (even when triggered from 2D trajectory!)
      if (vp.cursor_timestamp != null && meta.plot_type !== "trajectory_2d" && meta.plot_type !== "trajectory_3d") {
        const baseShapes = (state.dashPlotMeta.get(pid)?.layout?.shapes || []).filter((s) => !s._rvizSync);
        baseShapes.push({
          _rvizSync: true,
          type: "line",
          xref: "x",
          yref: "paper",
          x0: vp.cursor_timestamp,
          x1: vp.cursor_timestamp,
          y0: 0,
          y1: 1,
          line: { color: "#38bdf8", width: 2, dash: "dot" },
        });
        Plotly.relayout(div, { shapes: baseShapes }).catch(() => {});
      }
    }
    setTimeout(() => { state.syncGuard = false; }, 50);
  }

  if (eventType === "selection_changed" && data.selection) {
    const sel = data.selection;
    const tsRange = sel.timestamp_range || sel.x_range;
    if (!tsRange) return;
    $("dash-sync-status").textContent = `Synced: t ∈ [${tsRange[0].toFixed(2)}, ${tsRange[1].toFixed(2)}]`;
    state.syncGuard = true;
    for (const pid of targets) {
      const div = state.dashPlotDivs.get(pid);
      if (!div) continue;
      const meta = state.dashPlotMeta.get(pid)?.meta || {};
      if (meta.plot_type === "trajectory_2d" || meta.plot_type === "trajectory_3d") continue;
      const baseShapes = (state.dashPlotMeta.get(pid)?.layout?.shapes || []).filter((s) => !s._rvizSync);
      if (tsRange[0] === tsRange[1]) {
        baseShapes.push({
          _rvizSync: true, type: "line", xref: "x", yref: "paper",
          x0: tsRange[0], x1: tsRange[0], y0: 0, y1: 1,
          line: { color: "#f59e0b", width: 2 },
        });
      } else {
        baseShapes.push({
          _rvizSync: true, type: "rect", xref: "x", yref: "paper",
          x0: tsRange[0], x1: tsRange[1], y0: 0, y1: 1,
          fillcolor: "rgba(245,158,11,0.18)", line: { color: "#f59e0b", width: 1 },
        });
      }
      Plotly.relayout(div, { shapes: baseShapes }).catch(() => {});
    }
    setTimeout(() => { state.syncGuard = false; }, 50);
  }
}

// ---------------------------------------------------------------------------
// Inspector: Auto Mode, Manual Builder & Annotations
// ---------------------------------------------------------------------------
function openInspectorTab(tabName) {
  $("inspector").classList.remove("hidden");
  document.querySelectorAll(".ins-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  ["suggest", "params", "builder", "annotate"].forEach((t) => {
    $(`ins-${t}`).classList.toggle("hidden", t !== tabName);
  });
}

function toggleParamGroup(method) {
  for (const m of ["anchormap", "tsne", "umap", "pca"]) {
    const el = $(`pg-${m}`);
    if (el) el.classList.toggle("hidden", m !== method);
  }
}

async function populateActivePlotControls(plotInfo, rendered) {
  const spec = plotInfo.spec || {};
  let cols = rendered.meta?.available_columns || [];
  let cats = new Set(rendered.meta?.categorical_columns || []);
  const dsId = plotInfo.active_dataset_id || spec.dataset_id;
  if (!cols.length && dsId) {
    try {
      const sc = await api(`/datasets/${encodeURIComponent(dsId)}/schema`);
      cols = (sc.columns || []).filter((c) => c.kind !== "vector" && !c.name.startsWith("_")).map((c) => c.name);
      cats = new Set(sc.categorical_columns || []);
    } catch (_) {}
  }

  // Sort categorical columns first so class labels (e.g. MNIST digit, label) are right at the top
  const sortedCols = [...cols].sort((a, b) => (cats.has(b) ? 1 : 0) - (cats.has(a) ? 1 : 0));
  const optsHtml =
    `<option value="">(none)</option>` +
    sortedCols
      .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}${cats.has(c) ? " [group]" : ""}</option>`)
      .join("");

  const curColor = spec.color || spec.group || "";
  for (const selId of ["sel-color-col", "p-color"]) {
    const el = $(selId);
    if (!el) continue;
    el.innerHTML = optsHtml;
    el.value = curColor;
  }

  // Sync live embedding parameter inputs from current spec.transform
  const tfRaw = Array.isArray(spec.transform) ? spec.transform[spec.transform.length - 1] : spec.transform;
  const method = tfRaw && ["anchormap", "pca", "tsne", "umap"].includes(tfRaw.type) ? tfRaw.type : "anchormap";
  $("p-method").value = method;
  $("p-ncomp").value = String(tfRaw?.n_components || (spec.z ? 3 : 2));
  $("p-seed").value = String(tfRaw?.random_state ?? 42);
  $("p-msize").value = spec.marker?.size ? String(spec.marker.size) : "";
  toggleParamGroup(method);

  if (tfRaw?.type === "anchormap") {
    $("p-am-preset").value = tfRaw.preset || "default";
    $("p-am-gtarget").value = tfRaw.global_target || "test";
    $("p-am-perp").value = tfRaw.perplexity ?? "";
    $("p-am-nn").value = tfRaw.n_neighbors ?? "";
    $("p-am-lnn").value = tfRaw.local_neighbors ?? "";
    $("p-am-lmix").value = tfRaw.local_mix ?? "";
    $("p-am-iter").value = tfRaw.n_iter ?? "";
    $("p-am-gw").value = tfRaw.global_weight ?? "";
  } else if (tfRaw?.type === "tsne") {
    $("p-tsne-perp").value = tfRaw.perplexity ?? 30;
    $("p-tsne-iter").value = tfRaw.max_iter ?? tfRaw.n_iter ?? 500;
    $("p-tsne-lr").value = tfRaw.learning_rate ?? "auto";
    $("p-tsne-exag").value = tfRaw.early_exaggeration ?? 12;
    $("p-tsne-metric").value = tfRaw.metric || "euclidean";
  } else if (tfRaw?.type === "umap") {
    $("p-umap-nn").value = tfRaw.n_neighbors ?? 15;
    $("p-umap-md").value = tfRaw.min_dist ?? 0.1;
    $("p-umap-spread").value = tfRaw.spread ?? 1.0;
    $("p-umap-metric").value = tfRaw.metric || "euclidean";
  } else if (tfRaw?.type === "pca") {
    $("p-pca-whiten").checked = Boolean(tfRaw.whiten);
  }
}

async function registerAndInspectFile(relPath) {
  try {
    const schema = await api("/datasets", { method: "POST", body: { path: relPath } });
    await refreshLists();
    await inspectDataset(schema.dataset_id);
  } catch (err) {
    showToast(`Failed to load ${relPath}: ${err.message}`);
  }
}

async function inspectDataset(datasetId) {
  openInspectorTab("suggest");
  const [schema, sug] = await Promise.all([
    api(`/datasets/${encodeURIComponent(datasetId)}/schema`),
    api(`/datasets/${encodeURIComponent(datasetId)}/suggest`, { method: "POST" }),
  ]);
  $("schema-box").innerHTML = `
    <div><strong>${escapeHtml(schema.name)}</strong> (${schema.format}, ${schema.row_count} rows)</div>
    ${schema.source_path ? `<div class="muted" style="word-break:break-all;margin:3px 0;">Path: <code>${escapeHtml(schema.source_path)}</code></div>` : ""}
    <div class="muted">Numeric: ${escapeHtml(schema.numeric_columns.join(", ") || "-")}</div>
    <div class="muted">Categorical: ${escapeHtml(schema.categorical_columns.join(", ") || "-")}</div>
    ${Object.keys(schema.array_columns || {}).length ? `<div class="muted">Arrays: ${escapeHtml(JSON.stringify(schema.array_columns))}</div>` : ""}
    <div style="margin-top:6px;">
      <button id="btn-watch-ds" class="btn btn-xs">${schema.watching ? "Stop Live Watch" : "Watch Live Log"}</button>
    </div>
  `;
  $("btn-watch-ds").onclick = async () => {
    try {
      await api(`/datasets/${encodeURIComponent(datasetId)}/watch`, { method: "POST", body: { enabled: !schema.watching } });
      showToast(!schema.watching ? "Live log watching started" : "Live log watching stopped");
      await refreshLists();
      await inspectDataset(datasetId);
    } catch (err) {
      showToast(err.message);
    }
  };

  const list = $("suggestions-list");
  list.innerHTML = "";
  for (const s of sug.suggestions || []) {
    const card = document.createElement("div");
    card.className = "suggestion-card";
    card.innerHTML = `
      <h4>#${s.rank} [${escapeHtml(s.plot_type)}] ${escapeHtml(s.title)}</h4>
      <p>${escapeHtml(s.reason)} (confidence: ${s.confidence})</p>
      <button class="btn btn-xs btn-primary">Create Plot</button>
    `;
    card.querySelector("button").onclick = async () => {
      try {
        const created = await api("/plots", { method: "POST", body: s.spec });
        await refreshLists();
        await openPlot(created.plot_id);
        showToast(`Created ${created.plot_id}`);
      } catch (err) {
        showToast(`Error: ${err.message}`);
      }
    };
    list.appendChild(card);
  }
}

function populateBuilderDatasets() {
  const sel = $("b-dataset");
  const prev = sel.value;
  sel.innerHTML = state.datasets.map((d) => `<option value="${escapeHtml(d.dataset_id)}">${escapeHtml(d.name)}</option>`).join("");
  if (prev && state.datasets.some((d) => d.dataset_id === prev)) sel.value = prev;
  if (sel.value) updateBuilderColumns(sel.value);
}

async function updateBuilderColumns(datasetId) {
  if (!datasetId) return;
  const schema = await api(`/datasets/${encodeURIComponent(datasetId)}/schema`);
  const cols = schema.columns.map((c) => c.name);
  const optNone = `<option value="">(none)</option>`;
  const opts = cols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
  $("b-x").innerHTML = optNone + opts;
  $("b-y").innerHTML = opts;
  $("b-z").innerHTML = optNone + opts;
  $("b-color").innerHTML = optNone + opts;
  $("b-group").innerHTML = optNone + opts;
  if (cols.length) $("b-x").value = cols[0];
  if (cols.length > 1) $("b-y").options[1].selected = true;
}

async function loadAnnotationsList(plotId) {
  const res = await api(`/plots/${encodeURIComponent(plotId)}/annotations`);
  const list = $("ann-list");
  list.innerHTML = "";
  for (const a of res.annotations || []) {
    const card = document.createElement("div");
    card.className = "suggestion-card";
    card.innerHTML = `
      <h4>[${escapeHtml(a.kind)}] ${escapeHtml(a.text)}</h4>
      <p>by ${escapeHtml(a.author)} · x=${a.x ?? a.x0 ?? "-"}, y=${a.y ?? "-"}</p>
      <button class="btn btn-xs">Delete</button>
    `;
    card.querySelector("button").onclick = async () => {
      await api(`/plots/${encodeURIComponent(plotId)}/annotations/${encodeURIComponent(a.annotation_id)}`, { method: "DELETE" });
      await openPlot(plotId, { preserveRange: true });
    };
    list.appendChild(card);
  }
}

// ---------------------------------------------------------------------------
// Exports (Browser Download + Live Capture Response)
// ---------------------------------------------------------------------------
async function exportCurrent(fmt) {
  if (state.mode === "dashboard" && state.activeDashboardId) {
    if (fmt === "json") {
      const bundle = await api(`/dashboards/${encodeURIComponent(state.activeDashboardId)}/bundle`);
      downloadText(JSON.stringify(bundle, null, 2), `${state.activeDashboardId}.dashboard.json`, "application/json");
      return;
    }
    const exp = await api("/exports", {
      method: "POST",
      body: { mode: "dashboard_screenshot", dashboard_id: state.activeDashboardId, format: "png", width: 1600, height: 1000 },
    });
    window.open(authUrl(`/api/v1/exports/${encodeURIComponent(exp.export_id)}/file`), "_blank");
    return;
  }

  if (!state.activePlotId) {
    showToast("Open a plot or dashboard first.");
    return;
  }
  if (fmt === "json") {
    const exp = await api("/exports", { method: "POST", body: { plot_id: state.activePlotId, format: "json" } });
    window.open(authUrl(`/api/v1/exports/${encodeURIComponent(exp.export_id)}/file`), "_blank");
    return;
  }
  // Client-side immediate Plotly.toImage download for single plot
  const gd = $("single-plot-canvas");
  const url = await Plotly.toImage(gd, { format: fmt, width: 1600, height: 1000, scale: 2 });
  const a = document.createElement("a");
  a.href = url;
  a.download = `${state.activePlotId}.${fmt}`;
  a.click();
  showToast(`Downloaded ${state.activePlotId}.${fmt}`);
}

function downloadText(text, filename, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------------------------
// WebSocket Events
// ---------------------------------------------------------------------------
const wsClient = new WSClient(
  async (msg) => {
    const ev = msg.event;
    const data = msg.data || {};
    if (ev === "plot_created") {
      await refreshLists();
      if (data.plot_id && !(state.mode === "plot" && state.activePlotId === data.plot_id)) {
        await openPlot(data.plot_id);
        showToast(`Opened plot: ${data.spec?.title || data.plot_id}`);
      }
    } else if (ev === "dashboard_created") {
      await refreshLists();
      if (data.dashboard_id && !(state.mode === "dashboard" && state.activeDashboardId === data.dashboard_id)) {
        await openDashboard(data.dashboard_id);
        showToast(`Opened dashboard: ${data.title || data.dashboard_id}`);
      }
    } else if (ev === "plot_deleted") {
      await refreshLists();
    } else if (ev === "plot_updated" || ev === "annotation_created") {
      if (state.mode === "plot" && state.activePlotId === data.plot_id) {
        await openPlot(data.plot_id, { preserveRange: true });
      }
    } else if (ev === "dataset_updated") {
      const affected = data.plot_ids || [];
      if (state.mode === "plot" && affected.includes(state.activePlotId)) {
        // Preserve user zoom range while streaming live updates!
        await openPlot(state.activePlotId, { preserveRange: true });
      } else if (state.mode === "dashboard") {
        for (const pid of affected) {
          const div = state.dashPlotDivs.get(pid);
          if (div) {
            const fresh = await api(`/plots/${encodeURIComponent(pid)}/render`);
            const layout = themedLayout(fresh.layout);
            const zr = state.userZoomRanges.get(pid);
            if (zr && layout.xaxis) layout.xaxis = { ...layout.xaxis, range: zr, autorange: false };
            await Plotly.react(div, fresh.traces, layout, { responsive: true, displaylogo: false });
          }
        }
      }
    } else if (ev === "viewport_changed" || ev === "selection_changed") {
      applyCrossPlotSync(ev, data);
    } else if (ev === "transform_progress") {
      showToast(`Transform ${data.status}: ${data.message || ""}`);
    } else if (ev === "capture_request") {
      try {
        const gd = data.plot_id && state.dashPlotDivs.get(data.plot_id) ? state.dashPlotDivs.get(data.plot_id) : $("single-plot-canvas");
        const imgUrl = await Plotly.toImage(gd, {
          format: data.format || "png",
          width: data.width || 1400,
          height: data.height || 900,
          scale: data.scale || 2,
        });
        wsClient.send({ action: "capture_response", request_id: data.request_id, image_base64: imgUrl, format: data.format || "png" });
      } catch (err) {
        wsClient.send({ action: "capture_response", request_id: data.request_id, error: String(err) });
      }
    }
  },
  (status) => {
    const b = $("ws-badge");
    b.textContent = `WS: ${status}`;
    b.className = "badge " + (status === "connected" ? "badge-ok" : "badge-warn");
  }
);

// ---------------------------------------------------------------------------
// Wire UI Controls & Hash Routing
// ---------------------------------------------------------------------------
function wireControls() {
  $("btn-refresh").onclick = refreshLists;
  $("btn-toggle-builder").onclick = () => openInspectorTab("builder");
  $("btn-edit-params").onclick = () => openInspectorTab("params");
  $("btn-add-ann").onclick = () => openInspectorTab("annotate");
  $("p-method").onchange = (e) => toggleParamGroup(e.target.value);

  $("sel-color-col").onchange = async (e) => {
    if (!state.activePlotId) return;
    const col = e.target.value || null;
    try {
      await api(`/plots/${encodeURIComponent(state.activePlotId)}`, {
        method: "PATCH",
        body: { color: col },
      });
      await openPlot(state.activePlotId, { preserveRange: true });
      showToast(col ? `Colored by '${col}'` : "Cleared color grouping");
    } catch (err) {
      showToast(`Color update failed: ${err.message}`, 3500);
    }
  };

  $("params-form").onsubmit = async (e) => {
    e.preventDefault();
    if (!state.activePlotId || !state.activePlotSpec) return;
    const cur = state.activePlotSpec;
    const method = $("p-method").value;
    const ncomp = Number($("p-ncomp").value) || 2;
    const seed = Number($("p-seed").value) || 42;
    const color = $("p-color").value || null;
    const msizeRaw = $("p-msize").value;

    const prevTf = Array.isArray(cur.transform) ? cur.transform[cur.transform.length - 1] : cur.transform;
    const tfStep = {
      type: method,
      n_components: ncomp,
      random_state: seed,
      ...(prevTf?.columns ? { columns: prevTf.columns } : {}),
    };
    const numOrUndef = (id) => ($(id).value !== "" ? Number($(id).value) : undefined);

    if (method === "anchormap") {
      tfStep.preset = $("p-am-preset").value;
      tfStep.global_target = $("p-am-gtarget").value;
      if (numOrUndef("p-am-perp") !== undefined) tfStep.perplexity = numOrUndef("p-am-perp");
      if (numOrUndef("p-am-nn") !== undefined) tfStep.n_neighbors = numOrUndef("p-am-nn");
      if (numOrUndef("p-am-lnn") !== undefined) tfStep.local_neighbors = numOrUndef("p-am-lnn");
      if (numOrUndef("p-am-lmix") !== undefined) tfStep.local_mix = numOrUndef("p-am-lmix");
      if (numOrUndef("p-am-iter") !== undefined) tfStep.n_iter = numOrUndef("p-am-iter");
      if (numOrUndef("p-am-gw") !== undefined) tfStep.global_weight = numOrUndef("p-am-gw");
    } else if (method === "tsne") {
      tfStep.perplexity = numOrUndef("p-tsne-perp") ?? 30;
      tfStep.max_iter = numOrUndef("p-tsne-iter") ?? 500;
      const lrRaw = $("p-tsne-lr").value.trim();
      tfStep.learning_rate = lrRaw === "" || lrRaw === "auto" ? "auto" : Number(lrRaw);
      tfStep.early_exaggeration = numOrUndef("p-tsne-exag") ?? 12;
      tfStep.metric = $("p-tsne-metric").value;
    } else if (method === "umap") {
      tfStep.n_neighbors = numOrUndef("p-umap-nn") ?? 15;
      tfStep.min_dist = numOrUndef("p-umap-md") ?? 0.1;
      tfStep.spread = numOrUndef("p-umap-spread") ?? 1.0;
      tfStep.metric = $("p-umap-metric").value;
    } else if (method === "pca") {
      tfStep.whiten = $("p-pca-whiten").checked;
    }

    const patch = {
      color,
      marker: { ...(cur.marker || {}), ...(msizeRaw ? { size: Number(msizeRaw) } : {}) },
    };
    // Only replace transform/axes when plot is an embedding/scatter or already had a reduction transform
    const isEmbed = cur.type === "embedding" || (prevTf && ["anchormap", "pca", "tsne", "umap"].includes(prevTf.type));
    if (isEmbed) {
      patch.type = "embedding";
      patch.transform = tfStep;
      patch.x = `${method}_0`;
      patch.y = `${method}_1`;
      patch.z = ncomp === 3 ? `${method}_2` : null;
    }

    showToast(`Computing ${method.toUpperCase()} (${ncomp}D)...`, 6000);
    try {
      await api(`/plots/${encodeURIComponent(state.activePlotId)}`, { method: "PATCH", body: patch });
      await openPlot(state.activePlotId);
      showToast(`Updated ${method.toUpperCase()} (${ncomp}D)`);
    } catch (err) {
      showToast(`Recompute failed: ${err.message}`, 4500);
    }
  };
  $("btn-close-inspector").onclick = () => $("inspector").classList.add("hidden");
  document.querySelectorAll(".ins-tab").forEach((btn) => {
    btn.onclick = () => openInspectorTab(btn.dataset.tab);
  });

  $("btn-theme").onclick = () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    if (state.mode === "plot" && state.activePlotId) openPlot(state.activePlotId, { preserveRange: true });
    if (state.mode === "dashboard" && state.activeDashboardId) openDashboard(state.activeDashboardId, state.activeDashTabIdx);
  };

  $("btn-mode-plot").onclick = () => {
    if (state.activePlotId) openPlot(state.activePlotId);
    else if (state.plots.length) openPlot(state.plots[0].plot_id);
  };
  $("btn-mode-dash").onclick = () => {
    if (state.activeDashboardId) openDashboard(state.activeDashboardId);
    else if (state.dashboards.length) openDashboard(state.dashboards[0].dashboard_id);
  };

  $("sel-dragmode").onchange = (e) => {
    Plotly.relayout($("single-plot-canvas"), { dragmode: e.target.value }).catch(() => {});
  };
  $("btn-log-y").onclick = async () => {
    if (!state.activePlotId) return;
    const info = await api(`/plots/${encodeURIComponent(state.activePlotId)}`);
    const cur = info.spec.axis_scale?.y === "log" ? "linear" : "log";
    await api(`/plots/${encodeURIComponent(state.activePlotId)}`, { method: "PATCH", body: { axis_scale: { ...info.spec.axis_scale, y: cur } } });
    await openPlot(state.activePlotId);
  };
  $("btn-reset-zoom").onclick = () => {
    if (!state.activePlotId) return;
    state.userZoomRanges.delete(state.activePlotId);
    Plotly.relayout($("single-plot-canvas"), { "xaxis.autorange": true, "yaxis.autorange": true }).catch(() => {});
  };
  $("btn-clear-selection").onclick = () => $("selection-drawer").classList.add("hidden");

  $("btn-drilldown-plot").onclick = async () => {
    if (!state.activePlotId) return;
    const sel = await api(`/plots/${encodeURIComponent(state.activePlotId)}/selected-data?limit=500`);
    if (!sel.count || !sel.source_dataset_id) return;
    const sids = sel.rows.map((r) => r._sample_id);
    const created = await api("/plots", {
      method: "POST",
      body: {
        dataset_id: sel.source_dataset_id,
        type: "table",
        title: `Selected Samples (${sids.length}) from ${state.activePlotId}`,
        filter: [{ column: Object.keys(sel.rows[0]).find((k) => k !== "_sample_id") || "_sample_id", op: "!=", value: "__never__" }],
      },
    });
    await refreshLists();
    await openPlot(created.plot_id);
  };

  $("btn-export-png").onclick = () => exportCurrent("png");
  $("btn-export-svg").onclick = () => exportCurrent("svg");
  $("btn-export-spec").onclick = () => exportCurrent("json");
  $("btn-dash-export-png").onclick = () => exportCurrent("png");

  $("b-dataset").onchange = (e) => updateBuilderColumns(e.target.value);
  $("builder-form").onsubmit = async (e) => {
    e.preventDefault();
    const dsId = $("b-dataset").value;
    const yVals = Array.from($("b-y").selectedOptions).map((o) => o.value);
    const tf = $("b-transform").value;
    const spec = {
      dataset_id: dsId,
      type: $("b-type").value,
      title: $("b-title").value || undefined,
      x: $("b-x").value || undefined,
      y: yVals.length === 1 ? yVals[0] : (yVals.length > 1 ? yVals : undefined),
      z: $("b-z").value || undefined,
      color: $("b-color").value || undefined,
      group: $("b-group").value || undefined,
      axis_scale: { x: $("b-xscale").value, y: $("b-yscale").value },
    };
    if (tf) {
      const m3d = tf.endsWith("3d");
      const baseTf = m3d ? tf.slice(0, -2) : tf;
      if (["anchormap", "pca", "tsne", "umap"].includes(baseTf)) {
        const ncomp = m3d ? 3 : 2;
        spec.type = "embedding";
        spec.transform = { type: baseTf, n_components: ncomp, random_state: 42 };
        spec.x = `${baseTf}_0`;
        spec.y = `${baseTf}_1`;
        if (ncomp === 3) spec.z = `${baseTf}_2`;
      } else if (tf === "moving_average") {
        spec.transform = { type: "moving_average", columns: yVals, window: 5 };
      } else if (tf === "fft" || tf === "psd") {
        spec.transform = { type: tf, column: yVals[0] };
        spec.x = "frequency";
        spec.y = tf === "fft" ? "magnitude" : "psd_db";
      } else {
        spec.transform = { type: tf, columns: yVals };
      }
    }
    try {
      const created = await api("/plots", { method: "POST", body: spec });
      await refreshLists();
      await openPlot(created.plot_id);
      showToast(`Created plot '${created.plot_id}'`);
    } catch (err) {
      showToast(`Validation error: ${err.message}`, 4000);
    }
  };

  $("ann-form").onsubmit = async (e) => {
    e.preventDefault();
    if (!state.activePlotId) return;
    const kind = $("a-kind").value;
    const v1 = $("a-x").value !== "" ? Number($("a-x").value) : null;
    const v2 = $("a-y").value !== "" ? Number($("a-y").value) : null;
    const payload = {
      kind,
      text: $("a-text").value,
      color: $("a-color").value,
      author: "user",
      ...(kind === "region" ? { x0: v1, x1: v2 } : { x: v1, y: v2 }),
    };
    await api(`/plots/${encodeURIComponent(state.activePlotId)}/annotations`, { method: "POST", body: payload });
    $("a-text").value = "";
    await openPlot(state.activePlotId, { preserveRange: true });
    showToast("Annotation added");
  };
}

async function routeFromHash() {
  const h = window.location.hash || "";
  const pm = h.match(/^#\/plot\/(.+)$/);
  const dm = h.match(/^#\/dashboard\/(.+)$/);
  if (dm) {
    await openDashboard(decodeURIComponent(dm[1]));
  } else if (pm) {
    await openPlot(decodeURIComponent(pm[1]));
  } else if (state.dashboards.length) {
    await openDashboard(state.dashboards[0].dashboard_id);
  } else if (state.plots.length) {
    await openPlot(state.plots[0].plot_id);
  }
}

async function boot() {
  wireControls();
  onUnauthorized(() => {
    $("auth-modal").classList.remove("hidden");
  });
  $("auth-form").onsubmit = async (e) => {
    e.preventDefault();
    $("auth-error").textContent = "";
    setToken($("auth-token-input").value);
    try {
      await refreshLists();
      $("auth-modal").classList.add("hidden");
      wsClient.connect();
      await routeFromHash();
      showToast("Authenticated");
    } catch (err) {
      $("auth-error").textContent = "Invalid token: " + err.message;
    }
  };
  try {
    await refreshLists();
    wsClient.connect();
    await routeFromHash();
  } catch (_) {
    // 401 handler opens the token modal automatically
  }
  window.addEventListener("hashchange", routeFromHash);
}

boot();
