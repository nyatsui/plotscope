"""Layer 8: Export Manager — PNG, SVG, Dashboard Screenshot, Reproducible Bundle & Headless Chrome.

Distinguishes 3 export modes:
1. `live_view`: Captures the exact state from an active connected browser tab.
2. `reproducible_spec`: Renders directly from PlotSpec + dataset + saved viewport/annotations offline.
3. `dashboard_screenshot`: Renders the full dashboard grid layout as a PNG screenshot.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from plotscope.config import ServerConfig
from plotscope.dashboards.manager import DashboardManager
from plotscope.interactions.manager import InteractionManager
from plotscope.plots.manager import PlotManager
from plotscope.security import SecurityManager


def find_chrome_executable() -> str | None:
    """Locate a local Chromium/Chrome executable if available (zero network required)."""
    env_bin = os.environ.get("PLOTSCOPE_CHROME_PATH")
    if env_bin and Path(env_bin).exists():
        return env_bin
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def headless_export_available() -> tuple[bool, str]:
    try:
        import playwright  # noqa: F401
    except ImportError:
        return False, "Optional package 'playwright' not installed (install with: pip install 'plotscope[headless]')."
    chrome = find_chrome_executable()
    if chrome:
        return True, f"Playwright + system Chrome ({chrome})"
    return True, "Playwright (bundled Chromium)"


@dataclass
class ExportRecord:
    export_id: str
    mode: str
    format: str
    status: str = "completed"
    plot_id: str | None = None
    dashboard_id: str | None = None
    output_path: str | None = None
    width: int = 1200
    height: int = 800
    scale: float = 2.0
    warnings: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    data_bytes: bytes | None = field(default=None, repr=False)

    def to_dict(self, *, include_base64: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "export_id": self.export_id,
            "mode": self.mode,
            "format": self.format,
            "status": self.status,
            "plot_id": self.plot_id,
            "dashboard_id": self.dashboard_id,
            "output_path": self.output_path,
            "width": self.width,
            "height": self.height,
            "scale": self.scale,
            "warnings": self.warnings,
            "size_bytes": len(self.data_bytes) if self.data_bytes else 0,
            "created_at": self.created_at,
        }
        if include_base64 and self.data_bytes is not None:
            d["image_base64"] = base64.b64encode(self.data_bytes).decode("ascii")
        return d


class ExportManager:
    def __init__(
        self,
        config: ServerConfig,
        security: SecurityManager,
        plot_manager: PlotManager,
        dashboard_manager: DashboardManager,
        interaction_manager: InteractionManager,
    ) -> None:
        self.config = config
        self.security = security
        self.plot_manager = plot_manager
        self.dashboard_manager = dashboard_manager
        self.interaction_manager = interaction_manager
        self._exports: dict[str, ExportRecord] = {}
        self._pending_live: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._live_capture_requester: Callable[[dict[str, Any]], Awaitable[bool]] | None = None

    def set_live_capture_requester(
        self, requester: Callable[[dict[str, Any]], Awaitable[bool]]
    ) -> None:
        self._live_capture_requester = requester

    def resolve_live_capture(self, request_id: str, payload: dict[str, Any]) -> None:
        fut = self._pending_live.pop(request_id, None)
        if fut and not fut.done():
            fut.set_result(payload)

    def get(self, export_id: str) -> ExportRecord:
        if export_id not in self._exports:
            raise KeyError(f"Export not found: '{export_id}'")
        return self._exports[export_id]

    async def export(self, req: dict[str, Any]) -> ExportRecord:
        mode = req.get("mode", "reproducible_spec")
        fmt = str(req.get("format", "png")).lower()
        plot_id = req.get("plot_id")
        dashboard_id = req.get("dashboard_id")
        width = int(req.get("width", 1200))
        height = int(req.get("height", 800))
        scale = float(req.get("scale", 2.0))
        background = req.get("background")
        font_size = req.get("font_size")
        show_legend = req.get("show_legend")
        output_path_raw = req.get("output_path")
        overwrite = bool(req.get("overwrite", False))
        include_viewport = bool(req.get("include_viewport", True))

        target_path: Path | None = None
        if output_path_raw:
            target_path = self.security.check_export_target(output_path_raw, overwrite=overwrite)

        export_id = f"exp_{uuid.uuid4().hex[:10]}"
        warnings: list[str] = []

        # JSON reproducible bundle export (no browser needed)
        if fmt == "json":
            if dashboard_id:
                bundle = self.dashboard_manager.export_bundle(dashboard_id)
                bundle["viewports"] = {
                    p["plot_id"]: self.interaction_manager.get_viewport(p["plot_id"])
                    for p in bundle.get("plots", [])
                }
                bundle["annotations"] = {
                    p["plot_id"]: self.interaction_manager.list_annotations(p["plot_id"])
                    for p in bundle.get("plots", [])
                }
            elif plot_id:
                rec = self.plot_manager.get(plot_id)
                bundle = rec.spec.to_public_dict()
                if include_viewport:
                    bundle["view_state"] = self.interaction_manager.get_viewport(plot_id)
                bundle["annotation"] = list(bundle.get("annotation") or []) + self.interaction_manager.list_annotations(plot_id)
            else:
                raise ValueError("JSON export requires 'plot_id' or 'dashboard_id'.")

            raw_bytes = json.dumps(bundle, indent=2).encode("utf-8")
            if target_path:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(raw_bytes)
            record = ExportRecord(
                export_id=export_id,
                mode=mode,
                format="json",
                plot_id=plot_id,
                dashboard_id=dashboard_id,
                output_path=str(target_path) if target_path else None,
                width=width,
                height=height,
                scale=scale,
                warnings=warnings,
                data_bytes=raw_bytes,
            )
            self._exports[export_id] = record
            return record

        if fmt not in ("png", "svg"):
            raise ValueError(f"Unsupported export format: '{fmt}'. Supported: png, svg, json.")

        # Mode 1: live_view via connected browser WebSocket
        if mode == "live_view" and self._live_capture_requester is not None:
            req_id = f"cap_{uuid.uuid4().hex[:8]}"
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[dict[str, Any]] = loop.create_future()
            self._pending_live[req_id] = fut
            sent = await self._live_capture_requester(
                {
                    "request_id": req_id,
                    "plot_id": plot_id,
                    "dashboard_id": dashboard_id,
                    "format": fmt,
                    "width": width,
                    "height": height,
                    "scale": scale,
                }
            )
            if sent:
                try:
                    resp = await asyncio.wait_for(fut, timeout=15.0)
                    img_b64 = resp.get("image_base64", "")
                    if "," in img_b64:
                        img_b64 = img_b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(img_b64)
                    if target_path:
                        target_path.parent.mkdir(parents=True, exist_ok=True)
                        target_path.write_bytes(raw_bytes)
                    record = ExportRecord(
                        export_id=export_id,
                        mode="live_view",
                        format=fmt,
                        plot_id=plot_id,
                        dashboard_id=dashboard_id,
                        output_path=str(target_path) if target_path else None,
                        width=width,
                        height=height,
                        scale=scale,
                        warnings=resp.get("warnings", []),
                        data_bytes=raw_bytes,
                    )
                    self._exports[export_id] = record
                    return record
                except asyncio.TimeoutError:
                    self._pending_live.pop(req_id, None)
                    warnings.append("live_view_timeout_fell_back_to_headless")
            else:
                self._pending_live.pop(req_id, None)
                warnings.append("no_active_browser_fell_back_to_headless")

        # Mode 2 & 3: Headless Chromium/Playwright offline render
        ok, reason = headless_export_available()
        if not ok:
            raise RuntimeError(reason)

        plotly_js = self.config.frontend_dir / "vendor" / "plotly.min.js"
        if not plotly_js.exists():
            raise RuntimeError(
                f"Local Plotly bundle missing at {plotly_js}. Run `npm --prefix frontend run vendor`."
            )

        if mode == "dashboard_screenshot" or (dashboard_id and not plot_id):
            if not dashboard_id:
                raise ValueError("dashboard_screenshot requires 'dashboard_id'.")
            raw_bytes, extra_warns = await self._render_dashboard_headless(
                dashboard_id=dashboard_id,
                plotly_js=plotly_js,
                width=width,
                height=height,
                scale=scale,
                background=background or "#0b1120",
            )
            warnings.extend(extra_warns)
            actual_fmt = "png"
        else:
            if not plot_id:
                raise ValueError("Plot export requires 'plot_id'.")
            raw_bytes, extra_warns = await self._render_plot_headless(
                plot_id=plot_id,
                plotly_js=plotly_js,
                fmt=fmt,
                width=width,
                height=height,
                scale=scale,
                background=background,
                font_size=font_size,
                show_legend=show_legend,
                include_viewport=include_viewport,
            )
            warnings.extend(extra_warns)
            actual_fmt = fmt

        if target_path:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(raw_bytes)

        record = ExportRecord(
            export_id=export_id,
            mode=mode,
            format=actual_fmt,
            plot_id=plot_id,
            dashboard_id=dashboard_id,
            output_path=str(target_path) if target_path else None,
            width=width,
            height=height,
            scale=scale,
            warnings=warnings,
            data_bytes=raw_bytes,
        )
        self._exports[export_id] = record
        return record

    async def _launch_browser(self, p: Any) -> Any:
        chrome_path = find_chrome_executable()
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": [
                "--no-sandbox",
                "--disable-gpu-sandbox",
                "--disable-accelerated-2d-canvas",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
            ],
        }
        if chrome_path:
            launch_kwargs["executable_path"] = chrome_path
        return await p.chromium.launch(**launch_kwargs)

    async def _render_plot_headless(
        self,
        *,
        plot_id: str,
        plotly_js: Path,
        fmt: str,
        width: int,
        height: int,
        scale: float,
        background: str | None,
        font_size: int | None,
        show_legend: bool | None,
        include_viewport: bool,
    ) -> tuple[bytes, list[str]]:
        from playwright.async_api import async_playwright

        anns = self.interaction_manager.list_annotations(plot_id)
        rendered = self.plot_manager.render(plot_id, extra_annotations=anns)
        layout = dict(rendered.layout)
        warnings = list(rendered.warnings)

        if include_viewport:
            vp = self.interaction_manager.get_viewport(plot_id)
            if vp.get("x_range") and "xaxis" in layout:
                layout["xaxis"] = {**layout["xaxis"], "range": vp["x_range"]}
            if vp.get("y_range") and "yaxis" in layout:
                layout["yaxis"] = {**layout["yaxis"], "range": vp["y_range"]}
            if vp.get("camera") and "scene" in layout:
                layout["scene"] = {**layout["scene"], "camera": vp["camera"]}

        bg = background or "#0f172a"
        is_light = bg.lower() in ("#fff", "#ffffff", "white", "transparent")
        fg = "#0f172a" if is_light else "#e2e8f0"
        grid = "#cbd5e1" if is_light else "#1e293b"

        layout["paper_bgcolor"] = bg
        layout["plot_bgcolor"] = bg
        layout["font"] = {
            **(layout.get("font") or {}),
            "color": fg,
            "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            **({"size": font_size} if font_size else {}),
        }
        if show_legend is not None:
            layout["showlegend"] = show_legend
        for ax in ("xaxis", "yaxis"):
            if ax in layout:
                layout[ax] = {**layout[ax], "gridcolor": grid, "zerolinecolor": grid}

        layout["width"] = width
        layout["height"] = height

        if fmt == "svg" and any(t.get("type") in ("scattergl", "scatter3d") for t in rendered.traces):
            if "webgl_rasterized_in_svg" not in warnings:
                warnings.append("webgl_rasterized_in_svg")

        async with async_playwright() as p:
            browser = await self._launch_browser(p)
            try:
                page = await browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=min(scale, 3.0))
                await page.set_content(
                    f"<!doctype html><html><body style='margin:0;background:{bg};'><div id='chart' style='width:{width}px;height:{height}px;'></div></body></html>"
                )
                await page.add_script_tag(path=str(plotly_js))
                data_url: str = await page.evaluate(
                    """async ({traces, layout, fmt, width, height, scale}) => {
                        const gd = document.getElementById('chart');
                        await Plotly.newPlot(gd, traces, layout, {displayModeBar: false, staticPlot: false});
                        if (fmt === 'svg') {
                            return await Plotly.toImage(gd, {format: 'svg', width, height});
                        }
                        return await Plotly.toImage(gd, {format: 'png', width, height, scale});
                    }""",
                    {"traces": rendered.traces, "layout": layout, "fmt": fmt, "width": width, "height": height, "scale": scale},
                )
            finally:
                await browser.close()

        if fmt == "svg":
            # Plotly returns data:image/svg+xml,... (URL-encoded)
            from urllib.parse import unquote

            if data_url.startswith("data:image/svg+xml;base64,"):
                raw = base64.b64decode(data_url.split(",", 1)[1])
            elif "," in data_url:
                raw = unquote(data_url.split(",", 1)[1]).encode("utf-8")
            else:
                raw = data_url.encode("utf-8")
            return raw, warnings

        b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        return base64.b64decode(b64), warnings

    async def _render_dashboard_headless(
        self,
        *,
        dashboard_id: str,
        plotly_js: Path,
        width: int,
        height: int,
        scale: float,
        background: str,
    ) -> tuple[bytes, list[str]]:
        from playwright.async_api import async_playwright

        rec = self.dashboard_manager.get(dashboard_id)
        if not rec.spec.tabs:
            raise ValueError(f"Dashboard '{dashboard_id}' has no tabs to render.")
        tab = rec.spec.tabs[0]
        panels: list[dict[str, Any]] = []
        warnings: list[str] = []

        for item in tab.items:
            anns = self.interaction_manager.list_annotations(item.plot_id)
            rendered = self.plot_manager.render(item.plot_id, extra_annotations=anns)
            warnings.extend(rendered.warnings)
            layout = dict(rendered.layout)
            layout["paper_bgcolor"] = "#0f172a"
            layout["plot_bgcolor"] = "#0f172a"
            layout["font"] = {"color": "#e2e8f0", "family": "Inter, -apple-system, sans-serif", "size": 12}
            for ax in ("xaxis", "yaxis"):
                if ax in layout:
                    layout[ax] = {**layout[ax], "gridcolor": "#1e293b", "zerolinecolor": "#334155"}
            panels.append(
                {
                    "plot_id": item.plot_id,
                    "x": item.x,
                    "y": item.y,
                    "w": item.w,
                    "h": item.h,
                    "traces": rendered.traces,
                    "layout": layout,
                }
            )

        html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 18px; background: {background}; color: #e2e8f0; font-family: Inter, -apple-system, sans-serif; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 14px; border-bottom: 1px solid #1e293b; padding-bottom: 10px; }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 600; color: #f8fafc; }}
  .sub {{ font-size: 12px; color: #94a3b8; }}
  .grid {{ display: grid; grid-template-columns: repeat({tab.columns}, 1fr); gap: 14px; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 8px; overflow: hidden; }}
</style>
</head>
<body>
  <header>
    <h1>{rec.spec.title}</h1>
    <div class="sub">{tab.title} · plotscope</div>
  </header>
  <div class="grid" id="grid"></div>
</body>
</html>"""

        async with async_playwright() as p:
            browser = await self._launch_browser(p)
            try:
                page = await browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=min(scale, 2.0))
                await page.set_content(html)
                await page.add_script_tag(path=str(plotly_js))
                await page.evaluate(
                    """async ({panels}) => {
                        const grid = document.getElementById('grid');
                        for (const p of panels) {
                            const card = document.createElement('div');
                            card.className = 'card';
                            card.style.gridColumn = `${p.x + 1} / span ${p.w}`;
                            card.style.gridRow = `${p.y + 1} / span ${p.h}`;
                            card.style.height = `${Math.max(300, p.h * 260)}px`;
                            const div = document.createElement('div');
                            div.style.width = '100%';
                            div.style.height = '100%';
                            card.appendChild(div);
                            grid.appendChild(card);
                            await Plotly.newPlot(div, p.traces, {...p.layout, autosize: true}, {displayModeBar: false, responsive: true});
                        }
                    }""",
                    {"panels": panels},
                )
                await page.wait_for_timeout(150)
                # Composite each rendered Plotly panel via Plotly.toImage onto a crisp high-DPI 2D canvas.
                # This avoids GPU/compositor black-frame glitches in headless/sandboxed environments.
                data_url: str = await page.evaluate(
                    """async ({title, tabTitle, columns, panels, width, background, scale}) => {
                        const pad = 20;
                        const headerH = 52;
                        const gap = 14;
                        const rowH = 260;
                        const maxRow = panels.reduce((m, p) => Math.max(m, p.y + p.h), 1);
                        const totalW = width;
                        const totalH = pad * 2 + headerH + maxRow * rowH + Math.max(0, maxRow - 1) * gap;
                        const dpr = Math.min(scale || 1.5, 2.0);
                        const canvas = document.createElement('canvas');
                        canvas.width = Math.round(totalW * dpr);
                        canvas.height = Math.round(totalH * dpr);
                        const ctx = canvas.getContext('2d', { willReadFrequently: true });
                        ctx.scale(dpr, dpr);
                        ctx.fillStyle = background;
                        ctx.fillRect(0, 0, totalW, totalH);

                        // Header
                        ctx.fillStyle = '#f8fafc';
                        ctx.font = '600 20px Inter, -apple-system, sans-serif';
                        ctx.fillText(title, pad, pad + 22);
                        ctx.fillStyle = '#94a3b8';
                        ctx.font = '12px Inter, -apple-system, sans-serif';
                        ctx.fillText(tabTitle + ' · plotscope', pad, pad + 40);
                        ctx.strokeStyle = '#1e293b';
                        ctx.beginPath();
                        ctx.moveTo(pad, pad + headerH - 6);
                        ctx.lineTo(totalW - pad, pad + headerH - 6);
                        ctx.stroke();

                        const colW = (totalW - pad * 2 - gap * (columns - 1)) / columns;
                        const divs = document.querySelectorAll('#grid .card > div');
                        for (let i = 0; i < panels.length; i++) {
                            const p = panels[i];
                            const px = pad + p.x * (colW + gap);
                            const py = pad + headerH + p.y * (rowH + gap);
                            const pw = p.w * colW + (p.w - 1) * gap;
                            const ph = p.h * rowH + (p.h - 1) * gap;
                            ctx.fillStyle = '#0f172a';
                            ctx.strokeStyle = '#334155';
                            ctx.lineWidth = 1.5;
                            ctx.fillRect(px, py, pw, ph);
                            ctx.strokeRect(px, py, pw, ph);

                            const imgUrl = await Plotly.toImage(divs[i], {
                                format: 'png',
                                width: Math.round(pw - 12),
                                height: Math.round(ph - 12),
                                scale: dpr,
                            });
                            await new Promise((resolve, reject) => {
                                const img = new Image();
                                img.onload = () => { ctx.drawImage(img, px + 6, py + 6, pw - 12, ph - 12); resolve(); };
                                img.onerror = reject;
                                img.src = imgUrl;
                            });
                        }
                        return canvas.toDataURL('image/png');
                    }""",
                    {
                        "title": rec.spec.title,
                        "tabTitle": tab.title,
                        "columns": tab.columns,
                        "panels": panels,
                        "width": width,
                        "background": background,
                        "scale": scale,
                    },
                )
                b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
                png_bytes = base64.b64decode(b64)
            finally:
                await browser.close()

        return png_bytes, sorted(set(warnings))
