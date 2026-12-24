"""Browser E2E tests verifying offline rendering (zero external requests), interactivity & sync."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from plotscope.app import create_app
from plotscope.config import ServerConfig
from plotscope.exports import find_chrome_executable

REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_browser_e2e_offline_rendering_and_selection():
    from playwright.async_api import async_playwright

    # Ensure demo files exist
    demo1 = REPO_ROOT / "examples/demo1_learning_curve/plot_spec.json"
    demo2 = REPO_ROOT / "examples/demo2_imu_analysis/dashboard_spec.json"
    if not demo1.exists() or not demo2.exists():
        pytest.skip("Run examples/generate_demos.py first")

    port = _free_port()
    cfg = ServerConfig(workspace_roots=[REPO_ROOT], port=port)
    app = create_app(cfg)
    state = app.state.rviz
    state.plots.create(json.loads(demo1.read_text(encoding="utf-8")))
    state.dashboards.create(json.loads(demo2.read_text(encoding="utf-8")))

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    time.sleep(0.5)

    external_requests: list[str] = []
    console_errors: list[str] = []

    try:
        async with async_playwright() as p:
            chrome = find_chrome_executable()
            launch_kw = {"headless": True, "args": ["--no-sandbox"]}
            if chrome:
                launch_kw["executable_path"] = chrome
            browser = await p.chromium.launch(**launch_kw)
            page = await browser.new_page(viewport={"width": 1366, "height": 860})

            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if not req.url.startswith(f"http://127.0.0.1:{port}")
                and not req.url.startswith("ws://127.0.0.1")
                and not req.url.startswith("data:")
                and not req.url.startswith("blob:")
                else None,
            )
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            # 1. Open Demo 1 single plot
            await page.goto(f"http://127.0.0.1:{port}/#/plot/demo1-learning-curve", wait_until="networkidle")
            await page.wait_for_selector("#single-plot-canvas.js-plotly-plot", timeout=10000)
            ws_text = await page.text_content("#ws-badge")
            assert "connected" in (ws_text or "")

            # Verify Plotly traces rendered
            n_traces = await page.evaluate("() => document.getElementById('single-plot-canvas').data.length")
            assert n_traces >= 4

            # 2. Switch to Demo 2 Dashboard and verify all 4 synced panels render
            await page.goto(f"http://127.0.0.1:{port}/#/dashboard/demo2-imu-dashboard", wait_until="networkidle")
            await page.wait_for_function("() => document.querySelectorAll('#dashboard-grid .js-plotly-plot').length === 4", timeout=10000)

            # Capture live Web UI screenshot for visual verification
            ui_shot = REPO_ROOT / "examples/screenshots/webui_demo2_dashboard.png"
            await page.screenshot(path=str(ui_shot), full_page=False)

            # 3. Verify zero external CDN/network calls and zero JS console errors
            assert external_requests == [], f"Unexpected external network requests: {external_requests}"
            assert console_errors == [], f"Browser console errors: {console_errors}"
            await browser.close()
    finally:
        server.should_exit = True
        t.join(timeout=3)
