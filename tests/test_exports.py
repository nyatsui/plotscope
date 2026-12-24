"""Tests for Layer 8 Export Manager: headless PNG, SVG, dashboard PNG, WebGL caveat & JSON bundle."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from plotscope.app import create_app
from plotscope.config import ServerConfig


def test_headless_png_svg_dashboard_and_webgl_warning(tmp_path: Path):
    (tmp_path / "d.csv").write_text("x,y,z\n0,1,0\n1,3,1\n2,2,2\n3,5,3\n")
    app = create_app(ServerConfig(workspace_roots=[tmp_path]))
    client = TestClient(app)

    # 2D line plot
    client.post("/api/v1/plots", json={"plot_id": "p2d", "source": "d.csv", "type": "line", "x": "x", "y": "y", "title": "2D Line"})
    # 3D scatter plot (WebGL)
    client.post("/api/v1/plots", json={"plot_id": "p3d", "source": "d.csv", "type": "scatter_3d", "x": "x", "y": "y", "z": "z", "title": "3D Cloud"})
    # Dashboard
    client.post(
        "/api/v1/dashboards",
        json={
            "dashboard_id": "dash1",
            "title": "Export Test Dashboard",
            "tabs": [{"tab_id": "t1", "title": "Main", "items": [{"plot_id": "p2d", "x": 0, "y": 0, "w": 12, "h": 2}]}],
        },
    )

    # 1. Headless PNG (no browser open!)
    r_png = client.post(
        "/api/v1/exports",
        json={"plot_id": "p2d", "format": "png", "width": 800, "height": 500, "scale": 1.0, "output_path": "out/p2d.png"},
    )
    assert r_png.status_code == 200, r_png.text
    png_file = tmp_path / "out/p2d.png"
    assert png_file.exists() and png_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # 2. Headless SVG (true vector)
    r_svg = client.post(
        "/api/v1/exports",
        json={"plot_id": "p2d", "format": "svg", "width": 800, "height": 500, "output_path": "out/p2d.svg"},
    )
    assert r_svg.status_code == 200, r_svg.text
    svg_text = (tmp_path / "out/p2d.svg").read_text(encoding="utf-8")
    assert "<svg" in svg_text

    # 3. 3D WebGL SVG emits explicit rasterization caveat warning
    r_3d_svg = client.post(
        "/api/v1/exports",
        json={"plot_id": "p3d", "format": "svg", "width": 600, "height": 400},
    )
    assert r_3d_svg.status_code == 200, r_3d_svg.text
    assert "webgl_rasterized_in_svg" in r_3d_svg.json()["warnings"]

    # 4. Headless Dashboard PNG screenshot
    r_dash = client.post(
        "/api/v1/exports",
        json={"dashboard_id": "dash1", "mode": "dashboard_screenshot", "format": "png", "width": 900, "height": 600, "output_path": "out/dash1.png"},
    )
    assert r_dash.status_code == 200, r_dash.text
    assert (tmp_path / "out/dash1.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # 5. Download endpoint serves file bytes directly
    exp_id = r_png.json()["export_id"]
    dl = client.get(f"/api/v1/exports/{exp_id}/file")
    assert dl.status_code == 200 and dl.headers["content-type"] == "image/png"
