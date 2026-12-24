"""End-to-end demo runner: generates data, populates PlotScope, verifies API/CLI & exports screenshots."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from generate_demos import generate_all

from plotscope.api.router import AppState
from plotscope.config import ServerConfig


async def run_all_demos() -> dict[str, str]:
    generate_all()
    screenshots = ROOT / "examples" / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)

    cfg = ServerConfig(workspace_roots=[ROOT])
    state = AppState(cfg)
    outputs: dict[str, str] = {}

    # Demo 1: Learning Curve
    d1_spec = json.loads((ROOT / "examples/demo1_learning_curve/plot_spec.json").read_text(encoding="utf-8"))
    state.plots.create(d1_spec)
    r1 = await state.exports.export(
        {
            "plot_id": "demo1-learning-curve",
            "mode": "reproducible_spec",
            "format": "png",
            "width": 1400,
            "height": 820,
            "scale": 2.0,
            "output_path": "examples/screenshots/demo1_learning_curve.png",
            "overwrite": True,
        }
    )
    outputs["demo1_png"] = str(r1.output_path)

    # Demo 2: IMU Analysis Dashboard
    d2_spec = json.loads((ROOT / "examples/demo2_imu_analysis/dashboard_spec.json").read_text(encoding="utf-8"))
    state.dashboards.create(d2_spec)
    # Simulate user selecting anomaly interval t in [18, 24] and AI annotating
    sel = state.interactions.set_selection(
        "imu-pos-error", {"kind": "time_range", "timestamp_range": [18.0, 24.0], "source": "user"}
    )
    raw_sel = state.interactions.get_selected_data("imu-pos-error", limit=500)
    peak_err = raw_sel["numeric_summary"]["pos_error"]["max"]
    state.interactions.add_annotation(
        "imu-pos-error",
        {
            "kind": "point",
            "x": 24.0,
            "y": peak_err,
            "text": f"AI Analysis: Gyro Z bias (+0.42 rad/s) -> Peak err {peak_err:.2f}m",
            "color": "#38bdf8",
            "author": "agent",
        },
    )
    r2 = await state.exports.export(
        {
            "dashboard_id": "demo2-imu-dashboard",
            "mode": "dashboard_screenshot",
            "format": "png",
            "width": 1500,
            "height": 1000,
            "scale": 2.0,
            "output_path": "examples/screenshots/demo2_imu_dashboard.png",
            "overwrite": True,
        }
    )
    outputs["demo2_png"] = str(r2.output_path)

    # Demo 3: Feature Embedding (PCA, t-SNE, Joint UMAP)
    for key in ("pca", "tsne", "umap"):
        sp = json.loads((ROOT / f"examples/demo3_feature_embedding/plot_spec_{key}.json").read_text(encoding="utf-8"))
        state.plots.create(sp)
        rec = await state.exports.export(
            {
                "plot_id": sp["plot_id"],
                "mode": "reproducible_spec",
                "format": "png",
                "width": 1300,
                "height": 820,
                "scale": 2.0,
                "output_path": f"examples/screenshots/demo3_embedding_{key}.png",
                "overwrite": True,
            }
        )
        outputs[f"demo3_{key}_png"] = str(rec.output_path)

    # Demo 4: DNN Optimization Pareto Front (PNG + SVG)
    d4_spec = json.loads((ROOT / "examples/demo4_dnn_optimization/plot_spec.json").read_text(encoding="utf-8"))
    state.plots.create(d4_spec)
    r4_png = await state.exports.export(
        {
            "plot_id": "demo4-dnn-pareto",
            "mode": "reproducible_spec",
            "format": "png",
            "width": 1400,
            "height": 820,
            "scale": 2.0,
            "output_path": "examples/screenshots/demo4_dnn_pareto.png",
            "overwrite": True,
        }
    )
    r4_svg = await state.exports.export(
        {
            "plot_id": "demo4-dnn-pareto",
            "mode": "reproducible_spec",
            "format": "svg",
            "width": 1400,
            "height": 820,
            "output_path": "examples/screenshots/demo4_dnn_pareto.svg",
            "overwrite": True,
        }
    )
    outputs["demo4_png"] = str(r4_png.output_path)
    outputs["demo4_svg"] = str(r4_svg.output_path)

    state.transforms.shutdown()
    return outputs


if __name__ == "__main__":
    res = asyncio.run(run_all_demos())
    print(json.dumps(res, indent=2))
