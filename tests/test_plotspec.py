"""Unit tests for Layer 4 PlotSpec & DashboardSpec validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from plotscope.config import ServerConfig
from plotscope.dashboards import DashboardManager
from plotscope.datasets import DatasetManager
from plotscope.plots import PlotManager, PlotSpec, PlotValidationError
from plotscope.security import SecurityError, SecurityManager
from plotscope.transforms import TransformManager


def _setup(tmp_path: Path):
    cfg = ServerConfig(workspace_roots=[tmp_path])
    sec = SecurityManager(cfg)
    dm = DatasetManager(sec)
    tm = TransformManager(dm)
    pm = PlotManager(dm, tm)
    dbm = DashboardManager(pm)
    (tmp_path / "train.csv").write_text("epoch,train_loss,val_loss\n1,1.0,1.2\n2,0.5,0.6\n")
    (tmp_path / "other.csv").write_text("epoch,train_loss\n1,0.9\n2,0.4\n")
    return dm, pm, dbm


def test_plotspec_valid_shorthands_and_multi_dataset(tmp_path: Path):
    _, pm, _ = _setup(tmp_path)
    rec = pm.create(
        {
            "schema_version": 1,
            "source": "train.csv",
            "type": "line",
            "title": "Training Curve",
            "x": "epoch",
            "y": ["train_loss", "val_loss"],
            "y_scale": "log",
        }
    )
    assert rec.spec.axis_scale.y == "log"
    res = pm.render(rec.spec.plot_id)
    assert len(res.traces) == 2
    assert res.layout["yaxis"]["type"] == "log"

    # Multi-dataset series on one chart
    multi = pm.create(
        {
            "type": "line",
            "title": "Compare Two Runs",
            "series": [
                {"name": "Run A", "source": "train.csv", "x": "epoch", "y": "train_loss"},
                {"name": "Run B", "source": "other.csv", "x": "epoch", "y": "train_loss"},
            ],
        }
    )
    res_m = pm.render(multi.spec.plot_id)
    assert [t["name"] for t in res_m.traces] == ["Run A", "Run B"]


def test_plotspec_validation_errors(tmp_path: Path):
    _, pm, _ = _setup(tmp_path)

    # Invalid column name
    with pytest.raises(PlotValidationError, match="nonexistent_col"):
        pm.create({"source": "train.csv", "type": "line", "x": "epoch", "y": "nonexistent_col"})

    # Invalid plot type
    with pytest.raises(ValidationError):
        PlotSpec.model_validate({"source": "train.csv", "type": "invalid_chart_type"})

    # Missing source/dataset/series
    with pytest.raises(ValidationError):
        PlotSpec.model_validate({"type": "line", "x": "epoch", "y": "train_loss"})

    # Unsafe backend_options
    with pytest.raises(SecurityError, match="Disallowed"):
        PlotSpec.model_validate(
            {
                "source": "train.csv",
                "type": "line",
                "backend_options": {"layout": {"onclick": "alert(1)"}},
            }
        )
    with pytest.raises(SecurityError, match="Disallowed"):
        PlotSpec.model_validate(
            {
                "source": "train.csv",
                "type": "line",
                "backend_options": {"layout": {"title": "<script>alert(1)</script>"}},
            }
        )


def test_dashboard_bundle_roundtrip(tmp_path: Path):
    _, pm, dbm = _setup(tmp_path)
    p = pm.create({"plot_id": "p1", "source": "train.csv", "type": "line", "x": "epoch", "y": "train_loss"})
    db = dbm.create(
        {
            "dashboard_id": "d1",
            "title": "My Dash",
            "tabs": [{"tab_id": "t1", "title": "Tab 1", "items": [{"plot_id": "p1", "x": 0, "y": 0, "w": 12, "h": 2}]}],
        }
    )
    bundle = dbm.export_bundle("d1")
    assert bundle["dashboard_id"] == "d1"
    assert len(bundle["plots"]) == 1
    assert bundle["plots"][0]["plot_id"] == "p1"


def test_scatter_distinct_colors_for_many_classes_and_rich_hover(tmp_path: Path):
    _, pm, _ = _setup(tmp_path)
    # 30 distinct classes + metadata name column
    lines = ["x,y,digit,sample_name"]
    for i in range(60):
        lines.append(f"{i * 0.1:.2f},{(i % 7) * 0.3:.2f},{i % 30},img_{i:04d}.png")
    (tmp_path / "many_classes.csv").write_text("\n".join(lines) + "\n")

    rec = pm.create(
        {
            "plot_id": "p-many",
            "source": "many_classes.csv",
            "type": "scatter",
            "x": "x",
            "y": "y",
            "color": "digit",
        }
    )
    rendered = pm.render(rec.spec.plot_id)
    assert len(rendered.traces) == 30
    # Naturally sorted integer classes 0..29
    assert [t["name"] for t in rendered.traces[:5]] == ["0", "1", "2", "3", "4"]
    # All 30 class colors must be strictly unique (zero collisions!)
    colors = [t["marker"]["color"] for t in rendered.traces]
    assert len(set(colors)) == 30
    # Marker symbols diversify once >12 classes
    symbols = {t["marker"]["symbol"] for t in rendered.traces}
    assert len(symbols) >= 2
    # Rich hovertext identifies Sample ID and metadata filename
    ht0 = rendered.traces[0]["hovertext"][0]
    assert "Sample #0" in ht0
    assert "img_0000.png" in ht0
    assert "digit: 0" in ht0
