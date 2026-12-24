"""Integration tests for Layer 9 REST API and Layer 10 CLI (--json & SSH awareness)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from plotscope.app import create_app
from plotscope.cli.main import is_ssh_session
from plotscope.config import ServerConfig


def test_full_rest_api_lifecycle(tmp_path: Path):
    csv_f = tmp_path / "exp.csv"
    csv_f.write_text(
        "timestamp [s],x [m],y [m],loss,label\n"
        "0.0,0.0,0.0,1.2,A\n"
        "0.5,1.0,0.5,0.8,A\n"
        "1.0,2.0,1.2,0.5,B\n"
        "1.5,3.0,2.1,0.3,B\n"
    )
    app = create_app(ServerConfig(workspace_roots=[tmp_path]))
    client = TestClient(app)

    assert client.get("/api/v1/health").json()["status"] == "ok"
    caps = client.get("/api/v1/capabilities").json()
    assert "pareto_front" in caps["plot_types"]
    assert "umap" in caps["transforms"]
    assert caps["offline_plotly"] is True

    # Register dataset & query schema/summary/data/suggest
    ds = client.post("/api/v1/datasets", json={"path": "exp.csv"}).json()
    did = ds["dataset_id"]
    assert ds["row_count"] == 4
    summ = client.get(f"/api/v1/datasets/{did}/summary").json()
    assert summ["column_stats"]["loss"]["max"] == 1.2
    assert len(summ["sample_rows"]) == 4

    data = client.get(f"/api/v1/datasets/{did}/data?columns=timestamp,loss&limit=2").json()
    assert data["returned_rows"] == 2
    sug = client.post(f"/api/v1/datasets/{did}/suggest").json()
    assert len(sug["suggestions"]) >= 1

    # Transform endpoint
    tf = client.post(
        "/api/v1/transforms",
        json={"dataset_id": did, "steps": [{"type": "moving_average", "columns": ["loss"], "window": 2}]},
    ).json()
    assert tf["status"] == "completed"
    assert client.get(f"/api/v1/transforms/{tf['job_id']}").json()["derived_dataset_id"] == tf["derived_dataset_id"]

    # Plot CRUD + Render
    plot = client.post(
        "/api/v1/plots",
        json={"plot_id": "p-loss", "dataset_id": did, "type": "line", "x": "timestamp", "y": "loss"},
    ).json()
    assert plot["plot_id"] == "p-loss"
    plot_detail = client.get("/api/v1/plots/p-loss").json()
    assert plot_detail["source_paths"][0]["relative"] == "exp.csv"

    # Correlation Matrix uses category axes (never linear!) and returns 2D z matrix
    corr_p = client.post(
        "/api/v1/plots",
        json={"plot_id": "p-corr", "dataset_id": did, "type": "correlation_matrix"},
    ).json()
    corr_r = client.get(f"/api/v1/plots/{corr_p['plot_id']}/render").json()
    assert corr_r["layout"]["xaxis"]["type"] == "category"
    assert corr_r["layout"]["yaxis"]["type"] == "category"
    assert len(corr_r["traces"][0]["z"]) == 4 and len(corr_r["traces"][0]["z"][0]) == 4
    rendered = client.get("/api/v1/plots/p-loss/render").json()
    assert len(rendered["traces"]) == 1
    assert client.patch("/api/v1/plots/p-loss", json={"title": "Updated Loss"}).json()["spec"]["title"] == "Updated Loss"

    # Dashboard CRUD
    dash = client.post(
        "/api/v1/dashboards",
        json={
            "dashboard_id": "d-main",
            "title": "Main",
            "tabs": [{"tab_id": "t1", "title": "Overview", "items": [{"plot_id": "p-loss", "x": 0, "y": 0, "w": 12, "h": 2}]}],
        },
    ).json()
    assert dash["dashboard_id"] == "d-main"
    assert client.patch("/api/v1/dashboards/d-main", json={"title": "Renamed"}).json()["spec"]["title"] == "Renamed"

    # Selection, Selected Raw Data, Viewport, Annotations
    sel = client.post("/api/v1/plots/p-loss/selection", json={"kind": "time_range", "timestamp_range": [0.4, 1.1]}).json()
    assert sel["count"] == 2
    sdata = client.get("/api/v1/plots/p-loss/selected-data").json()
    assert sdata["count"] == 2
    assert [r["timestamp"] for r in sdata["rows"]] == [0.5, 1.0]

    vp = client.post("/api/v1/plots/p-loss/viewport", json={"x_range": [0.0, 1.0]}).json()
    assert vp["x_range"] == [0.0, 1.0]

    ann = client.post("/api/v1/plots/p-loss/annotations", json={"kind": "point", "x": 1.0, "y": 0.5, "text": "Drop"}).json()
    assert ann["text"] == "Drop"
    assert len(client.get("/api/v1/plots/p-loss/annotations").json()["annotations"]) == 1

    # Export reproducible JSON spec
    exp = client.post("/api/v1/exports", json={"plot_id": "p-loss", "format": "json", "output_path": "p_loss.json"}).json()
    assert exp["format"] == "json"
    assert (tmp_path / "p_loss.json").exists()

    # Delete plot
    assert client.delete("/api/v1/plots/p-loss").json()["deleted"] is True


def test_cli_offline_inspect_suggest_and_ssh_detection(tmp_path: Path, monkeypatch):
    csv_f = tmp_path / "metrics.csv"
    csv_f.write_text("epoch,train_loss,val_loss\n1,1.5,1.6\n2,0.8,0.9\n")

    # Offline inspect & suggest with --json BOTH before and after subcommand
    r_ins = subprocess.run(
        [sys.executable, "-m", "plotscope.cli.main", "--server", "http://127.0.0.1:19999", "--json", "inspect", str(csv_f)],
        capture_output=True, text=True, check=True,
    )
    ins_data = json.loads(r_ins.stdout)
    assert ins_data["schema"]["row_count"] == 2

    r_ins_after = subprocess.run(
        [sys.executable, "-m", "plotscope.cli.main", "inspect", str(csv_f), "--server", "http://127.0.0.1:19999", "--json"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(r_ins_after.stdout)["schema"]["row_count"] == 2

    r_sug = subprocess.run(
        [sys.executable, "-m", "plotscope.cli.main", "suggest", str(csv_f), "--server", "http://127.0.0.1:19999", "--json"],
        capture_output=True, text=True, check=True,
    )
    sug_data = json.loads(r_sug.stdout)
    assert len(sug_data["suggestions"]) >= 1

    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 12345 10.0.0.2 22")
    assert is_ssh_session() is True
