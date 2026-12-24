"""Tests for WebSocket event streaming across all required lifecycle events."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from plotscope.app import create_app
from plotscope.config import ServerConfig


def test_websocket_events_broadcast(tmp_path: Path):
    (tmp_path / "data.csv").write_text("timestamp,val\n0.0,1.0\n1.0,2.0\n2.0,3.0\n")
    app = create_app(ServerConfig(workspace_roots=[tmp_path]))
    client = TestClient(app)

    with client.websocket_connect("/api/v1/ws", headers={"Origin": "http://127.0.0.1:8765"}) as ws:
        # plot_created
        client.post("/api/v1/plots", json={"plot_id": "w1", "source": "data.csv", "type": "line", "x": "timestamp", "y": "val"})
        ev = ws.receive_json()
        assert ev["event"] == "plot_created" and ev["data"]["plot_id"] == "w1"

        # plot_updated
        client.patch("/api/v1/plots/w1", json={"title": "Renamed"})
        ev = ws.receive_json()
        assert ev["event"] == "plot_updated"

        # selection_changed
        client.post("/api/v1/plots/w1/selection", json={"sample_ids": [0, 1]})
        ev = ws.receive_json()
        assert ev["event"] == "selection_changed" and ev["data"]["selection"]["sample_ids"] == [0, 1]

        # viewport_changed
        client.post("/api/v1/plots/w1/viewport", json={"x_range": [0.0, 1.5]})
        ev = ws.receive_json()
        assert ev["event"] == "viewport_changed"

        # annotation_created
        client.post("/api/v1/plots/w1/annotations", json={"text": "Peak", "x": 1.0, "y": 2.0})
        ev = ws.receive_json()
        assert ev["event"] == "annotation_created"

        # transform_progress (may emit running -> step -> completed)
        ds_id = client.get("/api/v1/datasets").json()["datasets"][0]["dataset_id"]
        client.post("/api/v1/transforms", json={"dataset_id": ds_id, "steps": [{"type": "normalize", "columns": ["val"]}]})
        seen_tf = []
        for _ in range(10):
            ev = ws.receive_json()
            assert ev["event"] == "transform_progress"
            seen_tf.append(ev["data"]["status"])
            if ev["data"]["status"] == "completed":
                break
        assert "completed" in seen_tf

        # export_completed
        client.post("/api/v1/exports", json={"plot_id": "w1", "format": "json"})
        ev = ws.receive_json()
        while ev["event"] == "transform_progress":
            ev = ws.receive_json()
        assert ev["event"] == "export_completed"

        # plot_deleted
        client.delete("/api/v1/plots/w1")
        ev = ws.receive_json()
        assert ev["event"] == "plot_deleted"
