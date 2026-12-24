"""Security test suite: workspace sandboxing, symlinks, auth, WS origin, size limits, overwrite protection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from plotscope.app import create_app
from plotscope.config import ServerConfig


def test_path_traversal_and_symlink_escape_blocked(tmp_path: Path):
    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    secret = outside / "secret.csv"
    secret.write_text("a,b\n1,2\n")
    (ws / "legit.csv").write_text("a,b\n3,4\n")
    # Symlink pointing outside workspace
    escape_link = ws / "escape.csv"
    escape_link.symlink_to(secret)

    app = create_app(ServerConfig(workspace_roots=[ws]))
    client = TestClient(app)

    # Legitimate file works
    assert client.post("/api/v1/datasets", json={"path": "legit.csv"}).status_code == 200
    # Path traversal blocked
    assert client.post("/api/v1/datasets", json={"path": "../outside/secret.csv"}).status_code == 403
    # Absolute outside path blocked
    assert client.post("/api/v1/datasets", json={"path": str(secret)}).status_code == 403
    # Symlink escape blocked
    assert client.post("/api/v1/datasets", json={"path": "escape.csv"}).status_code == 403


def test_bearer_token_and_ws_origin_enforcement(tmp_path: Path):
    (tmp_path / "d.csv").write_text("x,y\n1,2\n")
    app = create_app(ServerConfig(workspace_roots=[tmp_path], token="supersecret"))
    client = TestClient(app)

    # Health stays reachable, protected endpoints require token
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/datasets").status_code == 401
    assert client.get("/api/v1/datasets", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/v1/datasets", headers={"Authorization": "Bearer supersecret"}).status_code == 200

    # WebSocket rejects evil origin
    with pytest.raises(Exception):
        with client.websocket_connect("/api/v1/ws?token=supersecret", headers={"Origin": "https://evil.example.com"}):
            pass

    # WebSocket rejects missing/bad token
    with pytest.raises(Exception):
        with client.websocket_connect("/api/v1/ws?token=wrong", headers={"Origin": "http://127.0.0.1:8765"}):
            pass

    # WebSocket succeeds with valid localhost origin + token
    with client.websocket_connect("/api/v1/ws?token=supersecret", headers={"Origin": "http://127.0.0.1:8765"}) as ws:
        ws.send_json({"action": "ping"})
        assert ws.receive_json()["event"] == "pong"


def test_request_size_limit_overwrite_guard_and_pickle_block(tmp_path: Path):
    (tmp_path / "d.csv").write_text("x,y\n1,2\n2,4\n")
    existing = tmp_path / "existing.json"
    existing.write_text("do not overwrite")
    evil_npy = tmp_path / "evil.npy"
    np.save(evil_npy, np.array([{"x": 1}], dtype=object), allow_pickle=True)

    app = create_app(ServerConfig(workspace_roots=[tmp_path], max_request_bytes=4096))
    client = TestClient(app)

    # Oversized payload rejected with 413
    r_big = client.post("/api/v1/plots", content="x" * 6000, headers={"Content-Type": "application/json"})
    assert r_big.status_code == 413

    # Malicious pickled NPY blocked
    r_pkl = client.post("/api/v1/datasets", json={"path": "evil.npy"})
    assert r_pkl.status_code == 400

    # Export refuses to overwrite existing file unless overwrite=true
    p = client.post("/api/v1/plots", json={"plot_id": "p1", "source": "d.csv", "type": "line", "x": "x", "y": "y"}).json()
    r_no_ow = client.post("/api/v1/exports", json={"plot_id": p["plot_id"], "format": "json", "output_path": "existing.json"})
    assert r_no_ow.status_code == 409
    assert existing.read_text() == "do not overwrite"

    # Export outside workspace blocked
    r_out = client.post("/api/v1/exports", json={"plot_id": p["plot_id"], "format": "json", "output_path": "../escape.json"})
    assert r_out.status_code == 403


def test_lan_host_bind_allows_same_origin_ws_and_blocks_cross_site(tmp_path: Path):
    app = create_app(ServerConfig(workspace_roots=[tmp_path], host="0.0.0.0", port=8765, token="lan-tok"))
    client = TestClient(app)

    # Same-origin LAN IP access (Origin matches Host header) succeeds
    with client.websocket_connect(
        "/api/v1/ws?token=lan-tok",
        headers={"Host": "192.168.10.42:8765", "Origin": "http://192.168.10.42:8765"},
    ) as ws:
        ws.send_json({"action": "ping"})
        assert ws.receive_json()["event"] == "pong"

    # Cross-site Origin targeting the LAN server is still rejected
    with pytest.raises(Exception):
        with client.websocket_connect(
            "/api/v1/ws?token=lan-tok",
            headers={"Host": "192.168.10.42:8765", "Origin": "https://evil.example.com"},
        ):
            pass
