"""Tests for Layer 12 AI Agent Toolkit, Human-AI workflow, coagent adapter, and MCP stdio handler."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from plotscope.agents import PlotScopeToolkit, handle_mcp_request
from plotscope.app import create_app
from plotscope.config import ServerConfig


def test_human_ai_collaborative_imu_workflow_and_mcp(tmp_path: Path):
    csv_f = tmp_path / "imu_err.csv"
    csv_f.write_text(
        "timestamp,pos_error,gyro_z\n"
        "0.0,0.05,0.01\n"
        "1.0,0.08,0.02\n"
        "2.0,1.45,0.52\n"
        "3.0,2.10,0.55\n"
        "4.0,0.30,0.03\n"
    )
    app = create_app(ServerConfig(workspace_roots=[tmp_path]))
    tc = TestClient(app)
    tk = PlotScopeToolkit(client=tc)

    # 1. AI inspects file (compact schema + summary, not raw file dump)
    insp = tk.viz_inspect("imu_err.csv")
    assert insp["schema"]["row_count"] == 5

    # 2. AI gets suggestions & creates plot
    sug = tk.viz_suggest(insp["dataset_id"])
    assert len(sug["suggestions"]) >= 1
    created = tk.viz_create(
        {"plot_id": "imu-error", "dataset_id": insp["dataset_id"], "type": "synced_timeseries", "x": "timestamp", "y": "pos_error"}
    )
    assert created["plot_id"] == "imu-error"
    assert len(tk.viz_list("plots")["plots"]) == 1

    # 3. Human selects anomaly region [1.8, 3.2] in browser
    tc.post("/api/v1/plots/imu-error/selection", json={"kind": "time_range", "timestamp_range": [1.8, 3.2]})

    # 4. AI fetches selection + raw selected rows for root-cause analysis
    sel = tk.viz_get_selection("imu-error")
    assert sel["count"] == 2
    raw = tk.viz_get_selected_data("imu-error")
    assert raw["count"] == 2
    assert raw["numeric_summary"]["gyro_z"]["mean"] > 0.5

    # 5. AI creates follow-up diagnostic plot & annotates original plot
    tk.viz_create(
        {"plot_id": "gyro-diag", "dataset_id": insp["dataset_id"], "type": "line", "x": "timestamp", "y": "gyro_z", "title": "Gyro Z Diagnostic"}
    )
    ann = tk.viz_annotate("imu-error", text="Gyro Z bias spike (>0.5 rad/s)", kind="region", x0=2.0, x1=3.0)
    assert ann["author"] == "agent"

    # 6. Update & Export reproducible JSON
    tk.viz_update("imu-error", {"title": "IMU Error (Annotated)"})
    exp = tk.viz_export(plot_id="imu-error", format="json", output_path="imu_repro.json")
    assert exp["format"] == "json" and (tmp_path / "imu_repro.json").exists()

    # 7. MCP JSON-RPC protocol verification
    init_resp = handle_mcp_request(tk, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "plotscope-mcp"
    list_resp = handle_mcp_request(tk, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "viz_inspect", "viz_suggest", "viz_create", "viz_update", "viz_list",
        "viz_get_selection", "viz_get_selected_data", "viz_annotate", "viz_export",
    }.issubset(tool_names)
    call_resp = handle_mcp_request(
        tk,
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "viz_list", "arguments": {"kind": "plots"}}},
    )
    assert call_resp["result"]["isError"] is False
