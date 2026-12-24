"""Optional lightweight MCP (Model Context Protocol) stdio server for PlotScope.

Exposes all 9 `viz_*` tools over JSON-RPC 2.0 stdio with zero extra dependencies.
Usage:
    python -m plotscope.agents.mcp_server --server http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from plotscope.agents.tools import PlotScopeToolkit


def handle_mcp_request(toolkit: PlotScopeToolkit, msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "plotscope-mcp", "version": "0.2.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": toolkit.tool_schemas()},
        }
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = getattr(toolkit, name, None) if isinstance(name, str) and name.startswith("viz_") else None
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            res = fn(**args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PlotScope MCP stdio server")
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--token", default=None)
    args = parser.parse_args(argv)

    with PlotScopeToolkit(args.server, token=args.token) as tk:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = handle_mcp_request(tk, msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
