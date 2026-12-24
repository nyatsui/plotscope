"""Layer 12: AI Agent Integration Toolkit (viz_inspect .. viz_export).

Communicates strictly through the public HTTP API so agents remain fully decoupled
from the visualization server internals.
"""

from __future__ import annotations

from typing import Any

import httpx


class PlotScopeToolkit:
    """High-level tool suite for AI agents (works over HTTP or an in-process ASGI app)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        *,
        token: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            self._client = httpx.Client(base_url=self.base_url, headers=headers, timeout=120.0)
            self._owns_client = True

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> PlotScopeToolkit:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _req(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        r = self._client.request(method, f"/api/v1{path}", **kwargs)
        r.raise_for_status()
        return r.json()

    # ------------------------------------------------------------------
    # Standard Agent Tools
    # ------------------------------------------------------------------
    def viz_inspect(self, path: str, *, sample_rows: int = 5, watch: bool = False) -> dict[str, Any]:
        """Register a workspace file and return its schema, stats, and head sample rows."""
        schema = self._req("POST", "/datasets", json={"path": path, "watch": watch})
        summary = self._req(
            "GET",
            f"/datasets/{schema['dataset_id']}/summary",
            params={"sample_rows": sample_rows},
        )
        return {"dataset_id": schema["dataset_id"], "schema": schema, "summary": summary}

    def viz_suggest(self, path_or_dataset_id: str) -> dict[str, Any]:
        """Obtain Auto Mode plot candidates with reasoning for a file or dataset_id."""
        try:
            return self._req("POST", f"/datasets/{path_or_dataset_id}/suggest", json={})
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                schema = self._req("POST", "/datasets", json={"path": path_or_dataset_id})
                return self._req("POST", f"/datasets/{schema['dataset_id']}/suggest", json={})
            raise

    def viz_create(self, spec: dict[str, Any], *, kind: str = "plot") -> dict[str, Any]:
        """Create a plot (`kind='plot'`) or dashboard (`kind='dashboard'`) from a declarative spec."""
        endpoint = "/dashboards" if kind == "dashboard" else "/plots"
        return self._req("POST", endpoint, json=spec)

    def viz_update(self, plot_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """Update an existing plot's PlotSpec."""
        return self._req("PATCH", f"/plots/{plot_id}", json=patch)

    def viz_list(self, kind: str = "all") -> dict[str, Any]:
        """List active plots, datasets, and/or dashboards."""
        out: dict[str, Any] = {}
        if kind in ("all", "datasets"):
            out["datasets"] = self._req("GET", "/datasets")["datasets"]
        if kind in ("all", "plots"):
            out["plots"] = self._req("GET", "/plots")["plots"]
        if kind in ("all", "dashboards"):
            out["dashboards"] = self._req("GET", "/dashboards")["dashboards"]
        return out

    def viz_get_selection(self, plot_id: str) -> dict[str, Any]:
        """Fetch the user's current selection (sample IDs, time range, box/lasso) on a plot."""
        return self._req("GET", f"/plots/{plot_id}/selection")

    def viz_get_selected_data(self, plot_id: str, *, limit: int = 200) -> dict[str, Any]:
        """Drill down into original raw dataset rows and statistics for selected points."""
        return self._req("GET", f"/plots/{plot_id}/selected-data", params={"limit": limit})

    def viz_annotate(
        self,
        plot_id: str,
        *,
        text: str,
        kind: str = "point",
        x: float | str | None = None,
        y: float | str | None = None,
        x0: float | str | None = None,
        x1: float | str | None = None,
        color: str = "#f59e0b",
        author: str = "agent",
    ) -> dict[str, Any]:
        """Attach an insight, marker, line, or shaded interval annotation to a plot."""
        return self._req(
            "POST",
            f"/plots/{plot_id}/annotations",
            json={
                "kind": kind,
                "text": text,
                "x": x,
                "y": y,
                "x0": x0,
                "x1": x1,
                "color": color,
                "author": author,
            },
        )

    def viz_export(
        self,
        *,
        plot_id: str | None = None,
        dashboard_id: str | None = None,
        output_path: str | None = None,
        format: str = "png",
        mode: str | None = None,
        width: int = 1400,
        height: int = 900,
        scale: float = 2.0,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Export a plot or dashboard image (or reproducible JSON spec)."""
        resolved_mode = mode or ("dashboard_screenshot" if dashboard_id and not plot_id else "reproducible_spec")
        return self._req(
            "POST",
            "/exports",
            json={
                "plot_id": plot_id,
                "dashboard_id": dashboard_id,
                "output_path": output_path,
                "format": format,
                "mode": resolved_mode,
                "width": width,
                "height": height,
                "scale": scale,
                "overwrite": overwrite,
            },
        )

    @staticmethod
    def tool_schemas() -> list[dict[str, Any]]:
        """JSON Schema tool definitions usable by LLM function calling, coagent, or MCP."""
        return [
            {
                "name": "viz_inspect",
                "description": "Inspect a workspace data file and return schema, statistical summary, and sample rows without loading the full dataset into context.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {"type": "string"},
                        "sample_rows": {"type": "integer", "default": 5},
                        "watch": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "viz_suggest",
                "description": "Get Auto Mode plot suggestions with confidence scores and heuristic reasons.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path_or_dataset_id"],
                    "properties": {"path_or_dataset_id": {"type": "string"}},
                },
            },
            {
                "name": "viz_create",
                "description": "Create a plot or dashboard from a declarative PlotSpec or DashboardSpec JSON.",
                "inputSchema": {
                    "type": "object",
                    "required": ["spec"],
                    "properties": {
                        "spec": {"type": "object"},
                        "kind": {"type": "string", "enum": ["plot", "dashboard"], "default": "plot"},
                    },
                },
            },
            {
                "name": "viz_update",
                "description": "Patch an existing plot's PlotSpec (axes, scale, filters, title, style).",
                "inputSchema": {
                    "type": "object",
                    "required": ["plot_id", "patch"],
                    "properties": {"plot_id": {"type": "string"}, "patch": {"type": "object"}},
                },
            },
            {
                "name": "viz_list",
                "description": "List active datasets, plots, and dashboards on the visualization server.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"kind": {"type": "string", "enum": ["all", "datasets", "plots", "dashboards"], "default": "all"}},
                },
            },
            {
                "name": "viz_get_selection",
                "description": "Read the user's current selection (sample IDs, time interval, box/lasso) from a plot.",
                "inputSchema": {
                    "type": "object",
                    "required": ["plot_id"],
                    "properties": {"plot_id": {"type": "string"}},
                },
            },
            {
                "name": "viz_get_selected_data",
                "description": "Fetch original raw dataset rows and numeric statistics for the user's selection (including back-mapping through PCA/t-SNE/UMAP).",
                "inputSchema": {
                    "type": "object",
                    "required": ["plot_id"],
                    "properties": {
                        "plot_id": {"type": "string"},
                        "limit": {"type": "integer", "default": 200},
                    },
                },
            },
            {
                "name": "viz_annotate",
                "description": "Add a point, text, vertical/horizontal line, or shaded interval annotation to a plot.",
                "inputSchema": {
                    "type": "object",
                    "required": ["plot_id", "text"],
                    "properties": {
                        "plot_id": {"type": "string"},
                        "text": {"type": "string"},
                        "kind": {"type": "string", "enum": ["point", "text", "vline", "hline", "region"], "default": "point"},
                        "x": {"type": ["number", "string", "null"]},
                        "y": {"type": ["number", "string", "null"]},
                        "x0": {"type": ["number", "string", "null"]},
                        "x1": {"type": ["number", "string", "null"]},
                        "color": {"type": "string", "default": "#f59e0b"},
                    },
                },
            },
            {
                "name": "viz_export",
                "description": "Export a plot or dashboard to PNG, SVG, or reproducible JSON spec.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "plot_id": {"type": ["string", "null"]},
                        "dashboard_id": {"type": ["string", "null"]},
                        "output_path": {"type": ["string", "null"]},
                        "format": {"type": "string", "enum": ["png", "svg", "json"], "default": "png"},
                        "width": {"type": "integer", "default": 1400},
                        "height": {"type": "integer", "default": 900},
                        "overwrite": {"type": "boolean", "default": False},
                    },
                },
            },
        ]
