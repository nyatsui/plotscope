"""Standalone integration adapter example for `coagent`.

This adapter lives completely inside `plotscope/examples/` and requires ZERO
modifications to the existing `coagent` repository. It wraps PlotScopeToolkit
into tool callables + schemas that can be registered into any coagent tool registry.
"""

from __future__ import annotations

from typing import Any, Callable

from plotscope.agents.tools import PlotScopeToolkit


def build_coagent_tools(
    server_url: str = "http://127.0.0.1:8765",
    token: str | None = None,
) -> list[dict[str, Any]]:
    """Return a list of `{name, description, parameters, handler}` descriptors for coagent."""
    tk = PlotScopeToolkit(server_url, token=token)
    tools: list[dict[str, Any]] = []
    for schema in tk.tool_schemas():
        name = schema["name"]
        handler: Callable[..., dict[str, Any]] = getattr(tk, name)
        tools.append(
            {
                "name": name,
                "description": schema["description"],
                "parameters": schema["inputSchema"],
                "handler": handler,
            }
        )
    return tools


if __name__ == "__main__":
    # Demonstration of the human-in-the-loop workflow (without requiring an LLM)
    tools = {t["name"]: t["handler"] for t in build_coagent_tools()}
    print("Registered coagent plotscope tools:", sorted(tools.keys()))
