"""Tests for Layer 11 Neovim Lua plugin using real headless Neovim (`nvim --headless`)."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from plotscope.app import create_app
from plotscope.config import ServerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(shutil.which("nvim") is None, reason="Neovim binary not installed")
def test_nvim_plugin_commands_ssh_and_live_api(tmp_path: Path):
    (tmp_path / "loss.csv").write_text("epoch,train_loss\n1,1.2\n2,0.6\n")
    port = _free_port()
    app = create_app(ServerConfig(workspace_roots=[tmp_path], port=port))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    time.sleep(0.4)

    lua_script = tmp_path / "check_plugin.lua"
    lua_script.write_text(
        f"""
vim.opt.runtimepath:prepend("{REPO_ROOT}")
vim.cmd("runtime plugin/plotscope.lua")
local viz = require("plotscope")
viz.setup({{ auto_start = false, host = "127.0.0.1", port = {port}, detach_on_exit = true }})

-- 1. Verify all 10 user commands exist
local expected = {{
  "VizStart", "VizStop", "VizStatus", "VizOpen", "VizFile",
  "VizPlot", "VizDashboard", "VizList", "VizSelection", "VizExport"
}}
local cmds = vim.api.nvim_get_commands({{}})
for _, name in ipairs(expected) do
  assert(cmds[name] ~= nil, "Missing Neovim command: " .. name)
end

-- 2. Verify SSH detection & automatic plugin-relative CLI resolution (no hardcoded path)
assert(viz.is_ssh() == true, "Expected SSH_CONNECTION to be detected")
local resolved_cli = viz.resolve_cli_cmd()
assert(resolved_cli:match("plotscope$"), "Expected resolved CLI ending with plotscope, got: " .. tostring(resolved_cli))

-- 3. Verify non-blocking HTTP plot creation & selection query against live server
local done = false
local plot_id = nil
viz.plot({{
  plot_id = "nvim-test-plot",
  source = "loss.csv",
  type = "line",
  x = "epoch",
  y = "train_loss",
}}, function(err, res)
  assert(err == nil, "Plot failed: " .. tostring(err))
  plot_id = res.plot_id
  viz.get_selection(plot_id, function(serr, sres)
    assert(serr == nil, "Selection failed: " .. tostring(serr))
    assert(sres.plot_id == "nvim-test-plot")
    done = true
  end)
end)

local ok = vim.wait(5000, function() return done end, 50)
assert(ok, "Timed out waiting for async Neovim HTTP callbacks")
assert(plot_id == "nvim-test-plot")
print("NVIM_PLUGIN_OK")
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["SSH_CONNECTION"] = "10.0.0.1 55555 10.0.0.2 22"
    env["XDG_STATE_HOME"] = str(tmp_path / "nvim_state")
    env["XDG_DATA_HOME"] = str(tmp_path / "nvim_data")
    try:
        proc = subprocess.run(
            ["nvim", "--headless", "-u", "NONE", "-i", "NONE", "-c", f"luafile {lua_script}", "+qa"],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"nvim failed: stdout={proc.stdout} stderr={proc.stderr}"
        assert "NVIM_PLUGIN_OK" in proc.stdout or "NVIM_PLUGIN_OK" in proc.stderr
    finally:
        server.should_exit = True
        t.join(timeout=3)
