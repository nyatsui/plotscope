"""Tests for SSH local browser bridge security and Neovim remote browser suppression."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = REPO_ROOT / "scripts" / "local_browser_bridge.py"


def _load_bridge():
    spec = importlib.util.spec_from_file_location("local_browser_bridge", BRIDGE_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bridge_url_allowlist_and_security():
    bridge = _load_bridge()

    # Loopback URLs allowed by default
    ok, _ = bridge.is_url_allowed("http://127.0.0.1:8765/#plot=imu-pos-error")
    assert ok is True
    ok, _ = bridge.is_url_allowed("http://localhost:8765/?token=abc#dashboard=d1")
    assert ok is True

    # Non-http(s) schemes and control characters rejected
    ok, reason = bridge.is_url_allowed("file:///etc/passwd")
    assert ok is False and "scheme" in reason.lower()
    ok, _ = bridge.is_url_allowed("javascript:alert(1)")
    assert ok is False
    ok, _ = bridge.is_url_allowed("http://127.0.0.1:8765/\nEvil")
    assert ok is False

    # External / arbitrary hosts rejected unless explicitly allowed
    ok, _ = bridge.is_url_allowed("https://evil.example.com/phish")
    assert ok is False
    ok, _ = bridge.is_url_allowed("http://192.168.1.50:8765/#plot=p1")
    assert ok is False

    # Explicit --allow-host and --allow-private-lan allow LAN server IP
    ok, _ = bridge.is_url_allowed("http://192.168.1.50:8765/#plot=p1", allowed_hosts={"127.0.0.1", "192.168.1.50"})
    assert ok is True
    ok, _ = bridge.is_url_allowed("http://192.168.1.50:8765/#plot=p1", allow_private_lan=True)
    assert ok is True
    ok, _ = bridge.is_url_allowed("http://8.8.8.8:8765/#plot=p1", allow_private_lan=True)
    assert ok is False


def test_nvim_ssh_never_opens_remote_browser_and_supports_local_opener(tmp_path: Path):
    lua_script = tmp_path / "check_ssh_open.lua"
    lua_script.write_text(
        f"""
vim.opt.rtp:prepend({str(REPO_ROOT)!r})
local viz = require("plotscope")
local client = require("plotscope.client")

-- Track any system command or HTTP bridge request
local sys_calls = {{}}
local orig_system = vim.system
vim.system = function(cmd, opts, cb)
  table.insert(sys_calls, cmd)
  if cb then cb({{ code = 0, stdout = "", stderr = "" }}) end
  return {{ wait = function() return {{ code = 0 }} end }}
end

local http_calls = {{}}
client.http_request = function(opts, cb)
  table.insert(http_calls, opts)
  if cb then cb(nil, {{ opened = true }}) end
end

-- 1. Over SSH with default config: MUST NOT invoke remote open/xdg-open
viz.setup({{ open_browser = "auto", local_opener_url = nil, ssh_open_cmd = nil, browser_base_url = nil }})
assert(viz.is_ssh() == true, "Expected SSH session")
viz.open_url("http://127.0.0.1:8765/#plot=p1")
assert(#sys_calls == 0, "Remote browser must NEVER launch over SSH, got: " .. vim.inspect(sys_calls))

-- 2. Over SSH with local_opener_url + browser_base_url: POSTs rewritten URL to bridge, no remote browser
viz.setup({{
  open_browser = "auto",
  local_opener_url = "http://127.0.0.1:18765",
  local_opener_token = "secret-tok",
  browser_base_url = "http://192.168.1.50:8765",
}})
viz.open_url("http://127.0.0.1:8765/#plot=p2")
assert(#sys_calls == 0, "Bridge mode must not launch remote browser")
assert(#http_calls == 1, "Expected 1 HTTP POST to local bridge")
assert(http_calls[1].url == "http://127.0.0.1:18765/open")
assert(http_calls[1].token == "secret-tok")
assert(http_calls[1].body.url == "http://192.168.1.50:8765/#plot=p2")

-- 3. Over SSH with ssh_open_cmd function: calls custom opener with rewritten URL
local custom_urls = {{}}
viz.setup({{
  open_browser = "auto",
  ssh_open_cmd = function(u) table.insert(custom_urls, u) end,
  browser_base_url = "http://127.0.0.1:9765",
}})
viz.open_url("http://127.0.0.1:8765/#plot=p3")
assert(#custom_urls == 1 and custom_urls[1] == "http://127.0.0.1:9765/#plot=p3")
assert(#sys_calls == 0)

-- 4. open_browser = false disables even custom/bridge openers
viz.setup({{ open_browser = false }})
viz.open_url("http://127.0.0.1:8765/#plot=p4")
assert(#custom_urls == 1 and #http_calls == 1 and #sys_calls == 0)

-- 5. lan = true auto-detects server IP from SSH_CONNECTION (field 3) without browser_base_url
viz.config.browser_base_url = nil
viz.config.local_opener_url = nil
viz.config.ssh_open_cmd = nil
viz.config.token = nil
viz.setup({{
  lan = true,
  no_auth = true,
  open_browser = "auto",
}})
assert(viz.detect_ssh_server_ip() == "10.0.0.2")
local lan_u = viz.format_browser_url("http://127.0.0.1:8765/#/plot/p5")
assert(lan_u == "http://10.0.0.2:8765/#/plot/p5", "Unexpected LAN URL: " .. tostring(lan_u))

-- 6. server.json lan_url + token auto-injects ?token=... before hash fragment
vim.fn.mkdir(".plotscope", "p")
vim.fn.writefile({{ '{{"url":"http://127.0.0.1:8765","lan_url":"http://192.168.10.20:8765","token":"tok123","port":8765}}' }}, ".plotscope/server.json")
local tok_u = viz.format_browser_url("http://127.0.0.1:8765/#/plot/p6")
assert(tok_u == "http://192.168.10.20:8765/?token=tok123#/plot/p6", "Unexpected tokenized LAN URL: " .. tostring(tok_u))
assert(viz.resolve_token() == "tok123")

-- Verify M.start passes --host 0.0.0.0 and --allow-unauthenticated when lan=true, no_auth=true, no token
vim.fn.delete(".plotscope/server.json")
client.http_request = function(_, cb)
  if cb then cb("unreachable", nil) end
end
viz.start({{}}, function() end)
vim.wait(200, function() return #sys_calls >= 1 end, 10)
assert(#sys_calls == 1, "Expected 1 start command")
local joined = table.concat(sys_calls[1], " ")
assert(joined:find("--host 0.0.0.0", 1, true), "Expected --host 0.0.0.0 in: " .. joined)
assert(joined:find("--allow-unauthenticated", 1, true), "Expected --allow-unauthenticated in: " .. joined)

vim.system = orig_system
print("SSH_OPEN_OK")
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["SSH_CONNECTION"] = "10.0.0.1 55555 10.0.0.2 22"
    env["XDG_STATE_HOME"] = str(tmp_path / "state")
    env["XDG_DATA_HOME"] = str(tmp_path / "data")
    proc = subprocess.run(
        ["nvim", "--headless", "-u", "NONE", "-i", "NONE", "-c", f"luafile {lua_script}", "+qa"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"nvim failed: stdout={proc.stdout} stderr={proc.stderr}"
    assert "SSH_OPEN_OK" in proc.stdout or "SSH_OPEN_OK" in proc.stderr
