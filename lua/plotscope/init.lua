-- PlotScope Neovim Client (Layer 11)
-- Independent, non-blocking client communicating with plotscope HTTP API.

local client = require("plotscope.client")

local M = {}

M.config = {
  auto_start = true,
  host = "127.0.0.1",
  port = 8765,
  lan = false,             -- Direct LAN IP mode: binds 0.0.0.0 & auto-formats browser URL with remote LAN IP
  no_auth = false,         -- Allow unauthenticated access in LAN mode (clean fixed URL; trusted LAN only)
  token = nil,
  detach_on_exit = true,   -- Keep server and dashboards alive after quitting Neovim
  cli_cmd = nil,           -- Auto-detected: <plugin>/.venv/bin/plotscope -> PATH "plotscope"
  open_browser = "auto",   -- "auto" (local only; never opens remote browser over SSH/headless) | "local" | "never" | false
  browser_base_url = nil,  -- Optional base URL rewrite for browser (e.g. "http://<remote-ip>:8765" or forwarded port)
  local_opener_url = nil,  -- Optional local bridge over SSH RemoteForward (e.g. "http://127.0.0.1:18765" or $PLOTSCOPE_LOCAL_OPENER)
  local_opener_token = nil, -- Optional bearer token for local_opener_url (or $PLOTSCOPE_BRIDGE_TOKEN)
  ssh_open_cmd = nil,      -- Optional command table (e.g. { "lemonade", "open" }) or fun(url: string) for opening locally over SSH
  copy_url_on_ssh = true,
}

M._server_pid = nil

function M.resolve_cli_cmd()
  if M.config.cli_cmd and M.config.cli_cmd ~= "" then
    return M.config.cli_cmd
  end
  -- Resolve <plugin_root>/.venv/bin/plotscope relative to this module (no hardcoded paths)
  local src = debug.getinfo(1, "S").source
  if src and src:sub(1, 1) == "@" then
    local plugin_root = vim.fn.fnamemodify(src:sub(2), ":p:h:h:h")
    local venv_bin = plugin_root .. "/.venv/bin/plotscope"
    if vim.fn.executable(venv_bin) == 1 then
      return venv_bin
    end
  end
  return "plotscope"
end

local function notify(msg, level)
  vim.schedule(function()
    vim.notify("[plotscope] " .. msg, level or vim.log.levels.INFO)
  end)
end

function M.server_url()
  local proj = client.read_project_server(vim.fn.getcwd())
  if proj and proj.url then
    return proj.url
  end
  local host = M.config.host
  if host == "0.0.0.0" or host == "::" then
    host = "127.0.0.1"
  end
  return string.format("http://%s:%d", host, M.config.port)
end

function M.resolve_token()
  if M.config.token and M.config.token ~= "" then
    return M.config.token
  end
  if vim.env.PLOTSCOPE_TOKEN and vim.env.PLOTSCOPE_TOKEN ~= "" then
    return vim.env.PLOTSCOPE_TOKEN
  end
  local proj = client.read_project_server(vim.fn.getcwd())
  if proj and proj.token and proj.token ~= "" then
    return proj.token
  end
  return nil
end

function M.detect_ssh_server_ip()
  local conn = vim.env.SSH_CONNECTION
  if not conn or conn == "" then
    return nil
  end
  -- SSH_CONNECTION="<client_ip> <client_port> <server_ip> <server_port>"
  local _, _, server_ip = conn:match("^(%S+)%s+(%S+)%s+(%S+)")
  if server_ip and server_ip ~= "" and server_ip ~= "127.0.0.1" and server_ip ~= "::1" then
    return server_ip
  end
  return nil
end

function M.is_ssh()
  return client.is_ssh()
end

local function append_token_query(url, token)
  if not token or token == "" or url:find("token=", 1, true) then
    return url
  end
  local before_hash, hash = url:match("^([^#]*)(#.*)$")
  before_hash = before_hash or url
  hash = hash or ""
  local sep = before_hash:find("?", 1, true) and "&" or (before_hash:sub(-1) == "/" and "?" or "/?")
  return before_hash .. sep .. "token=" .. token .. hash
end

function M.format_browser_url(url)
  url = url or M.server_url()
  local proj = client.read_project_server(vim.fn.getcwd())
  local base = M.config.browser_base_url
  if (not base or base == "") and vim.env.PLOTSCOPE_BROWSER_URL and vim.env.PLOTSCOPE_BROWSER_URL ~= "" then
    base = vim.env.PLOTSCOPE_BROWSER_URL
  end
  if (not base or base == "") and proj and type(proj.lan_url) == "string" and proj.lan_url ~= "" then
    base = proj.lan_url
  end
  if (not base or base == "") and (M.config.lan or M.config.host == "0.0.0.0" or M.config.host == "::") then
    local ssh_ip = M.detect_ssh_server_ip()
    if ssh_ip then
      local port = url:match(":(%d+)") or tostring((proj and proj.port) or M.config.port)
      local host_fmt = ssh_ip:find(":", 1, true) and ("[" .. ssh_ip .. "]") or ssh_ip
      base = string.format("http://%s:%s", host_fmt, port)
    end
  end

  local out = url
  if base and base ~= "" then
    base = base:gsub("/+$", "")
    local suffix = url:match("^https?://[^/]+(.*)$") or ""
    out = base .. suffix
  end
  return append_token_query(out, M.resolve_token())
end

local function is_loopback_url(url)
  local host = (url or ""):match("^https?://([^/:]+)")
  return host == "127.0.0.1" or host == "localhost" or host == "[::1]"
end

local function notify_ssh_url(url, extra)
  if M.config.copy_url_on_ssh then
    client.copy_to_clipboard(url)
  end
  local lines = {}
  if is_loopback_url(url) then
    local port = url:match(":(%d+)") or tostring(M.config.port)
    table.insert(lines, extra or "SSH / headless session detected (not opening remote browser).")
    table.insert(lines, "URL" .. (M.config.copy_url_on_ssh and " (copied)" or "") .. ": " .. url)
    table.insert(lines, string.format("Forward: ssh -N -L %s:127.0.0.1:%s <remote-host>", port, port))
  else
    table.insert(lines, extra or "Direct LAN URL (open once in local browser; new plots auto-appear via WebSocket):")
    table.insert(lines, (M.config.copy_url_on_ssh and "[copied] " or "") .. url)
  end
  notify(table.concat(lines, "\n"))
end

function M.open_url(url)
  local target_url = M.format_browser_url(url or M.server_url())
  local mode = M.config.open_browser

  if mode == false or mode == "never" then
    if M.config.copy_url_on_ssh then
      client.copy_to_clipboard(target_url)
    end
    notify("Browser auto-open disabled (open_browser = false). URL: " .. target_url)
    return
  end

  local is_remote = M.is_ssh() or client.is_headless_linux()

  -- 1. Explicit SSH / remote custom opener hook (function or command list)
  if is_remote and M.config.ssh_open_cmd then
    if type(M.config.ssh_open_cmd) == "function" then
      M.config.ssh_open_cmd(target_url)
      notify("Sent to local browser opener: " .. target_url)
      return
    elseif type(M.config.ssh_open_cmd) == "table" and #M.config.ssh_open_cmd > 0 then
      local cmd = vim.deepcopy(M.config.ssh_open_cmd)
      table.insert(cmd, target_url)
      vim.system(cmd, { text = true }, function(res)
        vim.schedule(function()
          if res.code == 0 then
            notify("Opened in local browser: " .. target_url)
          else
            notify_ssh_url(target_url, "Local browser opener failed (not opening remote browser).")
          end
        end)
      end)
      return
    end
  end

  -- 2. Local browser opener bridge over SSH RemoteForward (`scripts/local_browser_bridge.py`)
  local bridge_url = M.config.local_opener_url
  if (not bridge_url or bridge_url == "") and vim.env.PLOTSCOPE_LOCAL_OPENER and vim.env.PLOTSCOPE_LOCAL_OPENER ~= "" then
    bridge_url = vim.env.PLOTSCOPE_LOCAL_OPENER
  end
  if is_remote and bridge_url and bridge_url ~= "" then
    local bridge_token = M.config.local_opener_token
    if (not bridge_token or bridge_token == "") and vim.env.PLOTSCOPE_BRIDGE_TOKEN and vim.env.PLOTSCOPE_BRIDGE_TOKEN ~= "" then
      bridge_token = vim.env.PLOTSCOPE_BRIDGE_TOKEN
    end
    client.http_request({
      method = "POST",
      url = bridge_url:gsub("/+$", "") .. "/open",
      token = bridge_token,
      body = { url = target_url },
    }, function(err, _)
      if err then
        notify_ssh_url(target_url, "Local browser bridge unreachable (" .. bridge_url .. "); not opening remote browser.")
      else
        if M.config.copy_url_on_ssh then
          client.copy_to_clipboard(target_url)
        end
        notify("Opened in local browser: " .. target_url)
      end
    end)
    return
  end

  -- 3. Default on SSH / headless Linux: NEVER launch a remote browser
  if is_remote and mode ~= "local" then
    notify_ssh_url(target_url)
    return
  end

  local opener = vim.fn.has("mac") == 1 and "open" or "xdg-open"
  vim.system({ opener, target_url }, {}, function() end)
  notify("Opened " .. target_url)
end

function M.setup(opts)
  M.config = vim.tbl_deep_extend("force", M.config, opts or {})
  if not M.config.detach_on_exit then
    vim.api.nvim_create_autocmd("VimLeavePre", {
      group = vim.api.nvim_create_augroup("PlotScopeLifecycle", { clear = true }),
      callback = function()
        if M._server_pid then
          pcall(vim.fn.system, { "kill", tostring(M._server_pid) })
        end
      end,
    })
  end
end

function M.status(cb)
  client.http_request({
    method = "GET",
    url = M.server_url() .. "/api/v1/health",
    token = M.resolve_token(),
  }, function(err, data)
    if cb then
      cb(err, data)
    elseif err then
      notify("Server unreachable (" .. M.server_url() .. "): " .. err, vim.log.levels.WARN)
    else
      notify(string.format(
        "OK %s (v%s | datasets=%d plots=%d dashboards=%d)",
        M.server_url(),
        tostring(data.version),
        data.counts and data.counts.datasets or 0,
        data.counts and data.counts.plots or 0,
        data.counts and data.counts.dashboards or 0
      ))
    end
  end)
end

function M.start(opts, cb)
  opts = opts or {}
  local root = opts.root or vim.fn.getcwd()
  local port = opts.port or M.config.port
  local host = opts.host or (M.config.lan and "0.0.0.0" or M.config.host)

  -- Check if a server is already reachable first (reuse existing server!)
  M.status(function(err, health)
    if not err and health and health.status == "ok" then
      notify("Connected to existing server at " .. M.server_url())
      if cb then cb(nil, health) end
      return
    end

    local cmd = {
      M.resolve_cli_cmd(),
      "serve",
      "--root",
      root,
      "--host",
      host,
      "--port",
      tostring(port),
      "--auto-port",
      "--daemon",
      "--json",
    }
    local tok = M.resolve_token()
    if tok then
      table.insert(cmd, "--token")
      table.insert(cmd, tok)
    elseif M.config.no_auth then
      table.insert(cmd, "--allow-unauthenticated")
    end

    vim.system(cmd, { text = true, cwd = root }, function(res)
      vim.schedule(function()
        if res.code ~= 0 then
          local msg = "Failed to start server: " .. (res.stderr or res.stdout or "")
          notify(msg, vim.log.levels.ERROR)
          if cb then cb(msg, nil) end
          return
        end
        local ok, info = pcall(vim.json.decode, res.stdout or "")
        if ok and info then
          M._server_pid = info.pid
          notify("Started server at " .. tostring(info.url) .. " (pid=" .. tostring(info.pid) .. ")")
          if cb then cb(nil, info) end
        else
          notify("Server started")
          if cb then cb(nil, { url = M.server_url() }) end
        end
      end)
    end)
  end)
end

function M.stop(cb)
  local proj = client.read_project_server(vim.fn.getcwd())
  local pid = M._server_pid or (proj and proj.pid)
  if not pid then
    notify("No managed server PID found.", vim.log.levels.WARN)
    if cb then cb("No PID found", nil) end
    return
  end
  vim.system({ "kill", tostring(pid) }, {}, function(res)
    vim.schedule(function()
      M._server_pid = nil
      if res.code == 0 then
        notify("Stopped server pid=" .. tostring(pid))
        if cb then cb(nil, { stopped = true, pid = pid }) end
      else
        notify("Could not stop pid=" .. tostring(pid), vim.log.levels.WARN)
        if cb then cb("kill failed", nil) end
      end
    end)
  end)
end

local function wait_until_ready(attempts_left, fn)
  M.status(function(err, _)
    if not err then
      fn()
      return
    end
    if attempts_left <= 0 then
      notify("Server started but did not become ready in time. Check .plotscope/server.log", vim.log.levels.ERROR)
      return
    end
    vim.defer_fn(function()
      wait_until_ready(attempts_left - 1, fn)
    end, 250)
  end)
end

local function ensure_running(fn)
  M.status(function(err, _)
    if not err then
      fn()
      return
    end
    if M.config.auto_start then
      M.start({}, function(start_err, _)
        if start_err then
          notify("Auto-start failed: " .. start_err, vim.log.levels.ERROR)
          return
        end
        -- Poll /api/v1/health up to 6 seconds so cold-start uvicorn finishes binding
        vim.defer_fn(function()
          wait_until_ready(24, fn)
        end, 250)
      end)
    else
      notify("Server is not running. Run :VizStart first.", vim.log.levels.ERROR)
    end
  end)
end

function M.open_file(path, opts, cb)
  opts = opts or {}
  local target = path and path ~= "" and path or vim.fn.expand("%:p")
  ensure_running(function()
    client.http_request({
      method = "POST",
      url = M.server_url() .. "/api/v1/datasets",
      token = M.resolve_token(),
      body = { path = target, watch = opts.watch or false },
    }, function(err, schema)
      if err then
        notify("open_file failed: " .. err, vim.log.levels.ERROR)
        if cb then cb(err, nil) end
        return
      end
      client.http_request({
        method = "POST",
        url = M.server_url() .. "/api/v1/datasets/" .. schema.dataset_id .. "/suggest",
        token = M.resolve_token(),
        body = {},
      }, function(serr, sug)
        if serr or not sug or not sug.suggestions or #sug.suggestions == 0 then
          notify("Dataset registered: " .. schema.dataset_id)
          if cb then cb(serr, schema) end
          return
        end
        local top = sug.suggestions[1].spec
        M.plot(top, function(perr, plot_res)
          if not perr and plot_res and plot_res.url and not opts.no_open then
            M.open_url(plot_res.url)
          end
          if cb then cb(perr, plot_res) end
        end)
      end)
    end)
  end)
end

function M.plot(spec, cb)
  ensure_running(function()
    client.http_request({
      method = "POST",
      url = M.server_url() .. "/api/v1/plots",
      token = M.resolve_token(),
      body = spec,
    }, function(err, res)
      if err then
        notify("Plot failed: " .. err, vim.log.levels.ERROR)
      else
        notify("Created plot '" .. tostring(res.plot_id) .. "' -> " .. tostring(res.url))
      end
      if cb then cb(err, res) end
    end)
  end)
end

function M.dashboard(spec, cb)
  ensure_running(function()
    client.http_request({
      method = "POST",
      url = M.server_url() .. "/api/v1/dashboards",
      token = M.resolve_token(),
      body = spec,
    }, function(err, res)
      if err then
        notify("Dashboard failed: " .. err, vim.log.levels.ERROR)
      else
        notify("Created dashboard '" .. tostring(res.dashboard_id) .. "' -> " .. tostring(res.url))
      end
      if cb then cb(err, res) end
    end)
  end)
end

function M.list(cb)
  client.http_request({
    method = "GET",
    url = M.server_url() .. "/api/v1/plots",
    token = M.resolve_token(),
  }, function(err, res)
    if cb then
      cb(err, res)
    elseif err then
      notify("List failed: " .. err, vim.log.levels.ERROR)
    else
      local names = {}
      for _, p in ipairs(res.plots or {}) do
        table.insert(names, string.format("%s (%s)", p.plot_id, p.spec.type))
      end
      notify("Plots: " .. (#names > 0 and table.concat(names, ", ") or "(none)"))
    end
  end)
end

function M.get_selection(plot_id, opts, cb)
  if type(opts) == "function" then
    cb = opts
    opts = {}
  end
  opts = opts or {}
  local suffix = opts.with_data and "/selected-data" or "/selection"
  client.http_request({
    method = "GET",
    url = M.server_url() .. "/api/v1/plots/" .. plot_id .. suffix,
    token = M.resolve_token(),
  }, function(err, res)
    if cb then
      cb(err, res)
    elseif err then
      notify("get_selection failed: " .. err, vim.log.levels.ERROR)
    else
      notify("Selection on " .. plot_id .. ": " .. vim.json.encode(res))
    end
  end)
end

function M.export(opts, cb)
  opts = opts or {}
  local body = {
    plot_id = opts.plot_id,
    dashboard_id = opts.dashboard_id,
    mode = opts.mode or (opts.dashboard_id and "dashboard_screenshot" or "reproducible_spec"),
    format = opts.format or "png",
    width = opts.width or 1400,
    height = opts.height or 900,
    scale = opts.scale or 2.0,
    output_path = opts.path or opts.output_path,
    overwrite = opts.overwrite or false,
  }
  client.http_request({
    method = "POST",
    url = M.server_url() .. "/api/v1/exports",
    token = M.resolve_token(),
    body = body,
  }, function(err, res)
    if err then
      notify("Export failed: " .. err, vim.log.levels.ERROR)
    else
      notify("Exported -> " .. tostring(res.output_path or res.export_id))
    end
    if cb then cb(err, res) end
  end)
end

return M
