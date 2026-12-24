-- Standalone integration adapter example for `luafx`.
-- Lives strictly inside `plotscope/examples/` with ZERO changes to `luafx`.
-- Exposes async-friendly tool functions wrapping the `plotscope` CLI (--json) or HTTP API.

local M = {}

M.server_url = "http://127.0.0.1:8765"
M.cli_cmd = "plotscope"

local function run_cli_json(args, cb)
  local cmd = { M.cli_cmd, "--server", M.server_url, "--json" }
  for _, a in ipairs(args) do
    table.insert(cmd, a)
  end
  if vim and vim.system then
    vim.system(cmd, { text = true }, function(res)
      if res.code ~= 0 then
        cb(res.stderr or ("exit " .. tostring(res.code)), nil)
        return
      end
      local ok, data = pcall(vim.json.decode, res.stdout or "")
      cb(ok and nil or "invalid json", ok and data or nil)
    end)
  else
    -- Standard Lua fallback (io.popen) for non-Neovim luafx hosts
    local quoted = {}
    for _, part in ipairs(cmd) do
      table.insert(quoted, string.format("%q", part))
    end
    local h = io.popen(table.concat(quoted, " "))
    local out = h and h:read("*a") or ""
    if h then h:close() end
    cb(nil, out)
  end
end

function M.setup(opts)
  opts = opts or {}
  if opts.server_url then M.server_url = opts.server_url end
  if opts.cli_cmd then M.cli_cmd = opts.cli_cmd end
end

function M.viz_inspect(path, cb)
  run_cli_json({ "inspect", path }, cb)
end

function M.viz_suggest(path, cb)
  run_cli_json({ "suggest", path }, cb)
end

function M.viz_list(cb)
  run_cli_json({ "list" }, cb)
end

function M.viz_get_selection(plot_id, with_data, cb)
  local args = { "selection", "--plot-id", plot_id }
  if with_data then table.insert(args, "--with-data") end
  run_cli_json(args, cb)
end

function M.viz_annotate(plot_id, text, x, y, cb)
  local args = { "annotate", "--plot-id", plot_id, "--text", text }
  if x then
    table.insert(args, "--x")
    table.insert(args, tostring(x))
  end
  if y then
    table.insert(args, "--y")
    table.insert(args, tostring(y))
  end
  run_cli_json(args, cb)
end

function M.viz_export(plot_id, output_path, cb)
  run_cli_json({ "export", "--plot-id", plot_id, "--output", output_path, "--overwrite" }, cb)
end

return M
