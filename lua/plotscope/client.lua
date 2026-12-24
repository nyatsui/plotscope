-- Non-blocking HTTP & process helper for plotscope Neovim client.
local M = {}

function M.is_ssh()
  return (vim.env.SSH_CONNECTION and vim.env.SSH_CONNECTION ~= "")
    or (vim.env.SSH_CLIENT and vim.env.SSH_CLIENT ~= "")
    or (vim.env.SSH_TTY and vim.env.SSH_TTY ~= "")
end

function M.read_project_server(cwd)
  local path = (cwd or vim.fn.getcwd()) .. "/.plotscope/server.json"
  if vim.fn.filereadable(path) == 1 then
    local lines = vim.fn.readfile(path)
    local ok, data = pcall(vim.json.decode, table.concat(lines, "\n"))
    if ok and type(data) == "table" and data.url then
      return data
    end
  end
  return nil
end

function M.http_request(opts, cb)
  local method = opts.method or "GET"
  local url = opts.url
  local cmd = { "curl", "-sS", "-X", method, "-w", "\n%{http_code}", "-H", "Content-Type: application/json" }
  if opts.token and opts.token ~= "" then
    table.insert(cmd, "-H")
    table.insert(cmd, "Authorization: Bearer " .. opts.token)
  end
  if opts.body ~= nil then
    table.insert(cmd, "--data-binary")
    table.insert(cmd, vim.json.encode(opts.body))
  end
  table.insert(cmd, url)

  vim.system(cmd, { text = true }, function(res)
    vim.schedule(function()
      if res.code ~= 0 then
        cb("HTTP client failed: " .. (res.stderr or ("exit " .. tostring(res.code))), nil)
        return
      end
      local out = res.stdout or ""
      local body_str, status_str = out:match("^(.*)\n(%d%d%d)%s*$")
      local status = tonumber(status_str) or 0
      local ok, decoded = pcall(vim.json.decode, body_str or "")
      if status < 200 or status >= 300 then
        local msg = ok and decoded and decoded.detail and (decoded.detail.message or vim.inspect(decoded.detail))
          or ("HTTP " .. tostring(status) .. ": " .. (body_str or ""))
        cb(msg, nil)
        return
      end
      if not ok then
        cb("Invalid JSON response", nil)
        return
      end
      cb(nil, decoded)
    end)
  end)
end

function M.copy_to_clipboard(text)
  pcall(vim.fn.setreg, "+", text)
  pcall(vim.fn.setreg, '"', text)
end

return M
