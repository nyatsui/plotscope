-- Neovim plugin command definitions for plotscope
if vim.g.loaded_plotscope then
  return
end
vim.g.loaded_plotscope = 1

local viz = require("plotscope")

vim.api.nvim_create_user_command("VizStart", function()
  viz.start()
end, { desc = "Start or connect to PlotScope server" })

vim.api.nvim_create_user_command("VizStop", function()
  viz.stop()
end, { desc = "Stop managed PlotScope server" })

vim.api.nvim_create_user_command("VizStatus", function()
  viz.status()
end, { desc = "Check PlotScope server health" })

vim.api.nvim_create_user_command("VizOpen", function(opts)
  local url = (opts.args and opts.args ~= "") and opts.args or nil
  viz.open_url(url)
end, { nargs = "?", desc = "Open PlotScope in browser (or copy SSH URL)" })

vim.api.nvim_create_user_command("VizFile", function(opts)
  viz.open_file(opts.args)
end, { nargs = "?", complete = "file", desc = "Open file in PlotScope using Auto Mode" })

vim.api.nvim_create_user_command("VizPlot", function(opts)
  local raw = vim.fn.readfile(opts.args)
  local spec = vim.json.decode(table.concat(raw, "\n"))
  viz.plot(spec)
end, { nargs = 1, complete = "file", desc = "Create plot from PlotSpec JSON file" })

vim.api.nvim_create_user_command("VizDashboard", function(opts)
  local raw = vim.fn.readfile(opts.args)
  local spec = vim.json.decode(table.concat(raw, "\n"))
  viz.dashboard(spec)
end, { nargs = 1, complete = "file", desc = "Create dashboard from DashboardSpec JSON file" })

vim.api.nvim_create_user_command("VizList", function()
  viz.list()
end, { desc = "List active plots" })

vim.api.nvim_create_user_command("VizSelection", function(opts)
  viz.get_selection(opts.args, { with_data = false })
end, { nargs = 1, desc = "Get current selection for a plot_id" })

vim.api.nvim_create_user_command("VizExport", function(opts)
  local parts = vim.split(opts.args, "%s+", { trimempty = true })
  viz.export({
    plot_id = parts[1],
    path = parts[2],
    overwrite = true,
  })
end, { nargs = "+", desc = "Export plot_id [output_path]" })
