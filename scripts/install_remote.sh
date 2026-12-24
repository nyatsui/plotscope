#!/usr/bin/env bash
# One-command setup script for plotscope on Linux / macOS.
# Note: frontend/vendor/plotly.min.js is already bundled in this repository,
# so Node.js / npm is NOT required on remote Linux servers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXTRAS="${PLOTSCOPE_EXTRAS:-formats,umap,anchormap,headless}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${REPO_ROOT}"
echo "[plotscope] Setting up in ${REPO_ROOT}"

if command -v uv >/dev/null 2>&1; then
  echo "[plotscope] Creating .venv with uv..."
  uv venv .venv --python "${PYTHON_BIN}"
  uv pip install --python .venv/bin/python -e ".[${EXTRAS}]"
else
  echo "[plotscope] Creating .venv with ${PYTHON_BIN} -m venv..."
  "${PYTHON_BIN}" -m venv .venv
  .venv/bin/pip install --upgrade pip setuptools wheel
  .venv/bin/pip install -e ".[${EXTRAS}]"
fi

if [ ! -f "frontend/vendor/plotly.min.js" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[plotscope] Vendoring local Plotly.js..."
    npm --prefix frontend install
    npm --prefix frontend run vendor
  else
    echo "[warn] frontend/vendor/plotly.min.js missing and npm not found." >&2
  fi
fi

echo ""
echo "[plotscope] Installation complete!"
echo "  Local loopback:  ${REPO_ROOT}/.venv/bin/plotscope serve --root /path/to/data --port 8765"
echo "  Corporate LAN:   ${REPO_ROOT}/scripts/serve_lan.sh --root /path/to/data --port 8765"
echo "  Verify CLI:      ${REPO_ROOT}/.venv/bin/plotscope --help"
