#!/usr/bin/env bash
# Launch plotscope bound to 0.0.0.0 for direct browser access over an internal LAN.
#
# Usage:
#   ./scripts/serve_lan.sh --root /path/to/data [--port 8765] [--token SECRET] [--no-auth] [--daemon]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RVIZ="${REPO_ROOT}/.venv/bin/plotscope"

if [ ! -x "${RVIZ}" ]; then
  echo "Error: ${RVIZ} not found. Run ./scripts/install_remote.sh first." >&2
  exit 1
fi

ARGS=("serve" "--host" "0.0.0.0")
HAS_ROOT=0
HAS_PORT=0

while [ $# -gt 0 ]; do
  case "$1" in
    --root)
      HAS_ROOT=1
      ARGS+=("--root" "$2")
      shift 2
      ;;
    --port)
      HAS_PORT=1
      ARGS+=("--port" "$2")
      shift 2
      ;;
    --token)
      ARGS+=("--token" "$2")
      shift 2
      ;;
    --no-auth|--allow-unauthenticated)
      ARGS+=("--allow-unauthenticated")
      shift
      ;;
    --daemon)
      ARGS+=("--daemon")
      shift
      ;;
    --auto-port)
      ARGS+=("--auto-port")
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [ "${HAS_ROOT}" -eq 0 ]; then
  ARGS+=("--root" "$(pwd)")
fi
if [ "${HAS_PORT}" -eq 0 ]; then
  ARGS+=("--port" "8765")
fi

exec "${RVIZ}" "${ARGS[@]}"
