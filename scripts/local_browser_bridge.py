#!/usr/bin/env python3
"""Lightweight loopback-only local browser opener bridge for SSH sessions.

Run this on your LOCAL machine (macOS / Linux / Windows; Python 3 stdlib only,
zero external dependencies), and forward its port from your remote host with
SSH RemoteForward:

    # Local machine:
    python3 scripts/local_browser_bridge.py --port 18765

    # SSH connection (~/.ssh/config):
    Host my-remote
      LocalForward  8765  127.0.0.1:8765
      RemoteForward 18765 127.0.0.1:18765

    # Remote Neovim (plotscope.setup):
    require("plotscope").setup({
      local_opener_url = "http://127.0.0.1:18765",
    })
    # Or set env var on remote: export PLOTSCOPE_LOCAL_OPENER=http://127.0.0.1:18765
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import secrets
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import urlparse

DEFAULT_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_url_allowed(
    url: str,
    *,
    allowed_hosts: set[str] | None = None,
    allow_private_lan: bool = False,
) -> tuple[bool, str]:
    """Validate that `url` is a safe http(s) URL targeting an allowed host."""
    if not isinstance(url, str) or not url.strip():
        return False, "Empty URL"
    if len(url) > 4096:
        return False, "URL too long"
    if any(ord(ch) < 32 for ch in url):
        return False, "URL contains control characters"

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"Disallowed URL scheme: {parsed.scheme!r} (only http/https allowed)"
    host = (parsed.hostname or "").lower()
    if not host:
        return False, "URL missing hostname"

    hosts = {h.lower() for h in (allowed_hosts or DEFAULT_ALLOWED_HOSTS)}
    if host in hosts:
        return True, "ok"

    if allow_private_lan:
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local:
                return True, "ok"
        except ValueError:
            pass

    return False, f"Disallowed target host: {host!r} (pass --allow-host {host} or --allow-private-lan)"


def make_handler(
    *,
    allowed_hosts: set[str],
    allow_private_lan: bool,
    token: str | None,
    opener: Callable[[str], bool] = webbrowser.open,
):
    class BridgeHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not token:
                return True
            hdr = self.headers.get("Authorization", "")
            expected = f"Bearer {token}"
            return secrets.compare_digest(hdr, expected)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "service": "plotscope-local-bridge"})
                return
            self._send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/open":
                self._send_json(404, {"detail": "Not found"})
                return
            if not self._check_auth():
                self._send_json(401, {"detail": "Unauthorized"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"detail": "Invalid Content-Length"})
                return
            if length <= 0 or length > 16384:
                self._send_json(400, {"detail": "Invalid request body size"})
                return

            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(400, {"detail": "Invalid JSON body"})
                return

            url = body.get("url") if isinstance(body, dict) else None
            ok, reason = is_url_allowed(
                url or "",
                allowed_hosts=allowed_hosts,
                allow_private_lan=allow_private_lan,
            )
            if not ok:
                self._send_json(403, {"detail": reason})
                return

            opened = bool(opener(url))
            self._send_json(200, {"opened": opened, "url": url})

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[plotscope-bridge] {fmt % args}\n")

    return BridgeHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Loopback-only local browser opener bridge for PlotScope over SSH.")
    parser.add_argument("--port", type=int, default=18765, help="Loopback port to listen on (default: 18765)")
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        help="Additional target hostname/IP allowed in opened URLs (repeatable, e.g. LAN server IP)",
    )
    parser.add_argument(
        "--allow-private-lan",
        action="store_true",
        help="Allow opening URLs pointing to RFC1918/private LAN IP addresses",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("PLOTSCOPE_BRIDGE_TOKEN"),
        help="Optional bearer token (or set PLOTSCOPE_BRIDGE_TOKEN)",
    )
    args = parser.parse_args(argv)

    allowed = set(DEFAULT_ALLOWED_HOSTS) | set(args.allow_host or [])
    handler = make_handler(
        allowed_hosts=allowed,
        allow_private_lan=args.allow_private_lan,
        token=args.token,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"[plotscope-bridge] Listening on http://127.0.0.1:{args.port} (allowed hosts: {sorted(allowed)})", flush=True)
    print(f"[plotscope-bridge] Add to ~/.ssh/config: RemoteForward {args.port} 127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[plotscope-bridge] Stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
