"""Layer 10: Standalone CLI (`plotscope`) with human-readable & `--json` output and SSH support."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Any

import httpx


def is_ssh_session() -> bool:
    return bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_CLIENT") or os.environ.get("SSH_TTY"))


def _detect_lan_ip() -> str:
    """Best-effort local LAN IP detection (no packets sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip:
                return str(ip)
    except OSError:
        pass
    return "<remote-ip>"


def find_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def discover_server_url(explicit: str | None = None, root: Path | None = None) -> tuple[str, str | None]:
    if explicit:
        return explicit.rstrip("/"), os.environ.get("PLOTSCOPE_TOKEN")
    env_url = os.environ.get("PLOTSCOPE_URL")
    if env_url:
        return env_url.rstrip("/"), os.environ.get("PLOTSCOPE_TOKEN")
    base = root or Path.cwd()
    state_file = base / ".plotscope" / "server.json"
    if state_file.exists():
        try:
            info = json.loads(state_file.read_text(encoding="utf-8"))
            url = info.get("url")
            if url:
                return str(url).rstrip("/"), os.environ.get("PLOTSCOPE_TOKEN") or info.get("token")
        except Exception:
            pass
    return "http://127.0.0.1:8765", os.environ.get("PLOTSCOPE_TOKEN")


def _client(server_url: str, token: str | None) -> httpx.Client:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(base_url=server_url, headers=headers, timeout=120.0)


def _emit(data: Any, *, as_json: bool, human_fn=None) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    elif human_fn:
        human_fn(data)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _handle_open_url(url: str, *, no_browser: bool, as_json: bool) -> dict[str, Any]:
    ssh = is_ssh_session()
    port = 8765
    try:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if parsed.port:
            port = parsed.port
    except Exception:
        pass
    ssh_cmd = f"ssh -N -L {port}:127.0.0.1:{port} <remote-host>"
    opened = False
    if not no_browser and not ssh:
        try:
            opened = bool(webbrowser.open(url))
        except Exception:
            opened = False
    info = {
        "url": url,
        "ssh_session": ssh,
        "browser_opened": opened,
        "ssh_forward_hint": ssh_cmd if ssh else None,
    }
    if not as_json:
        if ssh:
            print(f"[SSH session detected — not launching remote browser]")
            print(f"Forward port from local machine:  {ssh_cmd}")
            print(f"Open locally in browser:          {url}")
        else:
            print(f"URL: {url}")
    return info


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from plotscope.app import create_app
    from plotscope.config import ServerConfig

    roots = [Path(r).resolve() for r in (args.root or ["."])]
    host = args.host
    port = find_free_port(host, args.port) if args.auto_port else args.port
    token = args.token or os.environ.get("PLOTSCOPE_TOKEN")

    if host not in ("127.0.0.1", "localhost", "::1") and not token and not args.allow_unauthenticated:
        import secrets

        token = secrets.token_urlsafe(24)
        print(
            f"[security] Non-loopback bind ({host}) detected — generated access token: {token}",
            file=sys.stderr,
        )

    cfg = ServerConfig(
        workspace_roots=roots,
        host=host,
        port=port,
        token=token,
        max_concurrent_transforms=args.max_transforms,
        allow_external_origins=list(args.allow_origin or []),
    )
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    lan_url: str | None = None
    if not cfg.is_loopback:
        display_host = host if host not in ("0.0.0.0", "::") else _detect_lan_ip()
        if display_host and display_host != "<remote-ip>":
            lan_url = f"http://{display_host}:{port}"
    server_info: dict[str, Any] = {
        "pid": os.getpid(),
        "host": host,
        "port": port,
        "url": cfg.base_url,
        "lan_url": lan_url,
        "workspace_roots": [str(r) for r in roots],
        "auth_required": bool(token),
    }
    if token:
        server_info["token"] = token
    state_file = cfg.state_dir / "server.json"
    state_file.write_text(json.dumps(server_info, indent=2), encoding="utf-8")
    if token:
        try:
            os.chmod(state_file, 0o600)
        except OSError:
            pass

    if args.daemon:
        cmd = [
            sys.executable,
            "-m",
            "plotscope.cli.main",
            "serve",
            "--host",
            host,
            "--port",
            str(port),
            "--max-transforms",
            str(args.max_transforms),
        ]
        for r in roots:
            cmd.extend(["--root", str(r)])
        if token:
            cmd.extend(["--token", token])
        if args.allow_unauthenticated:
            cmd.append("--allow-unauthenticated")
        for orig in (args.allow_origin or []):
            cmd.extend(["--allow-origin", orig])
        log_path = cfg.state_dir / "server.log"
        with log_path.open("a", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=lf,
                stderr=lf,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        server_info["pid"] = proc.pid
        state_file.write_text(json.dumps(server_info, indent=2), encoding="utf-8")
        _emit(server_info, as_json=args.json, human_fn=lambda d: print(f"Started plotscope daemon (pid={d['pid']}) at {d['url']}"))
        return 0

    if not args.json:
        print(f"PlotScope server listening on {cfg.base_url} (bind={host}:{port}, roots: {', '.join(str(r) for r in roots)})")
        if not cfg.is_loopback:
            display_host = host if host not in ("0.0.0.0", "::") else _detect_lan_ip()
            qs = f"/?token={token}" if token else "/"
            print(f"Network browser URL: http://{display_host}:{port}{qs}")
        elif is_ssh_session():
            print(f"SSH port forward: ssh -N -L {port}:127.0.0.1:{port} <remote-host>")

    app = create_app(cfg)
    try:
        uvicorn.run(app, host=host, port=port, log_level=args.log_level)
    finally:
        try:
            if state_file.exists():
                cur = json.loads(state_file.read_text(encoding="utf-8"))
                if cur.get("pid") == os.getpid():
                    state_file.unlink(missing_ok=True)
        except Exception:
            pass
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    try:
        with _client(url, tok) as c:
            r = c.get("/api/v1/health")
            r.raise_for_status()
            data = r.json()
            data["url"] = url
            _emit(
                data,
                as_json=args.json,
                human_fn=lambda d: print(
                    f"Status: {d['status']} | URL: {d['url']} | v{d['version']} | "
                    f"datasets={d['counts']['datasets']} plots={d['counts']['plots']} dashboards={d['counts']['dashboards']}"
                ),
            )
            return 0
    except Exception as exc:
        out = {"status": "unreachable", "url": url, "error": str(exc)}
        _emit(out, as_json=args.json, human_fn=lambda d: print(f"Server unreachable at {url}: {exc}"))
        return 1


def _inspect_local(path: str) -> dict[str, Any]:
    from plotscope.config import ServerConfig
    from plotscope.datasets import DatasetManager
    from plotscope.security import SecurityManager

    p = Path(path).resolve()
    cfg = ServerConfig(workspace_roots=[p.parent, Path.cwd().resolve()])
    dm = DatasetManager(SecurityManager(cfg))
    entry = dm.register_file(p)
    return {"schema": dm.schema(entry.dataset_id), "summary": dm.summary(entry.dataset_id)}


def cmd_inspect(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    try:
        with _client(url, tok) as c:
            reg = c.post("/api/v1/datasets", json={"path": args.path})
            reg.raise_for_status()
            schema = reg.json()
            summ = c.get(f"/api/v1/datasets/{schema['dataset_id']}/summary").json()
            out = {"schema": schema, "summary": summ}
    except httpx.ConnectError:
        out = _inspect_local(args.path)

    def _human(d: dict[str, Any]) -> None:
        s = d["schema"]
        print(f"Dataset: {s['name']} ({s['format']}, {s['row_count']} rows, id={s['dataset_id']})")
        print(f"  Numeric:     {', '.join(s['numeric_columns']) or '-'}")
        print(f"  Categorical: {', '.join(s['categorical_columns']) or '-'}")
        if s.get("array_columns"):
            print(f"  Arrays:      {s['array_columns']}")
        if s.get("timestamp_col"):
            print(f"  Timestamp:   {s['timestamp_col']}")
        if s.get("units"):
            print(f"  Units:       {s['units']}")

    _emit(out, as_json=args.json, human_fn=_human)
    return 0


def cmd_suggest(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    try:
        with _client(url, tok) as c:
            reg = c.post("/api/v1/datasets", json={"path": args.path})
            reg.raise_for_status()
            did = reg.json()["dataset_id"]
            res = c.post(f"/api/v1/datasets/{did}/suggest")
            res.raise_for_status()
            out = res.json()
    except httpx.ConnectError:
        from plotscope.config import ServerConfig
        from plotscope.datasets import DatasetManager
        from plotscope.plots import suggest_plots
        from plotscope.security import SecurityManager

        p = Path(args.path).resolve()
        cfg = ServerConfig(workspace_roots=[p.parent, Path.cwd().resolve()])
        dm = DatasetManager(SecurityManager(cfg))
        entry = dm.register_file(p)
        out = suggest_plots(entry)

    def _human(d: dict[str, Any]) -> None:
        print(f"Plot suggestions for {d['name']}:")
        for s in d["suggestions"]:
            print(f"  #{s['rank']} [{s['plot_type']}] (conf={s['confidence']}) {s['title']}")
            print(f"       Reason: {s['reason']}")

    _emit(out, as_json=args.json, human_fn=_human)
    return 0


def cmd_open(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    with _client(url, tok) as c:
        reg = c.post("/api/v1/datasets", json={"path": args.path, "watch": bool(args.watch)})
        reg.raise_for_status()
        schema = reg.json()
        did = schema["dataset_id"]
        sug = c.post(f"/api/v1/datasets/{did}/suggest").json()
        spec = sug["suggestions"][0]["spec"] if sug.get("suggestions") else {"dataset_id": did, "type": "table"}
        if args.plot_type:
            spec["type"] = args.plot_type
        if args.plot_id:
            spec["plot_id"] = args.plot_id
        created = c.post("/api/v1/plots", json=spec)
        created.raise_for_status()
        plot_data = created.json()
    open_info = _handle_open_url(plot_data["url"], no_browser=args.no_browser, as_json=args.json)
    out = {"dataset_id": did, "plot_id": plot_data["plot_id"], **open_info}
    if args.json:
        print(json.dumps(out, indent=2))
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    with _client(url, tok) as c:
        r = c.post("/api/v1/plots", json=spec)
        r.raise_for_status()
        out = r.json()
    _emit(out, as_json=args.json, human_fn=lambda d: print(f"Created plot '{d['plot_id']}' -> {d['url']}"))
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    with _client(url, tok) as c:
        r = c.post("/api/v1/dashboards", json=spec)
        r.raise_for_status()
        out = r.json()
    _emit(out, as_json=args.json, human_fn=lambda d: print(f"Created dashboard '{d['dashboard_id']}' -> {d['url']}"))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    with _client(url, tok) as c:
        out: dict[str, Any] = {}
        if args.kind in ("all", "datasets"):
            out["datasets"] = c.get("/api/v1/datasets").json()["datasets"]
        if args.kind in ("all", "plots"):
            out["plots"] = c.get("/api/v1/plots").json()["plots"]
        if args.kind in ("all", "dashboards"):
            out["dashboards"] = c.get("/api/v1/dashboards").json()["dashboards"]
    _emit(out, as_json=args.json)
    return 0


def cmd_selection(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    with _client(url, tok) as c:
        if args.with_data:
            r = c.get(f"/api/v1/plots/{args.plot_id}/selected-data", params={"limit": args.limit})
        else:
            r = c.get(f"/api/v1/plots/{args.plot_id}/selection")
        r.raise_for_status()
        out = r.json()
    _emit(out, as_json=args.json)
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    payload = {
        "kind": args.kind,
        "text": args.text,
        "x": args.x,
        "y": args.y,
        "x0": args.x0,
        "x1": args.x1,
        "color": args.color,
        "author": args.author,
    }
    with _client(url, tok) as c:
        r = c.post(f"/api/v1/plots/{args.plot_id}/annotations", json=payload)
        r.raise_for_status()
        out = r.json()
    _emit(out, as_json=args.json, human_fn=lambda d: print(f"Added annotation '{d['annotation_id']}' on '{args.plot_id}'"))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    url, tok = discover_server_url(args.server)
    tok = args.token or tok
    payload: dict[str, Any] = {
        "mode": args.mode,
        "format": args.format,
        "plot_id": args.plot_id,
        "dashboard_id": args.dashboard_id,
        "width": args.width,
        "height": args.height,
        "scale": args.scale,
        "background": args.background,
        "font_size": args.font_size,
        "output_path": args.output,
        "overwrite": bool(args.overwrite),
    }
    with _client(url, tok) as c:
        r = c.post("/api/v1/exports", json=payload)
        r.raise_for_status()
        out = r.json()
    _emit(out, as_json=args.json, human_fn=lambda d: print(f"Exported {d['format'].upper()} -> {d.get('output_path') or d['export_id']} ({d['size_bytes']} bytes)"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Allow --server, --token, and --json both BEFORE and AFTER any subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--server", default=argparse.SUPPRESS, help="Server base URL (default: auto-discover or http://127.0.0.1:8765)")
    common.add_argument("--token", default=argparse.SUPPRESS, help="Bearer token if server auth is enabled")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit machine-readable JSON output")

    p = argparse.ArgumentParser(prog="plotscope", description="Lightweight interactive research visualization CLI")
    p.add_argument("--server", default=None, help="Server base URL (default: auto-discover or http://127.0.0.1:8765)")
    p.add_argument("--token", default=None, help="Bearer token if server auth is enabled")
    p.add_argument("--json", action="store_true", default=False, help="Emit machine-readable JSON output")

    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("serve", parents=[common], help="Start the visualization server")
    sp.add_argument("--root", action="append", help="Workspace root directory (repeatable; default: cwd)")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--auto-port", action="store_true", help="Automatically select a free port if busy")
    sp.add_argument("--daemon", action="store_true", help="Start detached background server")
    sp.add_argument("--max-transforms", type=int, default=2)
    sp.add_argument("--allow-unauthenticated", action="store_true")
    sp.add_argument("--allow-origin", action="append", help="Additional allowed WebSocket Origin (repeatable)")
    sp.add_argument("--log-level", default="info")
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("status", parents=[common], help="Check server health")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("inspect", parents=[common], help="Inspect dataset schema and statistical summary")
    sp.add_argument("path")
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("suggest", parents=[common], help="Get Auto Mode plot suggestions for a dataset")
    sp.add_argument("path")
    sp.set_defaults(func=cmd_suggest)

    sp = sub.add_parser("open", parents=[common], help="Register dataset, create suggested plot, and open/print URL")
    sp.add_argument("path")
    sp.add_argument("--plot-type", default=None)
    sp.add_argument("--plot-id", default=None)
    sp.add_argument("--watch", action="store_true", help="Watch CSV/JSONL for live updates")
    sp.add_argument("--no-browser", action="store_true")
    sp.set_defaults(func=cmd_open)

    sp = sub.add_parser("plot", parents=[common], help="Create a plot from a PlotSpec JSON file")
    sp.add_argument("--spec", required=True)
    sp.set_defaults(func=cmd_plot)

    sp = sub.add_parser("dashboard", parents=[common], help="Create a dashboard from a DashboardSpec JSON file")
    sp.add_argument("--spec", required=True)
    sp.set_defaults(func=cmd_dashboard)

    sp = sub.add_parser("list", parents=[common], help="List datasets, plots, and dashboards")
    sp.add_argument("--kind", choices=["all", "datasets", "plots", "dashboards"], default="all")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("selection", parents=[common], help="Fetch current selection (and optionally original raw rows)")
    sp.add_argument("--plot-id", required=True)
    sp.add_argument("--with-data", action="store_true")
    sp.add_argument("--limit", type=int, default=200)
    sp.set_defaults(func=cmd_selection)

    sp = sub.add_parser("annotate", parents=[common], help="Add an annotation to a plot")
    sp.add_argument("--plot-id", required=True)
    sp.add_argument("--text", required=True)
    sp.add_argument("--kind", choices=["point", "text", "vline", "hline", "region"], default="point")
    sp.add_argument("--x", type=float, default=None)
    sp.add_argument("--y", type=float, default=None)
    sp.add_argument("--x0", type=float, default=None)
    sp.add_argument("--x1", type=float, default=None)
    sp.add_argument("--color", default="#f59e0b")
    sp.add_argument("--author", default="cli")
    sp.set_defaults(func=cmd_annotate)

    sp = sub.add_parser("export", parents=[common], help="Export plot or dashboard to PNG, SVG, or JSON")
    sp.add_argument("--plot-id", default=None)
    sp.add_argument("--dashboard-id", default=None)
    sp.add_argument("--mode", choices=["reproducible_spec", "live_view", "dashboard_screenshot"], default="reproducible_spec")
    sp.add_argument("--format", choices=["png", "svg", "json"], default="png")
    sp.add_argument("--width", type=int, default=1400)
    sp.add_argument("--height", type=int, default=900)
    sp.add_argument("--scale", type=float, default=2.0)
    sp.add_argument("--background", default=None)
    sp.add_argument("--font-size", type=int, default=None)
    sp.add_argument("--output", "-o", default=None)
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(func=cmd_export)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except httpx.HTTPStatusError as exc:
        err = {"error": f"HTTP {exc.response.status_code}", "detail": exc.response.text}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error: {err['error']} — {err['detail']}", file=sys.stderr)
        return 1
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
