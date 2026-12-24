"""FastAPI application factory wiring all layers, security middleware, and offline UI assets."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from plotscope import __version__
from plotscope.api.router import AppState, build_api_router
from plotscope.config import ServerConfig


def create_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = config or ServerConfig()
    state = AppState(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        import asyncio

        state.ws.bind_loop(asyncio.get_running_loop())
        yield
        state.datasets.watcher.stop_all()
        state.transforms.shutdown()

    app = FastAPI(
        title="PlotScope",
        version=__version__,
        description="Lightweight, local-first interactive visualization server for scientific research.",
        lifespan=lifespan,
    )
    app.state.rviz = state

    # Enforce request body size limit (anti-DoS)
    @app.middleware("http")
    async def limit_request_size(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > cfg.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "detail": {
                        "code": "payload_too_large",
                        "message": f"Request body exceeds limit of {cfg.max_request_bytes} bytes.",
                    }
                },
            )
        body = await request.body()
        if len(body) > cfg.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "detail": {
                        "code": "payload_too_large",
                        "message": f"Request body exceeds limit of {cfg.max_request_bytes} bytes.",
                    }
                },
            )
        return await call_next(request)

    app.include_router(build_api_router(state))

    # Serve frontend locally (zero CDN dependency!)
    frontend_dir = cfg.frontend_dir
    if frontend_dir.exists():
        static_src = frontend_dir / "src"
        vendor_dir = frontend_dir / "vendor"
        if static_src.exists():
            app.mount("/static/src", StaticFiles(directory=str(static_src)), name="static-src")
        if vendor_dir.exists():
            app.mount("/static/vendor", StaticFiles(directory=str(vendor_dir)), name="static-vendor")

        index_html = frontend_dir / "index.html"

        @app.get("/")
        async def serve_index():
            if index_html.exists():
                return FileResponse(str(index_html), media_type="text/html")
            return JSONResponse({"message": "PlotScope API running (frontend index.html missing)."})

    return app
