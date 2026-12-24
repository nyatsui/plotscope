"""Layer 9: FastAPI versioned REST API (/api/v1) and WebSocket endpoint."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from plotscope import __version__
from plotscope.api.ws import WebSocketHub
from plotscope.config import ServerConfig
from plotscope.dashboards import DashboardManager
from plotscope.datasets import DatasetManager, TailUpdate
from plotscope.exports import ExportManager, headless_export_available
from plotscope.interactions import InteractionManager
from plotscope.plots import PLOT_TYPES, PlotManager, PlotValidationError, suggest_plots
from plotscope.security import SecurityError, SecurityManager
from plotscope.transforms import TransformManager


class AppState:
    """Container wiring all 8 core layers together cleanly."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.started_at = time.time()
        self.security = SecurityManager(config)
        self.datasets = DatasetManager(self.security)
        self.ws = WebSocketHub()
        self.transforms = TransformManager(
            self.datasets,
            max_workers=config.max_concurrent_transforms,
            on_progress=lambda data: self.ws.broadcast_threadsafe("transform_progress", data),
        )
        self.plots = PlotManager(self.datasets, self.transforms)
        self.dashboards = DashboardManager(self.plots)
        self.interactions = InteractionManager(self.datasets, self.plots, self.dashboards)
        self.exports = ExportManager(
            config, self.security, self.plots, self.dashboards, self.interactions
        )
        self.exports.set_live_capture_requester(self.ws.request_browser_capture)


def _handle_exc(exc: Exception) -> HTTPException:
    if isinstance(exc, SecurityError):
        return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail={"code": "not_found", "message": str(exc).strip("'")})
    if isinstance(exc, PlotValidationError):
        return HTTPException(status_code=422, detail={"code": "plot_validation_error", "errors": exc.errors})
    if isinstance(exc, ValidationError):
        return HTTPException(status_code=422, detail={"code": "schema_validation_error", "errors": exc.errors()})
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail={"code": "bad_request", "message": str(exc)})
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=501, detail={"code": "capability_unavailable", "message": str(exc)})
    return HTTPException(status_code=500, detail={"code": "internal_error", "message": str(exc)})


def build_api_router(state: AppState) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    def require_auth(
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> None:
        try:
            state.security.verify_token(authorization, token)
        except SecurityError as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # Health & Capabilities
    # ------------------------------------------------------------------
    @router.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "uptime_s": round(time.time() - state.started_at, 2),
            "workspace_roots": [str(r) for r in state.config.workspace_roots],
            "auth_required": bool(state.config.token),
            "ws_clients": state.ws.client_count,
            "counts": {
                "datasets": len(state.datasets._datasets),
                "plots": len(state.plots._plots),
                "dashboards": len(state.dashboards._dashboards),
            },
        }

    @router.get("/capabilities", dependencies=[Depends(require_auth)])
    async def capabilities() -> dict[str, Any]:
        headless_ok, headless_info = headless_export_available()
        umap_available = True
        try:
            import umap  # noqa: F401
        except ImportError:
            umap_available = False
        anchormap_available = True
        try:
            import anchormap  # noqa: F401
        except ImportError:
            anchormap_available = False
        return {
            "version": __version__,
            "adapters": state.datasets.registry.list_adapters(),
            "plot_types": list(PLOT_TYPES),
            "transforms": list(TransformManager.SUPPORTED_TRANSFORMS),
            "umap_available": umap_available,
            "anchormap_available": anchormap_available,
            "headless_export": {"available": headless_ok, "detail": headless_info},
            "export_formats": ["png", "svg", "json"],
            "offline_plotly": (state.config.frontend_dir / "vendor" / "plotly.min.js").exists(),
            "security": {
                "loopback_only": state.config.is_loopback,
                "token_auth": bool(state.config.token),
                "max_request_bytes": state.config.max_request_bytes,
                "max_concurrent_transforms": state.config.max_concurrent_transforms,
            },
        }

    @router.get("/workspace/files", dependencies=[Depends(require_auth)])
    async def list_workspace_files(max_files: int = Query(default=200, ge=1, le=2000)) -> dict[str, Any]:
        exts = {".csv", ".tsv", ".tab", ".json", ".jsonl", ".ndjson", ".npy", ".npz", ".parquet", ".pq", ".h5", ".hdf5", ".tum", ".kitti", ".tfevents"}
        found: list[dict[str, Any]] = []
        skip_dirs = {".git", ".venv", "node_modules", "__pycache__", ".plotscope", ".pytest_cache"}
        for root in state.config.workspace_roots:
            for p in sorted(root.rglob("*")):
                if len(found) >= max_files:
                    break
                if any(part in skip_dirs for part in p.parts):
                    continue
                if p.is_file() and (p.suffix.lower() in exts or "events.out.tfevents" in p.name):
                    try:
                        rel = str(p.relative_to(root))
                        found.append({"path": rel, "size_bytes": p.stat().st_size, "ext": p.suffix.lower()})
                    except Exception:
                        continue
        return {"files": found, "roots": [str(r) for r in state.config.workspace_roots]}

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    @router.post("/datasets", dependencies=[Depends(require_auth)])
    async def register_dataset(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            path = payload.get("path")
            if not path:
                raise ValueError("'path' is required.")
            entry = state.datasets.register_file(
                path,
                name=payload.get("name"),
                reload_if_exists=bool(payload.get("reload", False)),
            )
            if payload.get("watch"):
                async def _on_update(upd: TailUpdate) -> None:
                    await state.ws.broadcast(
                        "dataset_updated",
                        {
                            "dataset_id": upd.dataset_id,
                            "new_rows": upd.new_rows,
                            "total_rows": upd.total_rows,
                            "reset": upd.reset,
                            "duplicate_steps_detected": upd.duplicate_steps_detected,
                            "plot_ids": state.plots.plots_using_dataset(upd.dataset_id),
                        },
                    )
                state.datasets.start_watch(
                    entry.dataset_id,
                    _on_update,
                    poll_interval_ms=int(payload.get("poll_interval_ms", 500)),
                )
            return state.datasets.schema(entry.dataset_id)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/datasets", dependencies=[Depends(require_auth)])
    async def list_datasets() -> dict[str, Any]:
        return {"datasets": state.datasets.list_datasets()}

    @router.get("/datasets/{dataset_id}/schema", dependencies=[Depends(require_auth)])
    async def get_dataset_schema(dataset_id: str) -> dict[str, Any]:
        try:
            return state.datasets.schema(dataset_id)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/datasets/{dataset_id}/summary", dependencies=[Depends(require_auth)])
    async def get_dataset_summary(
        dataset_id: str,
        sample_rows: int = Query(default=5, ge=0, le=100),
    ) -> dict[str, Any]:
        try:
            return state.datasets.summary(dataset_id, sample_rows=sample_rows)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/datasets/{dataset_id}/data", dependencies=[Depends(require_auth)])
    async def get_dataset_data(
        dataset_id: str,
        columns: str | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=2000, ge=1, le=50000),
        sample_ids: str | None = Query(default=None),
        x_col: str | None = Query(default=None),
        x_min: float | None = Query(default=None),
        x_max: float | None = Query(default=None),
        downsample: str = Query(default="none"),
        max_points: int = Query(default=4000, ge=50, le=200000),
    ) -> dict[str, Any]:
        try:
            col_list = [c.strip() for c in columns.split(",") if c.strip()] if columns else None
            sid_list = [int(s.strip()) for s in sample_ids.split(",") if s.strip()] if sample_ids else None
            return state.datasets.query_data(
                dataset_id,
                columns=col_list,
                offset=offset,
                limit=limit,
                sample_ids=sid_list,
                x_col=x_col,
                x_min=x_min,
                x_max=x_max,
                downsample=downsample,
                max_points=max_points,
            )
        except Exception as exc:
            raise _handle_exc(exc)

    @router.post("/datasets/{dataset_id}/suggest", dependencies=[Depends(require_auth)])
    async def suggest_for_dataset(dataset_id: str) -> dict[str, Any]:
        try:
            entry = state.datasets.get(dataset_id)
            return suggest_plots(entry)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.post("/datasets/{dataset_id}/watch", dependencies=[Depends(require_auth)])
    async def watch_dataset(dataset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            enabled = bool(payload.get("enabled", True))
            if not enabled:
                return state.datasets.stop_watch(dataset_id)

            async def _on_update(upd: TailUpdate) -> None:
                await state.ws.broadcast(
                    "dataset_updated",
                    {
                        "dataset_id": upd.dataset_id,
                        "new_rows": upd.new_rows,
                        "total_rows": upd.total_rows,
                        "reset": upd.reset,
                        "duplicate_steps_detected": upd.duplicate_steps_detected,
                        "plot_ids": state.plots.plots_using_dataset(upd.dataset_id),
                    },
                )

            return state.datasets.start_watch(
                dataset_id,
                _on_update,
                poll_interval_ms=int(payload.get("poll_interval_ms", 500)),
            )
        except Exception as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------
    @router.post("/transforms", dependencies=[Depends(require_auth)])
    async def run_transform(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            dataset_id = payload.get("dataset_id")
            if not dataset_id and payload.get("source"):
                dataset_id = state.datasets.register_file(payload["source"]).dataset_id
            if not dataset_id:
                raise ValueError("'dataset_id' or 'source' is required.")
            steps = payload.get("steps")
            if isinstance(steps, dict):
                steps = [steps]
            if not steps:
                raise ValueError("'steps' must be a non-empty list of transform definitions.")
            async_mode = bool(payload.get("async_mode", False))
            extra_ids = payload.get("extra_dataset_ids")
            job = state.transforms.run_pipeline(
                dataset_id, steps, async_mode=async_mode, extra_dataset_ids=extra_ids
            )
            if not async_mode:
                await state.ws.broadcast("transform_progress", job.to_dict())
            return job.to_dict()
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/transforms/{job_id}", dependencies=[Depends(require_auth)])
    async def get_transform(job_id: str) -> dict[str, Any]:
        try:
            return state.transforms.get_job(job_id).to_dict()
        except Exception as exc:
            raise _handle_exc(exc)

    @router.post("/transforms/{job_id}/cancel", dependencies=[Depends(require_auth)])
    async def cancel_transform(job_id: str) -> dict[str, Any]:
        try:
            job = state.transforms.cancel_job(job_id)
            await state.ws.broadcast("transform_progress", job.to_dict())
            return job.to_dict()
        except Exception as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    @router.post("/plots", dependencies=[Depends(require_auth)])
    async def create_plot(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = state.plots.create(payload)
            out = rec.to_dict()
            out["url"] = f"{state.config.base_url}/#/plot/{rec.spec.plot_id}"
            await state.ws.broadcast("plot_created", out)
            return out
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/plots", dependencies=[Depends(require_auth)])
    async def list_plots() -> dict[str, Any]:
        return {"plots": state.plots.list_plots()}

    def _plot_source_paths(rec) -> list[dict[str, str]]:
        seen: set[str] = set()
        out_paths: list[dict[str, str]] = []
        dids = list(rec.resolved_datasets.values())
        if rec.active_dataset_id and rec.active_dataset_id not in dids:
            dids.append(rec.active_dataset_id)
        for did in dids:
            if did not in state.datasets._datasets:
                continue
            entry = state.datasets.get(did)
            sp = entry.source_path
            if sp is None and entry.provenance and entry.provenance.get("source_path"):
                sp = Path(entry.provenance["source_path"])
            if sp is None:
                continue
            abs_str = str(sp)
            if abs_str in seen:
                continue
            seen.add(abs_str)
            rel_str = abs_str
            for root in state.config.workspace_roots:
                try:
                    rel_str = str(sp.relative_to(root))
                    break
                except ValueError:
                    continue
            out_paths.append({"relative": rel_str, "absolute": abs_str})
        return out_paths

    @router.get("/plots/{plot_id}", dependencies=[Depends(require_auth)])
    async def get_plot(plot_id: str) -> dict[str, Any]:
        try:
            rec = state.plots.get(plot_id)
            out = rec.to_dict()
            out["source_paths"] = _plot_source_paths(rec)
            out["selection"] = state.interactions.get_selection(plot_id)
            out["viewport"] = state.interactions.get_viewport(plot_id)
            out["annotations"] = state.interactions.list_annotations(plot_id)
            out["url"] = f"{state.config.base_url}/#/plot/{plot_id}"
            return out
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/plots/{plot_id}/render", dependencies=[Depends(require_auth)])
    async def render_plot(
        plot_id: str,
        x_min: float | None = Query(default=None),
        x_max: float | None = Query(default=None),
        max_points: int | None = Query(default=None, ge=50, le=200000),
    ) -> dict[str, Any]:
        try:
            anns = state.interactions.list_annotations(plot_id)
            result = state.plots.render(
                plot_id,
                x_min=x_min,
                x_max=x_max,
                max_points=max_points,
                extra_annotations=anns,
            )
            return result.to_dict()
        except Exception as exc:
            raise _handle_exc(exc)

    @router.patch("/plots/{plot_id}", dependencies=[Depends(require_auth)])
    async def update_plot(plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = state.plots.update(plot_id, payload)
            out = rec.to_dict()
            await state.ws.broadcast("plot_updated", out)
            return out
        except Exception as exc:
            raise _handle_exc(exc)

    @router.delete("/plots/{plot_id}", dependencies=[Depends(require_auth)])
    async def delete_plot(plot_id: str) -> dict[str, Any]:
        try:
            res = state.plots.delete(plot_id)
            await state.ws.broadcast("plot_deleted", res)
            return res
        except Exception as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # Dashboards
    # ------------------------------------------------------------------
    @router.post("/dashboards", dependencies=[Depends(require_auth)])
    async def create_dashboard(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = state.dashboards.create(payload)
            out = rec.to_dict()
            out["url"] = f"{state.config.base_url}/#/dashboard/{rec.spec.dashboard_id}"
            await state.ws.broadcast("dashboard_created", out)
            return out
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/dashboards", dependencies=[Depends(require_auth)])
    async def list_dashboards() -> dict[str, Any]:
        return {"dashboards": state.dashboards.list_dashboards()}

    @router.get("/dashboards/{dashboard_id}", dependencies=[Depends(require_auth)])
    async def get_dashboard(dashboard_id: str) -> dict[str, Any]:
        try:
            rec = state.dashboards.get(dashboard_id)
            out = rec.to_dict()
            out["url"] = f"{state.config.base_url}/#/dashboard/{dashboard_id}"
            return out
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/dashboards/{dashboard_id}/bundle", dependencies=[Depends(require_auth)])
    async def get_dashboard_bundle(dashboard_id: str) -> dict[str, Any]:
        try:
            return state.dashboards.export_bundle(dashboard_id)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.patch("/dashboards/{dashboard_id}", dependencies=[Depends(require_auth)])
    async def update_dashboard(dashboard_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = state.dashboards.update(dashboard_id, payload)
            out = rec.to_dict()
            await state.ws.broadcast("dashboard_updated", out)
            return out
        except Exception as exc:
            raise _handle_exc(exc)

    @router.delete("/dashboards/{dashboard_id}", dependencies=[Depends(require_auth)])
    async def delete_dashboard(dashboard_id: str) -> dict[str, Any]:
        try:
            return state.dashboards.delete(dashboard_id)
        except Exception as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # Interactions: Selection, Drill-down, Viewport, Annotations
    # ------------------------------------------------------------------
    @router.get("/plots/{plot_id}/selection", dependencies=[Depends(require_auth)])
    async def get_selection(plot_id: str) -> dict[str, Any]:
        try:
            return state.interactions.get_selection(plot_id)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.post("/plots/{plot_id}/selection", dependencies=[Depends(require_auth)])
    async def set_selection(plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            res = state.interactions.set_selection(plot_id, payload)
            await state.ws.broadcast("selection_changed", {"plot_id": plot_id, **res})
            return res["selection"]
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/plots/{plot_id}/selected-data", dependencies=[Depends(require_auth)])
    async def get_selected_data(
        plot_id: str,
        limit: int = Query(default=500, ge=1, le=20000),
    ) -> dict[str, Any]:
        try:
            return state.interactions.get_selected_data(plot_id, limit=limit)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/plots/{plot_id}/viewport", dependencies=[Depends(require_auth)])
    async def get_viewport(plot_id: str) -> dict[str, Any]:
        try:
            return state.interactions.get_viewport(plot_id)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.post("/plots/{plot_id}/viewport", dependencies=[Depends(require_auth)])
    async def set_viewport(plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            res = state.interactions.set_viewport(plot_id, payload)
            await state.ws.broadcast("viewport_changed", {"plot_id": plot_id, **res})
            return res["viewport"]
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/plots/{plot_id}/annotations", dependencies=[Depends(require_auth)])
    async def list_annotations(plot_id: str) -> dict[str, Any]:
        try:
            return {"plot_id": plot_id, "annotations": state.interactions.list_annotations(plot_id)}
        except Exception as exc:
            raise _handle_exc(exc)

    @router.post("/plots/{plot_id}/annotations", dependencies=[Depends(require_auth)])
    async def add_annotation(plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            ann = state.interactions.add_annotation(plot_id, payload)
            await state.ws.broadcast("annotation_created", {"plot_id": plot_id, "annotation": ann})
            return ann
        except Exception as exc:
            raise _handle_exc(exc)

    @router.patch("/plots/{plot_id}/annotations/{annotation_id}", dependencies=[Depends(require_auth)])
    async def update_annotation(plot_id: str, annotation_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            ann = state.interactions.update_annotation(plot_id, annotation_id, payload)
            await state.ws.broadcast("annotation_created", {"plot_id": plot_id, "annotation": ann, "updated": True})
            return ann
        except Exception as exc:
            raise _handle_exc(exc)

    @router.delete("/plots/{plot_id}/annotations/{annotation_id}", dependencies=[Depends(require_auth)])
    async def delete_annotation(plot_id: str, annotation_id: str) -> dict[str, Any]:
        try:
            return state.interactions.delete_annotation(plot_id, annotation_id)
        except Exception as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # Exports
    # ------------------------------------------------------------------
    @router.post("/exports", dependencies=[Depends(require_auth)])
    async def create_export(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            include_b64 = bool(payload.get("include_base64", False))
            record = await state.exports.export(payload)
            out = record.to_dict(include_base64=include_b64)
            await state.ws.broadcast("export_completed", record.to_dict(include_base64=False))
            return out
        except Exception as exc:
            await state.ws.broadcast("export_failed", {"error": str(exc), "request": {"plot_id": payload.get("plot_id"), "dashboard_id": payload.get("dashboard_id")}})
            raise _handle_exc(exc)

    @router.get("/exports/{export_id}", dependencies=[Depends(require_auth)])
    async def get_export(export_id: str, include_base64: bool = Query(default=False)) -> dict[str, Any]:
        try:
            return state.exports.get(export_id).to_dict(include_base64=include_base64)
        except Exception as exc:
            raise _handle_exc(exc)

    @router.get("/exports/{export_id}/file", dependencies=[Depends(require_auth)])
    async def download_export(export_id: str) -> Response:
        try:
            rec = state.exports.get(export_id)
            if rec.data_bytes is None:
                raise KeyError(f"Export data missing for '{export_id}'")
            media = {"png": "image/png", "svg": "image/svg+xml", "json": "application/json"}.get(
                rec.format, "application/octet-stream"
            )
            return Response(
                content=rec.data_bytes,
                media_type=media,
                headers={"Content-Disposition": f'attachment; filename="{rec.export_id}.{rec.format}"'},
            )
        except Exception as exc:
            raise _handle_exc(exc)

    # ------------------------------------------------------------------
    # WebSocket
    # ------------------------------------------------------------------
    @router.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        req_host = ws.headers.get("host")
        auth = ws.headers.get("authorization")
        q_token = ws.query_params.get("token")
        try:
            state.security.verify_ws_origin(origin, request_host=req_host)
            state.security.verify_token(auth, q_token)
        except SecurityError as exc:
            await ws.close(code=4403 if exc.status_code == 403 else 4401, reason=exc.message)
            return

        await state.ws.connect(ws)
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                action = msg.get("action")
                if action == "ping":
                    await ws.send_text(json.dumps({"event": "pong", "data": {}}))
                elif action == "viewport_update" and msg.get("plot_id"):
                    try:
                        res = state.interactions.set_viewport(msg["plot_id"], msg.get("viewport") or {})
                        await state.ws.broadcast("viewport_changed", {"plot_id": msg["plot_id"], **res}, exclude=ws)
                    except Exception:
                        pass
                elif action == "cursor_update" and msg.get("plot_id"):
                    try:
                        vp = {
                            "cursor_timestamp": msg.get("timestamp"),
                            "cursor_x": msg.get("x"),
                            "cursor_y": msg.get("y"),
                        }
                        res = state.interactions.set_viewport(msg["plot_id"], vp)
                        await state.ws.broadcast("viewport_changed", {"plot_id": msg["plot_id"], **res}, exclude=ws)
                    except Exception:
                        pass
                elif action == "capture_response" and msg.get("request_id"):
                    state.exports.resolve_live_capture(msg["request_id"], msg)
        except WebSocketDisconnect:
            state.ws.disconnect(ws)
        except Exception:
            state.ws.disconnect(ws)

    return router
