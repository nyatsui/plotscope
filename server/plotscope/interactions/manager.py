"""Layer 7: Interaction Manager — selections, viewports, annotations, sync & raw drill-down."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from plotscope.dashboards.manager import DashboardManager
from plotscope.datasets.manager import DatasetManager
from plotscope.plots.manager import PlotManager


@dataclass
class SelectionState:
    plot_id: str
    kind: str = "none"  # none | points | box | lasso | time_range | x_range
    sample_ids: list[int] = field(default_factory=list)
    x_range: list[float] | None = None
    y_range: list[float] | None = None
    timestamp_range: list[float] | None = None
    timestamps: list[float] = field(default_factory=list)
    lasso_polygon: list[list[float]] | None = None
    source: str = "user"
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plot_id": self.plot_id,
            "kind": self.kind,
            "sample_ids": self.sample_ids,
            "count": len(self.sample_ids),
            "x_range": self.x_range,
            "y_range": self.y_range,
            "timestamp_range": self.timestamp_range,
            "timestamps": self.timestamps,
            "lasso_polygon": self.lasso_polygon,
            "source": self.source,
            "updated_at": self.updated_at,
        }


@dataclass
class ViewportState:
    plot_id: str
    x_range: list[float] | None = None
    y_range: list[float] | None = None
    z_range: list[float] | None = None
    camera: dict[str, Any] | None = None
    cursor_timestamp: float | None = None
    cursor_x: float | None = None
    cursor_y: float | None = None
    hidden_traces: list[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plot_id": self.plot_id,
            "x_range": self.x_range,
            "y_range": self.y_range,
            "z_range": self.z_range,
            "camera": self.camera,
            "cursor_timestamp": self.cursor_timestamp,
            "cursor_x": self.cursor_x,
            "cursor_y": self.cursor_y,
            "hidden_traces": self.hidden_traces,
            "updated_at": self.updated_at,
        }


class InteractionManager:
    def __init__(
        self,
        dataset_manager: DatasetManager,
        plot_manager: PlotManager,
        dashboard_manager: DashboardManager,
    ) -> None:
        self.dataset_manager = dataset_manager
        self.plot_manager = plot_manager
        self.dashboard_manager = dashboard_manager
        self._selections: dict[str, SelectionState] = {}
        self._viewports: dict[str, ViewportState] = {}
        self._annotations: dict[str, list[dict[str, Any]]] = {}

    def get_selection(self, plot_id: str) -> dict[str, Any]:
        self.plot_manager.get(plot_id)
        sel = self._selections.get(plot_id) or SelectionState(plot_id=plot_id)
        return sel.to_dict()

    def set_selection(self, plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        rec = self.plot_manager.get(plot_id)
        sample_ids = [int(x) for x in (payload.get("sample_ids") or [])]
        x_range = payload.get("x_range")
        y_range = payload.get("y_range")
        ts_range = payload.get("timestamp_range")
        timestamps = [float(t) for t in (payload.get("timestamps") or [])]
        kind = payload.get("kind") or (
            "time_range" if ts_range else ("lasso" if payload.get("lasso_polygon") else ("box" if x_range else ("points" if sample_ids else "none")))
        )

        # If x_range or timestamp_range was selected without explicit sample_ids, resolve matching sample_ids from raw dataset
        ds_id = rec.active_dataset_id or rec.spec.dataset_id
        if ds_id and ds_id in self.dataset_manager._datasets:
            c = self.dataset_manager.get(ds_id).content
            ts_col = rec.spec.timestamp_col or c.timestamp_col
            if not sample_ids and (ts_range or x_range):
                target_col = ts_col if (ts_range and ts_col and ts_col in c.columns) else (rec.spec.x if rec.spec.x in c.columns else ts_col)
                rng = ts_range or x_range
                if target_col and target_col in c.columns and rng and len(rng) == 2:
                    arr = np.asarray(c.columns[target_col], dtype=np.float64)
                    lo, hi = min(float(rng[0]), float(rng[1])), max(float(rng[0]), float(rng[1]))
                    mask = np.isfinite(arr) & (arr >= lo) & (arr <= hi)
                    if y_range and len(y_range) == 2 and isinstance(rec.spec.y, str) and rec.spec.y in c.columns:
                        yarr = np.asarray(c.columns[rec.spec.y], dtype=np.float64)
                        ylo, yhi = min(float(y_range[0]), float(y_range[1])), max(float(y_range[0]), float(y_range[1]))
                        mask &= np.isfinite(yarr) & (yarr >= ylo) & (yarr <= yhi)
                    sample_ids = [int(s) for s in c.sample_ids[mask]]

            # Compute timestamp_range from selected sample_ids for cross-plot timestamp sync
            if not ts_range and sample_ids and ts_col and ts_col in c.columns:
                id_to_pos = {int(s): i for i, s in enumerate(c.sample_ids)}
                ts_vals = [
                    float(c.columns[ts_col][id_to_pos[sid]])
                    for sid in sample_ids
                    if sid in id_to_pos and np.isfinite(float(c.columns[ts_col][id_to_pos[sid]]))
                ]
                if ts_vals:
                    ts_range = [min(ts_vals), max(ts_vals)]
                    if not timestamps:
                        timestamps = ts_vals[:50]

        sel = SelectionState(
            plot_id=plot_id,
            kind=kind,
            sample_ids=sample_ids,
            x_range=x_range,
            y_range=y_range,
            timestamp_range=ts_range,
            timestamps=timestamps,
            lasso_polygon=payload.get("lasso_polygon"),
            source=payload.get("source", "user"),
        )
        self._selections[plot_id] = sel

        # Determine sync targets across dashboards & plot-level sync_group
        sync_targets = self._resolve_sync_targets(plot_id, mode="selection")
        return {
            "selection": sel.to_dict(),
            "sync_group": rec.spec.interaction.sync_group,
            "sync_targets": sync_targets,
        }

    def get_selected_data(self, plot_id: str, *, limit: int = 500) -> dict[str, Any]:
        """Return original raw dataset rows for the current selection (follows transform provenance!)."""
        rec = self.plot_manager.get(plot_id)
        sel = self._selections.get(plot_id)
        if not sel or (not sel.sample_ids and not sel.timestamp_range and not sel.x_range):
            return {
                "plot_id": plot_id,
                "selection": (sel.to_dict() if sel else SelectionState(plot_id=plot_id).to_dict()),
                "source_dataset_id": rec.active_dataset_id,
                "count": 0,
                "rows": [],
            }

        ds_id = rec.active_dataset_id or rec.spec.dataset_id
        if not ds_id:
            return {"plot_id": plot_id, "selection": sel.to_dict(), "count": 0, "rows": []}

        resolved = self.dataset_manager.resolve_original_rows(
            ds_id, sel.sample_ids, limit=limit
        )
        # Include summary statistics of selected numeric columns for fast AI analysis
        numeric_summary: dict[str, Any] = {}
        rows = resolved["rows"]
        if rows:
            for k in rows[0]:
                if k.startswith("_"):
                    continue
                vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    numeric_summary[k] = {
                        "count": len(vals),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                    }

        return {
            "plot_id": plot_id,
            "selection": sel.to_dict(),
            "source_dataset_id": resolved["source_dataset_id"],
            "joint_sources": resolved["joint_sources"],
            "count": resolved["count"],
            "total_selected": len(sel.sample_ids),
            "numeric_summary": numeric_summary,
            "rows": rows,
        }

    def set_viewport(self, plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        rec = self.plot_manager.get(plot_id)
        vp = self._viewports.get(plot_id) or ViewportState(plot_id=plot_id)
        for fld in ("x_range", "y_range", "z_range", "camera", "cursor_timestamp", "cursor_x", "cursor_y", "hidden_traces"):
            if fld in payload:
                setattr(vp, fld, payload[fld])
        vp.updated_at = time.time()
        self._viewports[plot_id] = vp
        sync_targets = self._resolve_sync_targets(plot_id, mode="viewport")
        return {
            "viewport": vp.to_dict(),
            "sync_group": rec.spec.interaction.sync_group,
            "sync_targets": sync_targets,
        }

    def get_viewport(self, plot_id: str) -> dict[str, Any]:
        self.plot_manager.get(plot_id)
        vp = self._viewports.get(plot_id) or ViewportState(plot_id=plot_id)
        return vp.to_dict()

    def list_annotations(self, plot_id: str) -> list[dict[str, Any]]:
        self.plot_manager.get(plot_id)
        return list(self._annotations.get(plot_id, []))

    def add_annotation(self, plot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.plot_manager.get(plot_id)
        ann = {
            "annotation_id": payload.get("annotation_id") or f"ann_{uuid.uuid4().hex[:8]}",
            "kind": payload.get("kind", "point"),
            "text": payload.get("text", ""),
            "x": payload.get("x"),
            "y": payload.get("y"),
            "x0": payload.get("x0"),
            "x1": payload.get("x1"),
            "y0": payload.get("y0"),
            "y1": payload.get("y1"),
            "color": payload.get("color", "#f59e0b"),
            "author": payload.get("author", "user"),
            "created_at": time.time(),
        }
        self._annotations.setdefault(plot_id, []).append(ann)
        return ann

    def update_annotation(self, plot_id: str, annotation_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        anns = self._annotations.get(plot_id, [])
        for ann in anns:
            if ann["annotation_id"] == annotation_id:
                for k in ("kind", "text", "x", "y", "x0", "x1", "y0", "y1", "color", "author"):
                    if k in patch:
                        ann[k] = patch[k]
                ann["updated_at"] = time.time()
                return ann
        raise KeyError(f"Annotation '{annotation_id}' not found on plot '{plot_id}'")

    def delete_annotation(self, plot_id: str, annotation_id: str) -> dict[str, Any]:
        anns = self._annotations.get(plot_id, [])
        before = len(anns)
        self._annotations[plot_id] = [a for a in anns if a["annotation_id"] != annotation_id]
        if len(self._annotations[plot_id]) == before:
            raise KeyError(f"Annotation '{annotation_id}' not found on plot '{plot_id}'")
        return {"deleted": True, "annotation_id": annotation_id}

    def _resolve_sync_targets(self, plot_id: str, *, mode: str) -> list[str]:
        targets: set[str] = set()
        # 1. Dashboard sync groups
        for sg in self.dashboard_manager.sync_groups_for_plot(plot_id):
            if mode in sg["mode"] or "timestamp" in sg["mode"]:
                targets.update(sg["plot_ids"])
        # 2. Plot-level interaction.sync_group
        rec = self.plot_manager.get(plot_id)
        if rec.spec.interaction.sync_group:
            sg_name = rec.spec.interaction.sync_group
            for pid, other in self.plot_manager._plots.items():
                if other.spec.interaction.sync_group == sg_name:
                    targets.add(pid)
        targets.discard(plot_id)
        return sorted(targets)
