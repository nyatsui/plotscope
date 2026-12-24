"""Layer 6: DashboardSpec & DashboardManager (tabs, grid layout, sync groups, save/restore)."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from plotscope.plots.manager import PlotManager

DASHBOARD_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


class GridItemSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    plot_id: str
    x: int = Field(default=0, ge=0)
    y: int = Field(default=0, ge=0)
    w: int = Field(default=6, ge=1, le=24)
    h: int = Field(default=2, ge=1, le=12)


class TabSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tab_id: str = Field(default_factory=lambda: f"tab_{uuid.uuid4().hex[:6]}")
    title: str = "Main"
    columns: int = Field(default=12, ge=1, le=24)
    items: list[GridItemSpec] = Field(default_factory=list)


class SyncGroupSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    group_id: str = Field(default_factory=lambda: f"sync_{uuid.uuid4().hex[:6]}")
    mode: list[Literal["timestamp", "viewport", "selection", "cursor", "model"]] = Field(
        default_factory=lambda: ["timestamp", "viewport", "selection", "cursor"]
    )
    plot_ids: list[str] = Field(default_factory=list)


class DashboardSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_version: Literal[1] = 1
    dashboard_id: str = Field(default_factory=lambda: f"dash_{uuid.uuid4().hex[:8]}")
    title: str = "Research Dashboard"
    description: str = ""
    tabs: list[TabSpec] = Field(default_factory=list)
    sync_groups: list[SyncGroupSpec] = Field(default_factory=list)
    # Optional inline plot specs when loading a self-contained dashboard bundle
    plots: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("dashboard_id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        if not DASHBOARD_ID_RE.match(v):
            raise ValueError("dashboard_id must match ^[a-zA-Z0-9_-]{1,128}$")
        return v

    def to_public_dict(self) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        d.pop("plots", None)
        return d


@dataclass
class DashboardRecord:
    spec: DashboardSpec
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dashboard_id": self.spec.dashboard_id,
            "spec": self.spec.to_public_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class DashboardManager:
    def __init__(self, plot_manager: PlotManager) -> None:
        self.plot_manager = plot_manager
        self._dashboards: dict[str, DashboardRecord] = {}

    def create(self, raw_spec: dict[str, Any] | DashboardSpec) -> DashboardRecord:
        spec = raw_spec if isinstance(raw_spec, DashboardSpec) else DashboardSpec.model_validate(raw_spec)
        # If inline plot specs are provided, create them first
        for pspec in spec.plots:
            self.plot_manager.create(pspec)

        # Validate referenced plot IDs exist
        for tab in spec.tabs:
            for item in tab.items:
                self.plot_manager.get(item.plot_id)

        rec = DashboardRecord(spec=spec)
        self._dashboards[spec.dashboard_id] = rec
        return rec

    def get(self, dashboard_id: str) -> DashboardRecord:
        if dashboard_id not in self._dashboards:
            raise KeyError(f"Dashboard not found: '{dashboard_id}'")
        return self._dashboards[dashboard_id]

    def list_dashboards(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._dashboards.values()]

    def update(self, dashboard_id: str, patch: dict[str, Any]) -> DashboardRecord:
        rec = self.get(dashboard_id)
        merged = rec.spec.to_public_dict()
        merged.update(patch)
        merged["dashboard_id"] = dashboard_id
        new_spec = DashboardSpec.model_validate(merged)
        for tab in new_spec.tabs:
            for item in tab.items:
                self.plot_manager.get(item.plot_id)
        rec.spec = new_spec
        rec.updated_at = time.time()
        return rec

    def delete(self, dashboard_id: str) -> dict[str, Any]:
        rec = self.get(dashboard_id)
        del self._dashboards[dashboard_id]
        return {"deleted": True, "dashboard_id": rec.spec.dashboard_id}

    def export_bundle(self, dashboard_id: str) -> dict[str, Any]:
        """Export self-contained reproducible DashboardSpec + all referenced PlotSpecs."""
        rec = self.get(dashboard_id)
        plot_ids: list[str] = []
        for tab in rec.spec.tabs:
            for item in tab.items:
                if item.plot_id not in plot_ids:
                    plot_ids.append(item.plot_id)
        plots = [self.plot_manager.get(pid).spec.to_public_dict() for pid in plot_ids]
        bundle = rec.spec.to_public_dict()
        bundle["plots"] = plots
        return bundle

    def sync_groups_for_plot(self, plot_id: str) -> list[dict[str, Any]]:
        groups = []
        for rec in self._dashboards.values():
            for sg in rec.spec.sync_groups:
                if plot_id in sg.plot_ids:
                    groups.append(
                        {
                            "dashboard_id": rec.spec.dashboard_id,
                            "group_id": sg.group_id,
                            "mode": list(sg.mode),
                            "plot_ids": list(sg.plot_ids),
                        }
                    )
        return groups

    def save_to_file(self, dashboard_id: str, path: Path) -> Path:
        bundle = self.export_bundle(dashboard_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        return path
