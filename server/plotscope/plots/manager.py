"""Layer 5: PlotManager — manages PlotSpecs, validation, rendering, and active dataset bindings."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from plotscope.datasets.manager import DatasetManager
from plotscope.plots.builders import (
    PlotTypeRegistry,
    RenderContext,
    RenderResult,
    _apply_backend_overrides,
    build_default_plot_registry,
)
from plotscope.plots.spec import PlotSpec, validate_plot_spec_against_datasets
from plotscope.transforms.pipeline import TransformManager


@dataclass
class PlotRecord:
    spec: PlotSpec
    resolved_datasets: dict[str, str] = field(default_factory=dict)
    active_dataset_id: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plot_id": self.spec.plot_id,
            "spec": self.spec.to_public_dict(),
            "resolved_datasets": dict(self.resolved_datasets),
            "active_dataset_id": self.active_dataset_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class PlotManager:
    def __init__(
        self,
        dataset_manager: DatasetManager,
        transform_manager: TransformManager,
        registry: PlotTypeRegistry | None = None,
    ) -> None:
        self.dataset_manager = dataset_manager
        self.transform_manager = transform_manager
        self.registry = registry or build_default_plot_registry()
        self._plots: dict[str, PlotRecord] = {}

    def create(self, raw_spec: dict[str, Any] | PlotSpec) -> PlotRecord:
        spec = raw_spec if isinstance(raw_spec, PlotSpec) else PlotSpec.model_validate(raw_spec)
        resolved = validate_plot_spec_against_datasets(spec, self.dataset_manager)
        # Ensure dataset_id is filled in if source was supplied
        if not spec.dataset_id and "primary" in resolved:
            spec.dataset_id = resolved["primary"]
        rec = PlotRecord(
            spec=spec,
            resolved_datasets=resolved,
            active_dataset_id=resolved.get("primary") or next(iter(resolved.values()), None),
        )
        self._plots[spec.plot_id] = rec
        return rec

    def get(self, plot_id: str) -> PlotRecord:
        if plot_id not in self._plots:
            raise KeyError(f"Plot not found: '{plot_id}'")
        return self._plots[plot_id]

    def list_plots(self) -> list[dict[str, Any]]:
        return [rec.to_dict() for rec in self._plots.values()]

    def update(self, plot_id: str, patch: dict[str, Any]) -> PlotRecord:
        rec = self.get(plot_id)
        merged = rec.spec.to_public_dict()
        merged.update(patch)
        merged["plot_id"] = plot_id
        new_spec = PlotSpec.model_validate(merged)
        resolved = validate_plot_spec_against_datasets(new_spec, self.dataset_manager)
        if not new_spec.dataset_id and "primary" in resolved:
            new_spec.dataset_id = resolved["primary"]
        rec.spec = new_spec
        rec.resolved_datasets = resolved
        rec.active_dataset_id = resolved.get("primary") or next(iter(resolved.values()), None)
        rec.updated_at = time.time()
        return rec

    def delete(self, plot_id: str) -> dict[str, Any]:
        rec = self.get(plot_id)
        del self._plots[plot_id]
        return {"deleted": True, "plot_id": rec.spec.plot_id}

    def render(
        self,
        plot_id: str,
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        max_points: int | None = None,
        extra_annotations: list[dict[str, Any]] | None = None,
    ) -> RenderResult:
        rec = self.get(plot_id)
        builder = self.registry.get(rec.spec.type)
        ctx = RenderContext(
            dataset_manager=self.dataset_manager,
            transform_manager=self.transform_manager,
            x_min=x_min,
            x_max=x_max,
            max_points=max_points,
            annotations=extra_annotations or [],
        )
        result = builder(rec.spec, ctx)
        result = _apply_backend_overrides(result, rec.spec)
        if result.active_dataset_id:
            rec.active_dataset_id = result.active_dataset_id
        return result

    def plots_using_dataset(self, dataset_id: str) -> list[str]:
        out = []
        for pid, rec in self._plots.items():
            if dataset_id in rec.resolved_datasets.values() or rec.active_dataset_id == dataset_id:
                out.append(pid)
        return out
