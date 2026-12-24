"""Layer 2: Dataset Manager — registration, schema, AI-friendly summary, slicing & drill-down."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np

from plotscope.adapters import AdapterRegistry, DatasetContent, build_default_registry
from plotscope.adapters.base import _py_scalar
from plotscope.datasets.downsampling import select_downsampled_indices, viewport_indices
from plotscope.datasets.watcher import LogWatchManager, TailUpdate
from plotscope.security import SecurityManager


@dataclass
class DatasetEntry:
    dataset_id: str
    name: str
    content: DatasetContent
    source_path: Path | None = None
    revision: int = 1
    created_at: float = field(default_factory=time.time)
    provenance: dict[str, Any] | None = None
    watching: bool = False


class DatasetManager:
    def __init__(
        self,
        security: SecurityManager,
        registry: AdapterRegistry | None = None,
    ) -> None:
        self.security = security
        self.registry = registry or build_default_registry()
        self._datasets: dict[str, DatasetEntry] = {}
        self._path_index: dict[str, str] = {}
        self.watcher = LogWatchManager()

    def register_file(
        self,
        raw_path: str | Path,
        *,
        name: str | None = None,
        reload_if_exists: bool = False,
    ) -> DatasetEntry:
        resolved = self.security.resolve_workspace_path(raw_path, must_exist=True)
        path_key = str(resolved)
        if path_key in self._path_index and not reload_if_exists:
            return self._datasets[self._path_index[path_key]]

        adapter = self.registry.resolve(resolved)
        content = adapter.load(resolved)

        if path_key in self._path_index:
            did = self._path_index[path_key]
            entry = self._datasets[did]
            entry.content = content
            entry.revision += 1
            return entry

        digest = hashlib.sha256(path_key.encode("utf-8")).hexdigest()[:10]
        stem = "".join(c if c.isalnum() or c in "_-" else "_" for c in resolved.stem)[:24]
        did = f"{stem}_{digest}"
        entry = DatasetEntry(
            dataset_id=did,
            name=name or resolved.name,
            content=content,
            source_path=resolved,
        )
        self._datasets[did] = entry
        self._path_index[path_key] = did
        return entry

    def register_derived(
        self,
        content: DatasetContent,
        *,
        name: str,
        dataset_id: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> DatasetEntry:
        if dataset_id is None:
            digest = hashlib.sha256(f"{name}:{time.time_ns()}".encode("utf-8")).hexdigest()[:10]
            stem = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)[:20]
            dataset_id = f"derived_{stem}_{digest}"
        entry = DatasetEntry(
            dataset_id=dataset_id,
            name=name,
            content=content,
            source_path=None,
            provenance=provenance,
        )
        self._datasets[dataset_id] = entry
        return entry

    def get(self, dataset_id: str) -> DatasetEntry:
        if dataset_id not in self._datasets:
            raise KeyError(f"Dataset not found: '{dataset_id}'")
        return self._datasets[dataset_id]

    def resolve_source(self, *, dataset_id: str | None = None, source: str | None = None) -> DatasetEntry:
        if dataset_id:
            return self.get(dataset_id)
        if source:
            return self.register_file(source)
        raise ValueError("Either 'dataset_id' or 'source' must be provided.")

    def list_datasets(self) -> list[dict[str, Any]]:
        result = []
        for entry in self._datasets.values():
            c = entry.content
            result.append(
                {
                    "dataset_id": entry.dataset_id,
                    "name": entry.name,
                    "format": c.format,
                    "source_path": str(entry.source_path) if entry.source_path else None,
                    "row_count": c.row_count,
                    "columns": c.column_names,
                    "arrays": {k: list(v.shape) for k, v in c.arrays.items()},
                    "revision": entry.revision,
                    "watching": entry.watching,
                    "derived": entry.provenance is not None,
                }
            )
        return result

    def schema(self, dataset_id: str) -> dict[str, Any]:
        entry = self.get(dataset_id)
        c = entry.content
        metas = c.column_metas()
        return {
            "dataset_id": entry.dataset_id,
            "name": entry.name,
            "format": c.format,
            "source_path": str(entry.source_path) if entry.source_path else None,
            "revision": entry.revision,
            "row_count": c.row_count,
            "columns": [m.to_dict() for m in metas],
            "numeric_columns": c.numeric_columns(),
            "categorical_columns": c.categorical_columns(),
            "array_columns": {k: list(v.shape) for k, v in c.arrays.items()},
            "timestamp_col": c.timestamp_col,
            "units": dict(c.units),
            "sample_id_range": (
                [int(c.sample_ids[0]), int(c.sample_ids[-1])] if c.row_count > 0 else None
            ),
            "watching": entry.watching,
            "provenance": entry.provenance,
            "metadata": c.metadata,
        }

    def summary(self, dataset_id: str, *, sample_rows: int = 5) -> dict[str, Any]:
        """Compact schema + statistical summary + head sample rows for AI agents & UI."""
        entry = self.get(dataset_id)
        c = entry.content
        stats: dict[str, Any] = {}
        for name, arr in c.columns.items():
            if np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_):
                arr_f = arr.astype(np.float64, copy=False)
                finite = arr_f[np.isfinite(arr_f)]
                missing = int(len(arr_f) - len(finite))
                if len(finite) > 0:
                    q25, med, q75 = np.percentile(finite, [25, 50, 75])
                    stats[name] = {
                        "kind": "numeric",
                        "count": int(len(finite)),
                        "missing": missing,
                        "min": float(np.min(finite)),
                        "max": float(np.max(finite)),
                        "mean": float(np.mean(finite)),
                        "std": float(np.std(finite)),
                        "q25": float(q25),
                        "median": float(med),
                        "q75": float(q75),
                        "unit": c.units.get(name),
                    }
                else:
                    stats[name] = {"kind": "numeric", "count": 0, "missing": missing}
            else:
                vals = [str(v) for v in arr if v is not None and str(v) != ""]
                missing = int(len(arr) - len(vals))
                uniq, counts = np.unique(vals, return_counts=True) if vals else ([], [])
                order = np.argsort(-counts)[:10] if len(counts) else []
                top = {str(uniq[i]): int(counts[i]) for i in order}
                stats[name] = {
                    "kind": "categorical",
                    "count": len(vals),
                    "missing": missing,
                    "unique_count": int(len(uniq)),
                    "top_values": top,
                }

        array_stats: dict[str, Any] = {}
        for name, arr in c.arrays.items():
            info: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            if np.issubdtype(arr.dtype, np.number) and arr.size > 0:
                finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
                if finite.size > 0:
                    info["min"] = float(np.min(finite))
                    info["max"] = float(np.max(finite))
                    info["mean"] = float(np.mean(finite))
                    info["std"] = float(np.std(finite))
            array_stats[name] = info

        return {
            "dataset_id": entry.dataset_id,
            "name": entry.name,
            "format": c.format,
            "row_count": c.row_count,
            "timestamp_col": c.timestamp_col,
            "column_stats": stats,
            "array_stats": array_stats,
            "sample_rows": c.sample_rows(offset=0, limit=sample_rows),
            "provenance": entry.provenance,
        }

    def query_data(
        self,
        dataset_id: str,
        *,
        columns: list[str] | None = None,
        offset: int = 0,
        limit: int = 2000,
        sample_ids: list[int] | None = None,
        x_col: str | None = None,
        x_min: float | None = None,
        x_max: float | None = None,
        downsample: str = "none",
        max_points: int = 4000,
    ) -> dict[str, Any]:
        entry = self.get(dataset_id)
        c = entry.content

        if sample_ids is not None:
            rows = c.rows_by_sample_ids(sample_ids, limit=limit)
            return {
                "dataset_id": dataset_id,
                "total_rows": c.row_count,
                "returned_rows": len(rows),
                "downsampled": False,
                "rows": rows,
            }

        cols = columns if columns is not None else list(c.columns.keys())
        for col in cols:
            if col not in c.columns:
                raise KeyError(f"Column '{col}' not found in dataset '{dataset_id}'")

        # Viewport + optional downsampling
        if x_col and x_col in c.columns:
            idx = viewport_indices(c.columns[x_col], x_min=x_min, x_max=x_max)
            downsampled = False
            if downsample != "none" and len(idx) > max_points:
                y_cols = [col for col in cols if col != x_col and np.issubdtype(c.columns[col].dtype, np.number)]
                y_arrs = [c.columns[col][idx] for col in y_cols]
                sub_idx, downsampled = select_downsampled_indices(
                    c.columns[x_col][idx], y_arrs, method=downsample, max_points=max_points
                )
                idx = idx[sub_idx]
        else:
            start = max(0, min(offset, c.row_count))
            end = max(start, min(start + limit, c.row_count))
            idx = np.arange(start, end, dtype=np.int64)
            downsampled = False

        col_data: dict[str, list[Any]] = {
            "_sample_id": [int(c.sample_ids[i]) for i in idx]
        }
        for col in cols:
            arr = c.columns[col]
            col_data[col] = [_py_scalar(arr[i]) for i in idx]

        return {
            "dataset_id": dataset_id,
            "total_rows": c.row_count,
            "returned_rows": len(idx),
            "downsampled": downsampled,
            "columns": col_data,
        }

    def resolve_original_rows(
        self,
        dataset_id: str,
        sample_ids: list[int],
        *,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Trace derived datasets back to their raw source dataset(s) and return original rows."""
        entry = self.get(dataset_id)
        c = entry.content

        # Case 1: Joint multi-dataset embedding carries `_source_dataset_id` per row
        if "_source_dataset_id" in c.columns and sample_ids:
            id_to_pos = {int(sid): pos for pos, sid in enumerate(c.sample_ids)}
            grouped_rows: list[dict[str, Any]] = []
            for sid in sample_ids:
                if len(grouped_rows) >= limit:
                    break
                pos = id_to_pos.get(int(sid))
                if pos is None:
                    continue
                src_did = str(c.columns["_source_dataset_id"][pos])
                orig_sid = (
                    int(c.columns["_original_sample_id"][pos])
                    if "_original_sample_id" in c.columns
                    else int(sid)
                )
                if src_did in self._datasets:
                    src_rows = self._datasets[src_did].content.rows_by_sample_ids([orig_sid], limit=1)
                    if src_rows:
                        row = dict(src_rows[0])
                        row["_source_dataset_id"] = src_did
                        row["_embedding_sample_id"] = int(sid)
                        grouped_rows.append(row)
            return {
                "source_dataset_id": dataset_id,
                "joint_sources": True,
                "count": len(grouped_rows),
                "rows": grouped_rows,
            }

        # Case 2: Single-source derived dataset (PCA / t-SNE / UMAP / filter / etc.)
        target_id = dataset_id
        visited: set[str] = {dataset_id}
        cur = entry
        while cur.provenance and cur.provenance.get("source_dataset_id"):
            parent_id = cur.provenance["source_dataset_id"]
            if parent_id in visited or parent_id not in self._datasets:
                break
            visited.add(parent_id)
            target_id = parent_id
            cur = self._datasets[parent_id]

        target = self._datasets[target_id]
        rows = target.content.rows_by_sample_ids(sample_ids, limit=limit)
        return {
            "source_dataset_id": target_id,
            "joint_sources": False,
            "count": len(rows),
            "rows": rows,
        }

    def start_watch(
        self,
        dataset_id: str,
        on_update: Callable[[TailUpdate], Awaitable[None]],
        *,
        poll_interval_ms: int = 500,
    ) -> dict[str, Any]:
        entry = self.get(dataset_id)
        if entry.source_path is None:
            raise ValueError("Cannot watch an in-memory derived dataset.")

        adapter = self.registry.resolve(entry.source_path)

        def _get() -> DatasetContent:
            return entry.content

        def _set(new_content: DatasetContent) -> None:
            entry.content = new_content
            entry.revision += 1

        def _reload() -> DatasetContent:
            return adapter.load(entry.source_path)  # type: ignore[arg-type]

        self.watcher.start(
            dataset_id=dataset_id,
            path=entry.source_path,
            fmt=entry.content.format,
            get_content=_get,
            set_content=_set,
            reload_fn=_reload,
            on_update=on_update,
            poll_interval_s=poll_interval_ms / 1000.0,
        )
        entry.watching = True
        return {"dataset_id": dataset_id, "watching": True, "poll_interval_ms": poll_interval_ms}

    def stop_watch(self, dataset_id: str) -> dict[str, Any]:
        entry = self.get(dataset_id)
        self.watcher.stop(dataset_id)
        entry.watching = False
        return {"dataset_id": dataset_id, "watching": False}

    def poll_watch_once(self, dataset_id: str) -> TailUpdate | None:
        entry = self.get(dataset_id)
        if entry.source_path is None:
            return None
        adapter = self.registry.resolve(entry.source_path)

        def _set(new_content: DatasetContent) -> None:
            entry.content = new_content
            entry.revision += 1

        return self.watcher.poll_dataset(
            dataset_id=dataset_id,
            get_content=lambda: entry.content,
            set_content=_set,
            reload_fn=lambda: adapter.load(entry.source_path),  # type: ignore[arg-type]
        )
