"""Safe NumPy NPY/NPZ adapters (strictly allow_pickle=False)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from plotscope.adapters.base import DataAdapter, DatasetContent


class NPYAdapter(DataAdapter):
    name = "npy"
    extensions = (".npy",)

    def load(self, path: Path, **options: Any) -> DatasetContent:
        # Security: NEVER allow arbitrary Python object deserialization
        try:
            arr = np.load(path, allow_pickle=False)
        except ValueError as exc:
            raise ValueError(
                f"Refused to load '{path.name}': pickled object arrays are blocked for security (allow_pickle=False)."
            ) from exc

        return _numpy_array_to_content(arr, name=path.stem, fmt="npy", source_path=path)


class NPZAdapter(DataAdapter):
    name = "npz"
    extensions = (".npz",)

    def load(self, path: Path, **options: Any) -> DatasetContent:
        columns: dict[str, np.ndarray] = {}
        arrays: dict[str, np.ndarray] = {}
        metadata: dict[str, Any] = {"npz_keys": []}

        try:
            with np.load(path, allow_pickle=False) as archive:
                keys = list(archive.files)
                metadata["npz_keys"] = keys
                # Determine primary row count from first array
                expected_n: int | None = None
                for k in keys:
                    arr = archive[k]
                    if arr.dtype == object:
                        raise ValueError(
                            f"Refused to load key '{k}' in '{path.name}': object arrays are not allowed."
                        )
                    if expected_n is None and arr.ndim >= 1:
                        expected_n = int(arr.shape[0])

                    if arr.ndim == 1:
                        columns[k] = arr
                    elif arr.ndim == 2:
                        if arr.shape[1] <= 8 and k.lower() not in ("features", "embeddings", "x_feat", "latent"):
                            # Expose both matrix and individual columns for small 2D arrays
                            arrays[k] = arr
                            for d in range(arr.shape[1]):
                                columns[f"{k}_{d}"] = arr[:, d]
                        else:
                            # High-dimensional matrix: keep as vector array (do NOT silently reduce!)
                            arrays[k] = arr
                    elif arr.ndim == 0:
                        metadata[f"scalar_{k}"] = arr.item()
                    else:
                        # Higher-rank tensor: keep shape metadata without silent flattening
                        arrays[k] = arr
        except ValueError as exc:
            if "pickled" in str(exc).lower() or "object arrays" in str(exc).lower() or "Refused" in str(exc):
                raise ValueError(
                    f"Refused to load '{path.name}': pickled object arrays are blocked for security (allow_pickle=False)."
                ) from exc
            raise

        # Extract sample_ids if explicitly stored
        sample_ids = None
        for sid_key in ("sample_id", "sample_ids", "_sample_id", "id"):
            if sid_key in columns and np.issubdtype(columns[sid_key].dtype, np.integer):
                sample_ids = columns[sid_key]
                break

        return DatasetContent(
            columns=columns,
            arrays=arrays,
            format="npz",
            source_path=str(path),
            sample_ids=sample_ids,
            metadata=metadata,
        )


def _numpy_array_to_content(
    arr: np.ndarray, *, name: str, fmt: str, source_path: Path
) -> DatasetContent:
    columns: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"original_shape": list(arr.shape), "original_dtype": str(arr.dtype)}

    if arr.dtype.names:
        # Structured numpy array
        for field_name in arr.dtype.names:
            sub = arr[field_name]
            if sub.ndim == 1:
                columns[field_name] = sub
            else:
                arrays[field_name] = sub
    elif arr.ndim == 1:
        columns["index"] = np.arange(len(arr), dtype=np.int64)
        columns["value"] = arr
    elif arr.ndim == 2:
        if arr.shape[1] <= 8:
            arrays[name] = arr
            for d in range(arr.shape[1]):
                columns[f"col_{d}"] = arr[:, d]
        else:
            # High-dimensional feature matrix: preserve raw matrix, never silently reduce
            arrays["features"] = arr
            columns["index"] = np.arange(arr.shape[0], dtype=np.int64)
    else:
        arrays["tensor"] = arr
        columns["index"] = np.arange(arr.shape[0], dtype=np.int64)

    return DatasetContent(
        columns=columns,
        arrays=arrays,
        format=fmt,
        source_path=str(source_path),
        metadata=metadata,
    )
