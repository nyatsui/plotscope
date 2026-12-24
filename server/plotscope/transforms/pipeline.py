"""Layer 3: Composable Data Transform Pipeline with provenance, caching, async jobs & cancellation."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import scipy
import scipy.signal
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from plotscope.adapters.base import DatasetContent
from plotscope.datasets.manager import DatasetManager


class TransformCancelled(Exception):
    """Raised when a running transform job is cancelled."""


def _library_versions() -> dict[str, str]:
    versions = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }
    try:
        import umap  # type: ignore[import-untyped]

        versions["umap-learn"] = getattr(umap, "__version__", "installed")
    except ImportError:
        pass
    try:
        import anchormap  # type: ignore[import-untyped]

        versions["anchormap"] = getattr(anchormap, "__version__", "installed")
    except ImportError:
        pass
    return versions


def _clone_content(content: DatasetContent) -> DatasetContent:
    return DatasetContent(
        columns={k: v.copy() for k, v in content.columns.items()},
        arrays={k: v.copy() for k, v in content.arrays.items()},
        units=dict(content.units),
        format=content.format,
        source_path=content.source_path,
        sample_ids=content.sample_ids.copy(),
        timestamp_col=content.timestamp_col,
        metadata=dict(content.metadata),
    )


def _extract_feature_matrix(content: DatasetContent, columns_spec: str | list[str] | None) -> tuple[np.ndarray, list[str]]:
    """Resolve a 2D numeric matrix either from a named 2D array (e.g. 'features') or list of columns."""
    if isinstance(columns_spec, str):
        if columns_spec in content.arrays:
            arr = np.asarray(content.arrays[columns_spec], dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Array '{columns_spec}' must be 2D for embedding (got shape {arr.shape}).")
            return arr, [columns_spec]
        if columns_spec in content.columns:
            return np.asarray(content.columns[columns_spec], dtype=np.float64).reshape(-1, 1), [columns_spec]
        raise KeyError(f"Feature column or array '{columns_spec}' not found.")

    if isinstance(columns_spec, list) and columns_spec:
        mats = []
        for c in columns_spec:
            if c in content.arrays:
                mats.append(np.asarray(content.arrays[c], dtype=np.float64))
            elif c in content.columns:
                mats.append(np.asarray(content.columns[c], dtype=np.float64).reshape(-1, 1))
            else:
                raise KeyError(f"Column '{c}' not found.")
        return np.hstack(mats), list(columns_spec)

    # Default: first 2D array if present, else all numeric columns (excluding index/id/label)
    for name, arr in content.arrays.items():
        if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
            return np.asarray(arr, dtype=np.float64), [name]

    num_cols = [
        c
        for c in content.numeric_columns()
        if c.lower() not in ("index", "id", "_sample_id", "label", "class", "seed", "timestamp", "time")
    ]
    if not num_cols:
        num_cols = content.numeric_columns()
    if not num_cols:
        raise ValueError("No numeric columns or 2D arrays available for transform.")
    mat = np.column_stack([np.asarray(content.columns[c], dtype=np.float64) for c in num_cols])
    return mat, num_cols


def _clean_matrix(mat: np.ndarray) -> np.ndarray:
    """Replace non-finite entries with column mean so sklearn/umap never crash."""
    if np.isfinite(mat).all():
        return mat
    out = mat.copy()
    col_means = np.nanmean(np.where(np.isfinite(out), out, np.nan), axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    inds = np.where(~np.isfinite(out))
    out[inds] = np.take(col_means, inds[1])
    return out


def apply_filter_conditions(content: DatasetContent, conditions: list[dict[str, Any]]) -> DatasetContent:
    """Apply filter conditions while preserving original sample_ids."""
    n = content.row_count
    if n == 0 or not conditions:
        return content

    mask = np.ones(n, dtype=bool)
    for cond in conditions:
        col = cond["column"]
        op = cond.get("op", "==")
        val = cond.get("value")
        if col not in content.columns:
            raise KeyError(f"Filter column '{col}' not found.")
        arr = content.columns[col]
        is_num = np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_)
        if op == "==":
            mask &= (arr == val) if is_num else np.array([str(x) == str(val) for x in arr])
        elif op == "!=":
            mask &= (arr != val) if is_num else np.array([str(x) != str(val) for x in arr])
        elif op == "<":
            mask &= arr.astype(np.float64) < float(val)
        elif op == "<=":
            mask &= arr.astype(np.float64) <= float(val)
        elif op == ">":
            mask &= arr.astype(np.float64) > float(val)
        elif op == ">=":
            mask &= arr.astype(np.float64) >= float(val)
        elif op == "in":
            vals = set(val if isinstance(val, list) else [val])
            if is_num:
                mask &= np.isin(arr, list(vals))
            else:
                svals = {str(v) for v in vals}
                mask &= np.array([str(x) in svals for x in arr])
        elif op == "not_in":
            vals = set(val if isinstance(val, list) else [val])
            if is_num:
                mask &= ~np.isin(arr, list(vals))
            else:
                svals = {str(v) for v in vals}
                mask &= np.array([str(x) not in svals for x in arr])
        elif op == "between":
            lo, hi = float(val[0]), float(val[1])
            af = arr.astype(np.float64)
            mask &= (af >= lo) & (af <= hi)
        else:
            raise ValueError(f"Unsupported filter op: '{op}'")

    return DatasetContent(
        columns={k: v[mask] for k, v in content.columns.items()},
        arrays={k: v[mask] for k, v in content.arrays.items() if v.shape[0] == n},
        units=dict(content.units),
        format=content.format,
        source_path=content.source_path,
        sample_ids=content.sample_ids[mask],
        timestamp_col=content.timestamp_col,
        metadata=dict(content.metadata),
    )


def _apply_step(
    content: DatasetContent,
    step: dict[str, Any],
    cancel_event: threading.Event | None = None,
) -> DatasetContent:
    if cancel_event and cancel_event.is_set():
        raise TransformCancelled("Transform cancelled by user.")

    ttype = str(step.get("type", "")).lower()
    if ttype == "filter":
        conds = step.get("conditions")
        if conds is None and "column" in step:
            conds = [step]
        return apply_filter_conditions(content, conds or [])

    if ttype == "sort":
        by = step["by"]
        ascending = bool(step.get("ascending", True))
        if by not in content.columns:
            raise KeyError(f"Sort column '{by}' not found.")
        order = np.argsort(content.columns[by], kind="mergesort")
        if not ascending:
            order = order[::-1]
        n = content.row_count
        return DatasetContent(
            columns={k: v[order] for k, v in content.columns.items()},
            arrays={k: v[order] for k, v in content.arrays.items() if v.shape[0] == n},
            units=dict(content.units),
            format=content.format,
            source_path=content.source_path,
            sample_ids=content.sample_ids[order],
            timestamp_col=content.timestamp_col,
            metadata=dict(content.metadata),
        )

    if ttype in ("group", "aggregate"):
        by = step["by"]
        by_cols = [by] if isinstance(by, str) else list(by)
        for c in by_cols:
            if c not in content.columns:
                raise KeyError(f"Group column '{c}' not found.")
        aggs: dict[str, str | list[str]] = step.get("aggs") or {}
        if not aggs:
            # Default: mean + std of all numeric columns not in by_cols
            aggs = {
                c: ["mean", "std"]
                for c in content.numeric_columns()
                if c not in by_cols
            }

        # Group indices
        groups: dict[tuple[Any, ...], list[int]] = {}
        n = content.row_count
        for i in range(n):
            key = tuple(content.columns[c][i].item() if hasattr(content.columns[c][i], "item") else content.columns[c][i] for c in by_cols)
            groups.setdefault(key, []).append(i)

        out_cols: dict[str, list[Any]] = {c: [] for c in by_cols}
        out_cols["_group_count"] = []
        agg_specs: list[tuple[str, str, str]] = []  # (src_col, fn_name, out_col)
        for src_col, fns in aggs.items():
            if src_col not in content.columns:
                raise KeyError(f"Aggregate column '{src_col}' not found.")
            fn_list = [fns] if isinstance(fns, str) else list(fns)
            for fn in fn_list:
                out_name = f"{src_col}_{fn}" if len(fn_list) > 1 or step.get("suffix", True) else src_col
                agg_specs.append((src_col, fn, out_name))
                out_cols[out_name] = []

        for gkey, idxs in groups.items():
            for ci, c in enumerate(by_cols):
                out_cols[c].append(gkey[ci])
            out_cols["_group_count"].append(len(idxs))
            idx_arr = np.asarray(idxs, dtype=np.int64)
            for src_col, fn, out_name in agg_specs:
                vals = np.asarray(content.columns[src_col][idx_arr], dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                if len(finite) == 0:
                    out_cols[out_name].append(np.nan)
                elif fn == "mean":
                    out_cols[out_name].append(float(np.mean(finite)))
                elif fn == "std":
                    out_cols[out_name].append(float(np.std(finite)))
                elif fn == "min":
                    out_cols[out_name].append(float(np.min(finite)))
                elif fn == "max":
                    out_cols[out_name].append(float(np.max(finite)))
                elif fn == "sum":
                    out_cols[out_name].append(float(np.sum(finite)))
                elif fn == "median":
                    out_cols[out_name].append(float(np.median(finite)))
                elif fn == "count":
                    out_cols[out_name].append(int(len(finite)))
                else:
                    raise ValueError(f"Unsupported aggregation function: '{fn}'")

        from plotscope.adapters.base import infer_typed_array

        return DatasetContent(
            columns={k: infer_typed_array(v) for k, v in out_cols.items()},
            units=dict(content.units),
            format="derived",
            timestamp_col=content.timestamp_col if content.timestamp_col in out_cols else None,
        )

    if ttype == "normalize":
        out = _clone_content(content)
        cols = step.get("columns") or content.numeric_columns()
        if isinstance(cols, str):
            cols = [cols]
        method = step.get("method", "minmax")
        suffix = step.get("suffix", "")
        for c in cols:
            if c not in out.columns:
                raise KeyError(f"Normalize column '{c}' not found.")
            arr = np.asarray(out.columns[c], dtype=np.float64)
            if method == "minmax":
                lo, hi = np.nanmin(arr), np.nanmax(arr)
                res = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
            elif method == "l2":
                norm = np.sqrt(np.nansum(arr * arr))
                res = arr / norm if norm > 0 else np.zeros_like(arr)
            else:
                raise ValueError(f"Unsupported normalize method: '{method}'")
            out.columns[f"{c}{suffix}"] = res
        return out

    if ttype == "standardize":
        out = _clone_content(content)
        cols = step.get("columns") or content.numeric_columns()
        if isinstance(cols, str):
            cols = [cols]
        suffix = step.get("suffix", "")
        for c in cols:
            if c not in out.columns:
                raise KeyError(f"Standardize column '{c}' not found.")
            arr = np.asarray(out.columns[c], dtype=np.float64)
            mu = np.nanmean(arr)
            sd = np.nanstd(arr)
            out.columns[f"{c}{suffix}"] = (arr - mu) / sd if sd > 0 else (arr - mu)
        return out

    if ttype == "moving_average":
        out = _clone_content(content)
        cols = step.get("columns") or []
        if isinstance(cols, str):
            cols = [cols]
        if not cols:
            raise ValueError("moving_average requires 'columns'.")
        window = max(1, int(step.get("window", 5)))
        suffix = step.get("suffix", f"_ma{window}")
        kernel = np.ones(window, dtype=np.float64) / window
        for c in cols:
            if c not in out.columns:
                raise KeyError(f"moving_average column '{c}' not found.")
            arr = np.asarray(out.columns[c], dtype=np.float64)
            if len(arr) == 0:
                out.columns[f"{c}{suffix}"] = arr
                continue
            # Edge-padded centered/causal moving average without NaN shrinkage
            csum = np.cumsum(np.insert(np.nan_to_num(arr, nan=0.0), 0, 0.0))
            ma = np.empty_like(arr)
            for i in range(len(arr)):
                lo = max(0, i - window + 1)
                ma[i] = (csum[i + 1] - csum[lo]) / (i - lo + 1)
            out.columns[f"{c}{suffix}"] = ma
        return out

    if ttype == "diff":
        out = _clone_content(content)
        cols = step.get("columns") or []
        if isinstance(cols, str):
            cols = [cols]
        if not cols:
            raise ValueError("diff requires 'columns'.")
        periods = max(1, int(step.get("periods", 1)))
        wrt = step.get("wrt")
        suffix = step.get("suffix", "_diff")
        dx = None
        if wrt:
            if wrt not in out.columns:
                raise KeyError(f"diff 'wrt' column '{wrt}' not found.")
            x_arr = np.asarray(out.columns[wrt], dtype=np.float64)
            dx = np.full(len(x_arr), np.nan, dtype=np.float64)
            if len(x_arr) > periods:
                dx[periods:] = x_arr[periods:] - x_arr[:-periods]
        for c in cols:
            if c not in out.columns:
                raise KeyError(f"diff column '{c}' not found.")
            arr = np.asarray(out.columns[c], dtype=np.float64)
            res = np.full(len(arr), np.nan, dtype=np.float64)
            if len(arr) > periods:
                dy = arr[periods:] - arr[:-periods]
                if dx is not None:
                    dxs = dx[periods:]
                    res[periods:] = np.where(dxs != 0, dy / dxs, np.nan)
                else:
                    res[periods:] = dy
            out.columns[f"{c}{suffix}"] = res
        return out

    if ttype == "resample":
        x_col = step.get("x_col") or content.timestamp_col
        if not x_col or x_col not in content.columns:
            raise ValueError("resample requires a valid numeric 'x_col' or timestamp column.")
        x = np.asarray(content.columns[x_col], dtype=np.float64)
        order = np.argsort(x)
        x = x[order]
        if len(x) < 2:
            return _clone_content(content)
        if "dt" in step and step["dt"]:
            dt = float(step["dt"])
            new_x = np.arange(float(x[0]), float(x[-1]) + dt * 0.5, dt, dtype=np.float64)
        else:
            n_points = max(2, int(step.get("n_points", 500)))
            new_x = np.linspace(float(x[0]), float(x[-1]), n_points, dtype=np.float64)

        new_cols: dict[str, np.ndarray] = {x_col: new_x}
        for c in content.numeric_columns():
            if c == x_col:
                continue
            y = np.asarray(content.columns[c], dtype=np.float64)[order]
            new_cols[c] = np.interp(new_x, x, y)
        return DatasetContent(
            columns=new_cols,
            units=dict(content.units),
            format="derived",
            timestamp_col=x_col if x_col == content.timestamp_col else None,
        )

    if ttype == "fft":
        col = step.get("column")
        if not col or col not in content.columns:
            raise ValueError("fft requires a valid 'column'.")
        y = np.asarray(content.columns[col], dtype=np.float64)
        y = np.nan_to_num(y - np.nanmean(y), nan=0.0)
        n = len(y)
        fs = step.get("fs")
        if fs is None:
            x_col = step.get("x_col") or content.timestamp_col
            if x_col and x_col in content.columns and len(content.columns[x_col]) > 1:
                dt = float(np.median(np.diff(np.asarray(content.columns[x_col], dtype=np.float64))))
                fs = 1.0 / dt if dt > 0 else 1.0
            else:
                fs = 1.0
        freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
        spec = np.fft.rfft(y)
        mag = np.abs(spec) * (2.0 / max(1, n))
        phase = np.angle(spec)
        return DatasetContent(
            columns={"frequency": freqs, "magnitude": mag, "phase": phase},
            units={"frequency": "Hz"},
            format="derived",
        )

    if ttype == "psd":
        col = step.get("column")
        if not col or col not in content.columns:
            raise ValueError("psd requires a valid 'column'.")
        y = np.asarray(content.columns[col], dtype=np.float64)
        y = np.nan_to_num(y - np.nanmean(y), nan=0.0)
        fs = step.get("fs")
        if fs is None:
            x_col = step.get("x_col") or content.timestamp_col
            if x_col and x_col in content.columns and len(content.columns[x_col]) > 1:
                dt = float(np.median(np.diff(np.asarray(content.columns[x_col], dtype=np.float64))))
                fs = 1.0 / dt if dt > 0 else 1.0
            else:
                fs = 1.0
        nperseg = min(len(y), int(step.get("nperseg", 256)))
        freqs, pxx = scipy.signal.welch(y, fs=float(fs), nperseg=max(8, nperseg))
        return DatasetContent(
            columns={"frequency": freqs, "psd": pxx, "psd_db": 10.0 * np.log10(np.maximum(pxx, 1e-20))},
            units={"frequency": "Hz", "psd_db": "dB/Hz"},
            format="derived",
        )

    if ttype == "pca":
        out = _clone_content(content)
        mat, used_cols = _extract_feature_matrix(content, step.get("columns"))
        mat = _clean_matrix(mat)
        n_components = min(int(step.get("n_components", 2)), mat.shape[0], mat.shape[1])
        random_state = int(step.get("random_state", 42))
        whiten = bool(step.get("whiten", False))
        pca = PCA(n_components=n_components, whiten=whiten, random_state=random_state)
        coords = pca.fit_transform(mat)
        prefix = step.get("prefix", "pca")
        for d in range(n_components):
            out.columns[f"{prefix}_{d}"] = coords[:, d]
        out.metadata["pca_explained_variance_ratio"] = [float(v) for v in pca.explained_variance_ratio_]
        out.metadata["embedding_source_columns"] = used_cols
        return out

    if ttype == "tsne":
        out = _clone_content(content)
        mat, used_cols = _extract_feature_matrix(content, step.get("columns"))
        mat = _clean_matrix(mat)
        n_samples = mat.shape[0]
        n_components = min(int(step.get("n_components", 2)), 3)
        perplexity = float(step.get("perplexity", 30.0))
        perplexity = max(2.0, min(perplexity, max(2.0, (n_samples - 1) / 3.0)))
        random_state = int(step.get("random_state", 42))
        max_iter = int(step.get("max_iter", step.get("n_iter", 500)))
        learning_rate_raw = step.get("learning_rate", "auto")
        learning_rate: Any = (
            "auto"
            if learning_rate_raw in (None, "", "auto")
            else float(learning_rate_raw)
        )
        metric = str(step.get("metric", "euclidean"))
        early_exaggeration = float(step.get("early_exaggeration", 12.0))
        if cancel_event and cancel_event.is_set():
            raise TransformCancelled("Transform cancelled before t-SNE fit.")
        tsne = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            random_state=random_state,
            max_iter=max_iter,
            init="pca" if (n_samples > n_components and metric == "euclidean") else "random",
            learning_rate=learning_rate,
            metric=metric,
            early_exaggeration=early_exaggeration,
        )
        coords = tsne.fit_transform(mat)
        if cancel_event and cancel_event.is_set():
            raise TransformCancelled("Transform cancelled after t-SNE fit.")
        prefix = step.get("prefix", "tsne")
        for d in range(n_components):
            out.columns[f"{prefix}_{d}"] = coords[:, d]
        out.metadata["tsne_kl_divergence"] = float(getattr(tsne, "kl_divergence_", 0.0))
        out.metadata["embedding_source_columns"] = used_cols
        return out

    if ttype == "umap":
        try:
            import umap  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "UMAP requires optional dependency 'umap-learn'. Install with: pip install 'plotscope[umap]'"
            ) from exc

        out = _clone_content(content)
        mat, used_cols = _extract_feature_matrix(content, step.get("columns"))
        mat = _clean_matrix(mat)
        n_samples = mat.shape[0]
        n_components = min(int(step.get("n_components", 2)), 3)
        n_neighbors = max(2, min(int(step.get("n_neighbors", 15)), n_samples - 1))
        min_dist = float(step.get("min_dist", 0.1))
        metric = str(step.get("metric", "euclidean"))
        spread = float(step.get("spread", 1.0))
        random_state = int(step.get("random_state", 42))
        if cancel_event and cancel_event.is_set():
            raise TransformCancelled("Transform cancelled before UMAP fit.")
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            spread=spread,
            random_state=random_state,
        )
        coords = reducer.fit_transform(mat)
        if cancel_event and cancel_event.is_set():
            raise TransformCancelled("Transform cancelled after UMAP fit.")
        prefix = step.get("prefix", "umap")
        for d in range(n_components):
            out.columns[f"{prefix}_{d}"] = np.asarray(coords[:, d], dtype=np.float64)
        out.metadata["embedding_source_columns"] = used_cols
        return out

    if ttype == "anchormap":
        try:
            from anchormap import AnchorMap  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "AnchorMap requires optional dependency 'anchormap'. Install with: pip install 'plotscope[anchormap]'"
            ) from exc

        out = _clone_content(content)
        mat, used_cols = _extract_feature_matrix(content, step.get("columns"))
        mat = _clean_matrix(mat).astype(np.float32, copy=False)
        n_samples = mat.shape[0]
        n_components = min(int(step.get("n_components", 2)), 3)
        preset = str(step.get("preset", "default"))
        if preset not in ("default", "global", "local"):
            preset = "default"
        random_state = int(step.get("random_state", 42))

        am_kwargs: dict[str, Any] = {
            "preset": preset,
            "n_components": n_components,
            "random_state": random_state,
            "device": str(step.get("device", "auto")),
            # Default to single-threaded CPU inside threaded API servers to avoid OpenMP/FAISS SIGSEGV on macOS
            "n_jobs": int(step["n_jobs"]) if step.get("n_jobs") is not None else 1,
        }
        if step.get("perplexity") is not None:
            am_kwargs["perplexity"] = max(2.0, min(float(step["perplexity"]), max(2.0, (n_samples - 1) / 3.0)))
        if step.get("n_neighbors") is not None:
            am_kwargs["n_neighbors"] = max(2, min(int(step["n_neighbors"]), n_samples - 1))
        if step.get("local_neighbors") is not None:
            am_kwargs["local_neighbors"] = max(2, min(int(step["local_neighbors"]), n_samples - 1))
        if step.get("local_mix") is not None:
            am_kwargs["local_mix"] = float(step["local_mix"])
        if step.get("n_iter") is not None:
            am_kwargs["n_iter"] = max(50, int(step["n_iter"]))
        if step.get("global_weight") is not None:
            am_kwargs["global_weight"] = float(step["global_weight"])
        if step.get("global_target") in ("test", "auto", "euclidean", "geodesic"):
            am_kwargs["global_target"] = step["global_target"]

        if cancel_event and cancel_event.is_set():
            raise TransformCancelled("Transform cancelled before AnchorMap fit.")
        reducer = AnchorMap(**am_kwargs)
        coords = reducer.fit_transform(mat)
        if cancel_event and cancel_event.is_set():
            raise TransformCancelled("Transform cancelled after AnchorMap fit.")
        prefix = step.get("prefix", "anchormap")
        for d in range(n_components):
            out.columns[f"{prefix}_{d}"] = np.asarray(coords[:, d], dtype=np.float64)
        if hasattr(reducer, "info_") and isinstance(reducer.info_, dict):
            out.metadata["anchormap_info"] = reducer.info_
        out.metadata["embedding_source_columns"] = used_cols
        return out

    raise ValueError(f"Unsupported transform type: '{ttype}'")


def concat_datasets_for_joint_embedding(
    dataset_manager: DatasetManager,
    dataset_ids: list[str],
    feature_col: str | list[str] | None = None,
) -> DatasetContent:
    """Concatenate multiple datasets into a single DatasetContent for joint PCA/t-SNE/UMAP.

    Preserves `_source_dataset_id`, `_source_dataset_name`, and `_original_sample_id` per point
    so selections in the joint embedding space map back cleanly to each original dataset.
    """
    all_mats: list[np.ndarray] = []
    src_ids: list[str] = []
    src_names: list[str] = []
    orig_sids: list[int] = []
    shared_cols: set[str] | None = None
    entries = [dataset_manager.get(did) for did in dataset_ids]

    for entry in entries:
        c_keys = set(entry.content.columns.keys())
        shared_cols = c_keys if shared_cols is None else (shared_cols & c_keys)

    col_buckets: dict[str, list[np.ndarray]] = {c: [] for c in sorted(shared_cols or [])}

    for entry in entries:
        c = entry.content
        mat, _ = _extract_feature_matrix(c, feature_col)
        all_mats.append(mat)
        n = mat.shape[0]
        src_ids.extend([entry.dataset_id] * n)
        src_names.extend([entry.name] * n)
        orig_sids.extend([int(s) for s in c.sample_ids[:n]])
        for col in col_buckets:
            col_buckets[col].append(c.columns[col][:n])

    # Validate feature dimension match
    dims = {m.shape[1] for m in all_mats}
    if len(dims) != 1:
        raise ValueError(f"Cannot embed datasets jointly: mismatched feature dimensions {dims}.")

    joint_mat = np.vstack(all_mats)
    columns: dict[str, np.ndarray] = {
        "_source_dataset_id": np.array(src_ids, dtype=object),
        "dataset": np.array(src_names, dtype=object),
        "_original_sample_id": np.array(orig_sids, dtype=np.int64),
    }
    for col, parts in col_buckets.items():
        try:
            columns[col] = np.concatenate(parts)
        except Exception:
            columns[col] = np.concatenate([p.astype(object) for p in parts])

    return DatasetContent(
        columns=columns,
        arrays={"features": joint_mat},
        format="joint_embedding_input",
        sample_ids=np.arange(joint_mat.shape[0], dtype=np.int64),
        metadata={"joint_source_dataset_ids": list(dataset_ids)},
    )


@dataclass
class TransformJob:
    job_id: str
    dataset_id: str
    steps: list[dict[str, Any]]
    status: str = "pending"  # pending | running | completed | failed | cancelled
    progress: float = 0.0
    message: str = ""
    derived_dataset_id: str | None = None
    provenance: dict[str, Any] | None = None
    error: str | None = None
    cache_hit: bool = False
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "dataset_id": self.dataset_id,
            "steps": self.steps,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "derived_dataset_id": self.derived_dataset_id,
            "provenance": self.provenance,
            "error": self.error,
            "cache_hit": self.cache_hit,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


class TransformManager:
    SUPPORTED_TRANSFORMS = (
        "filter",
        "group",
        "sort",
        "aggregate",
        "normalize",
        "standardize",
        "moving_average",
        "diff",
        "resample",
        "fft",
        "psd",
        "pca",
        "tsne",
        "umap",
        "anchormap",
    )

    def __init__(
        self,
        dataset_manager: DatasetManager,
        *,
        max_workers: int = 2,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.dataset_manager = dataset_manager
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="rviz-tf")
        self._jobs: dict[str, TransformJob] = {}
        self._cache: dict[str, str] = {}  # cache_key -> derived_dataset_id
        self._lock = threading.Lock()
        self._on_progress = on_progress

    def set_progress_callback(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._on_progress = cb

    def _make_cache_key(self, dataset_id: str, revision: int, steps: list[dict[str, Any]], extra_ids: list[str] | None = None) -> str:
        payload = {
            "dataset_id": dataset_id,
            "revision": revision,
            "extra_ids": extra_ids or [],
            "steps": steps,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def run_pipeline(
        self,
        dataset_id: str,
        steps: list[dict[str, Any]],
        *,
        async_mode: bool = False,
        extra_dataset_ids: list[str] | None = None,
    ) -> TransformJob:
        entry = self.dataset_manager.get(dataset_id)
        revs = [entry.revision] + [
            self.dataset_manager.get(eid).revision for eid in (extra_dataset_ids or [])
        ]
        cache_key = self._make_cache_key(
            dataset_id, sum(revs), steps, extra_ids=extra_dataset_ids
        )

        with self._lock:
            cached_did = self._cache.get(cache_key)
        if cached_did and cached_did in self.dataset_manager._datasets:
            cached_entry = self.dataset_manager.get(cached_did)
            job = TransformJob(
                job_id=f"tf_{uuid.uuid4().hex[:10]}",
                dataset_id=dataset_id,
                steps=steps,
                status="completed",
                progress=1.0,
                message="Loaded from transform cache.",
                derived_dataset_id=cached_did,
                provenance=cached_entry.provenance,
                cache_hit=True,
                completed_at=time.time(),
            )
            self._jobs[job.job_id] = job
            return job

        job = TransformJob(
            job_id=f"tf_{uuid.uuid4().hex[:10]}",
            dataset_id=dataset_id,
            steps=steps,
            status="pending",
            progress=0.0,
            message="Queued",
        )
        self._jobs[job.job_id] = job

        if async_mode:
            self._executor.submit(self._execute_job, job, cache_key, extra_dataset_ids)
        else:
            self._execute_job(job, cache_key, extra_dataset_ids)
        return job

    def _emit(self, job: TransformJob) -> None:
        if self._on_progress:
            try:
                self._on_progress(job.to_dict())
            except Exception:
                pass

    def _execute_job(
        self,
        job: TransformJob,
        cache_key: str,
        extra_dataset_ids: list[str] | None = None,
    ) -> None:
        job.status = "running"
        job.progress = 0.05
        job.message = "Starting transform pipeline"
        self._emit(job)

        try:
            if extra_dataset_ids:
                all_ids = [job.dataset_id] + list(extra_dataset_ids)
                feat_col = None
                for st in job.steps:
                    if st.get("type") in ("pca", "tsne", "umap") and "columns" in st:
                        feat_col = st["columns"]
                        break
                current = concat_datasets_for_joint_embedding(
                    self.dataset_manager, all_ids, feature_col=feat_col
                )
            else:
                current = self.dataset_manager.get(job.dataset_id).content

            n_steps = max(1, len(job.steps))
            random_states: list[Any] = []
            for idx, step in enumerate(job.steps):
                if job.cancel_event.is_set():
                    raise TransformCancelled("Transform cancelled.")
                if "random_state" in step:
                    random_states.append(step["random_state"])
                job.message = f"Running step {idx + 1}/{n_steps}: {step.get('type')}"
                job.progress = round(0.1 + 0.8 * (idx / n_steps), 3)
                self._emit(job)
                current = _apply_step(current, step, cancel_event=job.cancel_event)

            source_entry = self.dataset_manager.get(job.dataset_id)
            provenance = {
                "source_dataset_id": job.dataset_id,
                "extra_source_dataset_ids": extra_dataset_ids or [],
                "source_path": str(source_entry.source_path) if source_entry.source_path else None,
                "source_revision": source_entry.revision,
                "steps": job.steps,
                "random_states": random_states,
                "library_versions": _library_versions(),
                "cache_key": cache_key,
                "created_at": time.time(),
            }
            step_label = "_".join(str(s.get("type", "tf")) for s in job.steps[:3])
            derived_entry = self.dataset_manager.register_derived(
                current,
                name=f"{source_entry.name}:{step_label}",
                dataset_id=f"tf_{cache_key[:12]}",
                provenance=provenance,
            )
            with self._lock:
                self._cache[cache_key] = derived_entry.dataset_id
            job.derived_dataset_id = derived_entry.dataset_id
            job.provenance = provenance
            job.status = "completed"
            job.progress = 1.0
            job.message = "Completed"
            job.completed_at = time.time()
            self._emit(job)
        except TransformCancelled as exc:
            job.status = "cancelled"
            job.message = str(exc)
            job.completed_at = time.time()
            self._emit(job)
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.message = f"Failed: {exc}"
            job.completed_at = time.time()
            self._emit(job)

    def get_job(self, job_id: str) -> TransformJob:
        if job_id not in self._jobs:
            raise KeyError(f"Transform job not found: '{job_id}'")
        return self._jobs[job_id]

    def cancel_job(self, job_id: str) -> TransformJob:
        job = self.get_job(job_id)
        job.cancel_event.set()
        if job.status in ("pending", "running"):
            job.status = "cancelled"
            job.message = "Cancellation requested"
            job.completed_at = time.time()
            self._emit(job)
        return job

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
