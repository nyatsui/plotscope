"""Auto Mode: Heuristic plot suggestion engine with explicit reasoning & candidates."""

from __future__ import annotations

from typing import Any

import numpy as np

from plotscope.datasets.manager import DatasetEntry


def suggest_plots(entry: DatasetEntry) -> dict[str, Any]:
    """Inspect dataset schema & shapes and return ranked plot candidates with reasons.

    Never silently transforms high-dimensional arrays; instead returns explicit
    transform candidates (PCA, t-SNE, UMAP) for the user or agent to choose.
    """
    c = entry.content
    num_cols = c.numeric_columns()
    cat_cols = c.categorical_columns()
    col_lower = {col.lower(): col for col in c.column_names}
    suggestions: list[dict[str, Any]] = []

    def _add(
        *,
        title: str,
        plot_type: str,
        confidence: float,
        reason: str,
        spec: dict[str, Any],
    ) -> None:
        base_spec = {
            "schema_version": 1,
            "dataset_id": entry.dataset_id,
            "type": plot_type,
            "title": title,
            **spec,
        }
        suggestions.append(
            {
                "title": title,
                "plot_type": plot_type,
                "confidence": round(confidence, 2),
                "reason": reason,
                "spec": base_spec,
            }
        )

    # 1. High-dimensional feature matrices (never auto-transform silently!)
    color_col_default = next(
        (col_lower[k] for k in ("label", "digit", "class", "target", "dataset", "cluster", "category", "experiment", "group") if k in col_lower),
        cat_cols[0] if cat_cols else None,
    )

    def _add_embedding_candidates(source_label: str, columns_spec: str | list[str], dim: int, base_conf: float) -> None:
        _add(
            title=f"AnchorMap Projection of {source_label} ({dim}D -> 2D)",
            plot_type="embedding",
            confidence=base_conf,
            reason=f"Detected {dim}D features ({source_label}). AnchorMap preserves both local t-SNE-grade clusters and global PCA-like layout without mutating raw data.",
            spec={
                "transform": {"type": "anchormap", "columns": columns_spec, "n_components": 2, "preset": "default", "random_state": 42},
                "x": "anchormap_0",
                "y": "anchormap_1",
                "color": color_col_default,
                "interaction": {"dragmode": "lasso"},
            },
        )
        _add(
            title=f"PCA Projection of {source_label} ({dim}D -> 2D)",
            plot_type="embedding",
            confidence=round(base_conf - 0.01, 2),
            reason=f"Detected high-dimensional features ({source_label}, {dim}D). Proposing explicit PCA (fast linear baseline) without modifying raw data.",
            spec={
                "transform": {"type": "pca", "columns": columns_spec, "n_components": 2, "random_state": 42},
                "x": "pca_0",
                "y": "pca_1",
                "color": color_col_default,
                "interaction": {"dragmode": "lasso"},
            },
        )
        _add(
            title=f"t-SNE Projection of {source_label} ({dim}D -> 2D)",
            plot_type="embedding",
            confidence=round(base_conf - 0.03, 2),
            reason=f"High-dimensional features ({source_label}, {dim}D) are well-suited for nonlinear local cluster inspection via t-SNE.",
            spec={
                "transform": {"type": "tsne", "columns": columns_spec, "n_components": 2, "perplexity": 30, "random_state": 42},
                "x": "tsne_0",
                "y": "tsne_1",
                "color": color_col_default,
                "interaction": {"dragmode": "lasso"},
            },
        )
        _add(
            title=f"UMAP Projection of {source_label} ({dim}D -> 2D)",
            plot_type="embedding",
            confidence=round(base_conf - 0.04, 2),
            reason=f"High-dimensional features ({source_label}, {dim}D) can be embedded with UMAP to preserve both local clusters and global topology.",
            spec={
                "transform": {"type": "umap", "columns": columns_spec, "n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "random_state": 42},
                "x": "umap_0",
                "y": "umap_1",
                "color": color_col_default,
                "interaction": {"dragmode": "lasso"},
            },
        )

    for arr_name, arr in c.arrays.items():
        if arr.ndim == 2 and arr.shape[1] > 3:
            _add_embedding_candidates(f"'{arr_name}'", arr_name, int(arr.shape[1]), 0.94)
        elif arr.ndim > 2:
            suggestions.append(
                {
                    "title": f"High-Rank Tensor '{arr_name}' (shape {list(arr.shape)})",
                    "plot_type": "table",
                    "confidence": 0.5,
                    "reason": f"Array '{arr_name}' has rank {arr.ndim} (shape {list(arr.shape)}). No silent reshaping performed; inspect metadata or supply an explicit reduction transform.",
                    "spec": {
                        "schema_version": 1,
                        "dataset_id": entry.dataset_id,
                        "type": "table",
                        "title": f"Inspect {entry.name}",
                    },
                }
            )

    # Wide tabular feature datasets (e.g. MNIST CSV / tabular feature sets with >=6 numeric feature cols)
    # Never outrank time-series/sensor plots when a timestamp or IMU/sensor channels are present,
    # and keep heavy nonlinear embeddings below fast plots on very large tables (>10k rows).
    sensor_tokens = ("acc", "gyr", "gyro", "mag", "imu", "vel", "pos", "quat", "rpy", "euler", "temp")
    looks_like_sensor_ts = bool(c.timestamp_col) or any(
        any(tok in col.lower() for tok in sensor_tokens) for col in num_cols
    )
    tabular_feat_cols = [
        col for col in num_cols
        if col != c.timestamp_col and col != color_col_default
        and col.lower() not in ("index", "id", "_sample_id", "label", "digit", "class", "seed", "epoch", "step")
    ]
    if not c.arrays and len(tabular_feat_cols) >= 6 and c.row_count >= 10:
        if looks_like_sensor_ts or c.row_count > 10_000:
            # Offer PCA only as a secondary fast option; avoid auto-running heavy nonlinear embeddings on 100k+ sensor rows
            _add(
                title=f"PCA Projection of numeric features ({len(tabular_feat_cols)}D -> 2D)",
                plot_type="embedding",
                confidence=0.62,
                reason=f"Detected {len(tabular_feat_cols)} numeric columns ({c.row_count} rows). Offering fast PCA as an optional view without modifying raw data.",
                spec={
                    "transform": {"type": "pca", "columns": tabular_feat_cols, "n_components": 2, "random_state": 42},
                    "x": "pca_0",
                    "y": "pca_1",
                    "color": color_col_default,
                    "interaction": {"dragmode": "lasso"},
                },
            )
        else:
            _add_embedding_candidates("numeric features", tabular_feat_cols, len(tabular_feat_cols), 0.86)

    # 2. Training / Learning curve (epoch/step + loss/metric)
    step_col = next((col_lower[k] for k in ("epoch", "step", "iteration", "iter") if k in col_lower), None)
    loss_cols = [col for col in num_cols if any(tok in col.lower() for tok in ("loss", "err", "mse", "rmse", "mae"))]
    metric_cols = [col for col in num_cols if any(tok in col.lower() for tok in ("acc", "f1", "auc", "iou", "bleu", "psnr", "score"))]
    exp_col = next((col_lower[k] for k in ("experiment", "model", "run", "method", "arch") if k in col_lower), None)
    seed_col = next((col_lower[k] for k in ("seed", "trial", "fold") if k in col_lower), None)

    if step_col and (loss_cols or metric_cols):
        y_cols = loss_cols[:4] if loss_cols else metric_cols[:4]
        # Suggest log scale if all values positive and range spans > 5x
        y_scale = "linear"
        if loss_cols:
            vals = np.asarray(c.columns[loss_cols[0]], dtype=np.float64)
            pos = vals[np.isfinite(vals) & (vals > 0)]
            if len(pos) > 0 and len(pos) == int(np.isfinite(vals).sum()):
                if float(np.max(pos)) / max(float(np.min(pos)), 1e-12) >= 5.0:
                    y_scale = "log"

        if exp_col or seed_col:
            _add(
                title=f"Learning Curve ({y_cols[0]} vs {step_col})",
                plot_type="learning_curve",
                confidence=0.95,
                reason=f"Detected training step column '{step_col}', metric '{y_cols[0]}', and experiment/seed grouping ('{exp_col or seed_col}'). Suggesting mean ± std learning curve.",
                spec={
                    "x": step_col,
                    "y": y_cols[0],
                    "group": exp_col or seed_col,
                    "axis_scale": {"y": y_scale},
                },
            )
        _add(
            title=f"Training Metrics vs {step_col}",
            plot_type="line",
            confidence=0.90,
            reason=f"Detected '{step_col}' with loss/metric columns {y_cols}.",
            spec={
                "x": step_col,
                "y": y_cols,
                "group": exp_col,
                "axis_scale": {"y": y_scale},
            },
        )

    # 3. 3D Trajectory / 3D Scatter (x, y, z)
    has_x = "x" in col_lower or "pos_x" in col_lower or "tx" in col_lower
    has_y = "y" in col_lower or "pos_y" in col_lower or "ty" in col_lower
    has_z = "z" in col_lower or "pos_z" in col_lower or "tz" in col_lower
    x_coord = col_lower.get("x") or col_lower.get("pos_x") or col_lower.get("tx")
    y_coord = col_lower.get("y") or col_lower.get("pos_y") or col_lower.get("ty")
    z_coord = col_lower.get("z") or col_lower.get("pos_z") or col_lower.get("tz")

    if has_x and has_y and has_z:
        _add(
            title=f"3D Trajectory ({x_coord}, {y_coord}, {z_coord})",
            plot_type="trajectory_3d",
            confidence=0.92 if c.timestamp_col else 0.82,
            reason=f"Detected 3D spatial coordinates ({x_coord}, {y_coord}, {z_coord})"
            + (f" with timestamp '{c.timestamp_col}'." if c.timestamp_col else "."),
            spec={"x": x_coord, "y": y_coord, "z": z_coord, "timestamp_col": c.timestamp_col},
        )
        _add(
            title=f"3D Scatter ({x_coord}, {y_coord}, {z_coord})",
            plot_type="scatter_3d",
            confidence=0.78,
            reason=f"Detected 3D coordinate columns ({x_coord}, {y_coord}, {z_coord}); scatter view highlights point distribution.",
            spec={
                "x": x_coord,
                "y": y_coord,
                "z": z_coord,
                "color": cat_cols[0] if cat_cols else c.timestamp_col,
            },
        )
    elif has_x and has_y:
        _add(
            title=f"2D Trajectory ({x_coord}, {y_coord})",
            plot_type="trajectory_2d",
            confidence=0.90 if c.timestamp_col else 0.78,
            reason=f"Detected 2D coordinates ({x_coord}, {y_coord})"
            + (f" ordered by '{c.timestamp_col}'." if c.timestamp_col else "."),
            spec={"x": x_coord, "y": y_coord, "timestamp_col": c.timestamp_col},
        )
        _add(
            title=f"2D Scatter ({x_coord} vs {y_coord})",
            plot_type="scatter",
            confidence=0.80,
            reason=f"Detected 2D numeric coordinate columns ({x_coord}, {y_coord}).",
            spec={"x": x_coord, "y": y_coord, "color": cat_cols[0] if cat_cols else None},
        )

    # 4. Timestamp + numeric series -> Time series
    if c.timestamp_col:
        ts_y = [col for col in num_cols if col != c.timestamp_col][:6]
        if ts_y:
            _add(
                title=f"Time Series ({', '.join(ts_y[:3])}{'...' if len(ts_y) > 3 else ''})",
                plot_type="synced_timeseries",
                confidence=0.94,
                reason=f"Detected timestamp column '{c.timestamp_col}' paired with {len(ts_y)} numeric signal channel(s).",
                spec={"x": c.timestamp_col, "y": ts_y, "timestamp_col": c.timestamp_col},
            )

    # 5. Pareto Front / DNN Tradeoff metrics
    cost_col = next(
        (col for col in num_cols if any(k in col.lower() for k in ("latency", "time_ms", "flops", "params", "memory", "size_mb"))),
        None,
    )
    perf_col = next(
        (col for col in num_cols if any(k in col.lower() for k in ("accuracy", "acc", "top1", "map", "f1", "score"))),
        None,
    )
    if cost_col and perf_col:
        size_col = next(
            (col for col in num_cols if col not in (cost_col, perf_col) and any(k in col.lower() for k in ("memory", "params", "flops", "size"))),
            None,
        )
        _add(
            title=f"Pareto Front: {perf_col} vs {cost_col}",
            plot_type="pareto_front",
            confidence=0.92,
            reason=f"Detected efficiency metric '{cost_col}' (minimize) and performance metric '{perf_col}' (maximize).",
            spec={
                "x": cost_col,
                "y": perf_col,
                "color": cat_cols[0] if cat_cols else None,
                "size": size_col,
                "pareto_objectives": {"x": "min", "y": "max"},
            },
        )

    # 6. Confusion matrix (pred + true)
    pred_col = next((col for col in c.column_names if any(k in col.lower() for k in ("pred", "y_hat", "yhat"))), None)
    true_col = next((col for col in c.column_names if any(k in col.lower() for k in ("true", "y_true", "target", "ground_truth"))), None)
    if pred_col and true_col:
        _add(
            title=f"Confusion Matrix ({true_col} vs {pred_col})",
            plot_type="confusion_matrix",
            confidence=0.91,
            reason=f"Detected prediction column '{pred_col}' and ground-truth column '{true_col}'.",
            spec={"x": pred_col, "y": true_col},
        )

    # 7. Categorical + numeric -> Bar / Box comparison
    if cat_cols and num_cols:
        cat0 = cat_cols[0]
        num0 = next((col for col in num_cols if col != step_col and col != c.timestamp_col), num_cols[0])
        n_uniq = len(set(str(v) for v in c.columns[cat0]))
        if 1 <= n_uniq <= 30:
            _add(
                title=f"{num0} by {cat0} (Bar Comparison)",
                plot_type="bar",
                confidence=0.76,
                reason=f"Categorical column '{cat0}' ({n_uniq} categories) paired with numeric metric '{num0}'.",
                spec={"x": cat0, "y": num0, "color": cat0},
            )
            if c.row_count > n_uniq * 2:
                _add(
                    title=f"{num0} Distribution by {cat0} (Violin/Box)",
                    plot_type="violin",
                    confidence=0.72,
                    reason=f"Multiple observations per '{cat0}' category allow inspecting full distribution of '{num0}'.",
                    spec={"x": cat0, "y": num0, "color": cat0},
                )

    # 8. Multi-numeric correlation & scatter fallback
    if len(num_cols) >= 3:
        _add(
            title=f"Correlation Matrix ({entry.name})",
            plot_type="correlation_matrix",
            confidence=0.68,
            reason=f"Dataset contains {len(num_cols)} numeric columns; correlation matrix reveals pairwise relationships.",
            spec={},
        )
    if len(num_cols) >= 2 and not any(s["plot_type"] in ("scatter", "pareto_front", "embedding") for s in suggestions):
        _add(
            title=f"Scatter: {num_cols[1]} vs {num_cols[0]}",
            plot_type="scatter",
            confidence=0.65,
            reason=f"Numeric pair ({num_cols[0]}, {num_cols[1]}) available for 2D scatter inspection.",
            spec={"x": num_cols[0], "y": num_cols[1], "color": cat_cols[0] if cat_cols else None},
        )
    if len(num_cols) == 1 and not suggestions:
        _add(
            title=f"Distribution of {num_cols[0]}",
            plot_type="histogram",
            confidence=0.70,
            reason=f"Single numeric column '{num_cols[0]}' detected.",
            spec={"x": num_cols[0]},
        )

    if not suggestions:
        _add(
            title=f"Table View ({entry.name})",
            plot_type="table",
            confidence=0.50,
            reason="No specialized numeric/coordinate pattern matched; showing interactive table.",
            spec={},
        )

    suggestions.sort(key=lambda s: s["confidence"], reverse=True)
    for idx, s in enumerate(suggestions, start=1):
        s["rank"] = idx

    return {
        "dataset_id": entry.dataset_id,
        "name": entry.name,
        "suggestions": suggestions,
    }
