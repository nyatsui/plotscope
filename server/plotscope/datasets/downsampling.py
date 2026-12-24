"""Server-side viewport slicing and spike-preserving downsampling (Min-Max Envelope & LTTB)."""

from __future__ import annotations

import numpy as np


def viewport_indices(
    x: np.ndarray,
    x_min: float | None = None,
    x_max: float | None = None,
) -> np.ndarray:
    """Return integer indices of rows falling within [x_min, x_max] (with 1-point margin)."""
    n = len(x)
    if n == 0 or (x_min is None and x_max is None):
        return np.arange(n, dtype=np.int64)

    if not np.issubdtype(x.dtype, np.number):
        return np.arange(n, dtype=np.int64)

    mask = np.ones(n, dtype=bool)
    if x_min is not None:
        mask &= x >= x_min
    if x_max is not None:
        mask &= x <= x_max
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return idx
    # Include 1 neighbor point on each side so lines don't clip at viewport edges
    lo = max(0, int(idx[0]) - 1)
    hi = min(n - 1, int(idx[-1]) + 1)
    if lo < idx[0]:
        idx = np.concatenate(([lo], idx))
    if hi > idx[-1]:
        idx = np.concatenate((idx, [hi]))
    return idx.astype(np.int64, copy=False)


def downsample_minmax_envelope(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 4000,
) -> np.ndarray:
    """Spike-preserving Min-Max Envelope downsampling.

    Divides the data into `max_points // 2` buckets and selects both the local minimum
    and local maximum of each bucket in original index order, guaranteeing that spikes
    and anomalies are never dropped.
    """
    n = len(y)
    if n <= max_points or max_points < 4:
        return np.arange(n, dtype=np.int64)

    y_float = np.asarray(y, dtype=np.float64)
    n_buckets = max(1, (max_points - 2) // 2)

    # Always preserve first and last points
    interior_n = n - 2
    bucket_edges = np.linspace(1, n - 1, n_buckets + 1, dtype=np.int64)

    selected: list[int] = [0]
    for b in range(n_buckets):
        start = int(bucket_edges[b])
        end = int(bucket_edges[b + 1])
        if end <= start:
            continue
        seg = y_float[start:end]
        finite = np.isfinite(seg)
        if not finite.any():
            selected.append(start)
            continue
        if finite.all():
            i_min = start + int(np.argmin(seg))
            i_max = start + int(np.argmax(seg))
        else:
            valid_pos = np.flatnonzero(finite)
            valid_vals = seg[valid_pos]
            i_min = start + int(valid_pos[int(np.argmin(valid_vals))])
            i_max = start + int(valid_pos[int(np.argmax(valid_vals))])
        if i_min == i_max:
            selected.append(i_min)
        elif i_min < i_max:
            selected.append(i_min)
            selected.append(i_max)
        else:
            selected.append(i_max)
            selected.append(i_min)
    selected.append(n - 1)
    # Remove any duplicate adjacent indices while preserving order
    arr = np.asarray(selected, dtype=np.int64)
    if len(arr) > 1:
        keep = np.ones(len(arr), dtype=bool)
        keep[1:] = arr[1:] != arr[:-1]
        arr = arr[keep]
    return arr


def downsample_lttb(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 4000,
) -> np.ndarray:
    """Largest-Triangle-Three-Buckets (LTTB) downsampling preserving visual shape."""
    n = len(y)
    if n <= max_points or max_points < 3:
        return np.arange(n, dtype=np.int64)

    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    # Replace NaNs with interpolated/zero values for area calculation only
    yf_safe = np.where(np.isfinite(yf), yf, 0.0)
    xf_safe = np.where(np.isfinite(xf), xf, np.arange(n, dtype=np.float64))

    out = np.empty(max_points, dtype=np.int64)
    out[0] = 0
    out[-1] = n - 1

    bucket_size = (n - 2) / (max_points - 2)
    a = 0
    for i in range(max_points - 2):
        # Compute average point for next bucket
        avg_start = int(np.floor((i + 1) * bucket_size)) + 1
        avg_end = int(np.floor((i + 2) * bucket_size)) + 1
        avg_end = min(avg_end, n)
        if avg_end <= avg_start:
            avg_x = xf_safe[min(avg_start, n - 1)]
            avg_y = yf_safe[min(avg_start, n - 1)]
        else:
            avg_x = float(np.mean(xf_safe[avg_start:avg_end]))
            avg_y = float(np.mean(yf_safe[avg_start:avg_end]))

        range_start = int(np.floor(i * bucket_size)) + 1
        range_end = int(np.floor((i + 1) * bucket_size)) + 1
        range_end = min(range_end, n - 1)
        if range_end <= range_start:
            out[i + 1] = range_start
            a = range_start
            continue

        ax = xf_safe[a]
        ay = yf_safe[a]
        xs = xf_safe[range_start:range_end]
        ys = yf_safe[range_start:range_end]
        # Triangle area * 2 (vectorized)
        areas = np.abs((ax - avg_x) * (ys - ay) - (ax - xs) * (avg_y - ay))
        best_offset = int(np.argmax(areas))
        a = range_start + best_offset
        out[i + 1] = a

    return out


def select_downsampled_indices(
    x: np.ndarray,
    y_arrays: list[np.ndarray],
    *,
    method: str = "minmax",
    max_points: int = 4000,
) -> tuple[np.ndarray, bool]:
    """Downsample across one or more Y series sharing X, returning union of indices."""
    n = len(x)
    if method == "none" or n <= max_points or not y_arrays:
        return np.arange(n, dtype=np.int64), False

    if len(y_arrays) == 1:
        y0 = y_arrays[0]
        if method == "lttb":
            return downsample_lttb(x, y0, max_points=max_points), True
        return downsample_minmax_envelope(x, y0, max_points=max_points), True

    # Multiple Y columns: allocate budget per series and union sorted indices
    per_series = max(64, max_points // len(y_arrays))
    parts: list[np.ndarray] = []
    for y in y_arrays:
        if method == "lttb":
            parts.append(downsample_lttb(x, y, max_points=per_series))
        else:
            parts.append(downsample_minmax_envelope(x, y, max_points=per_series))
    merged = np.unique(np.concatenate(parts))
    return merged, True
