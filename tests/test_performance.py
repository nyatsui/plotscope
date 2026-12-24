"""Performance benchmarks for 100k and 1M point time-series datasets + spike preservation."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from plotscope.config import ServerConfig
from plotscope.datasets import DatasetManager, downsample_lttb, downsample_minmax_envelope
from plotscope.plots import PlotManager
from plotscope.security import SecurityManager
from plotscope.transforms import TransformManager


def test_spike_preservation_in_minmax_envelope():
    n = 100_000
    x = np.linspace(0, 100, n)
    y = np.sin(x)
    # Inject sharp positive & negative anomaly spikes
    y[33_333] = 42.5
    y[77_777] = -39.2
    idx = downsample_minmax_envelope(x, y, max_points=4000)
    assert len(idx) <= 4002
    assert 33_333 in idx, "Positive anomaly spike lost during downsampling!"
    assert 77_777 in idx, "Negative anomaly spike lost during downsampling!"

    idx_lttb = downsample_lttb(x, y, max_points=2000)
    assert len(idx_lttb) == 2000


def test_performance_100k_and_1m_points(tmp_path: Path):
    results = {}
    for n in (100_000, 1_000_000):
        t = np.linspace(0.0, 1000.0, n, dtype=np.float64)
        sig = np.sin(0.1 * t) + 0.05 * np.cos(1.7 * t)
        sig[n // 2] = 15.0  # Spike

        npy_path = tmp_path / f"ts_{n}.npy"
        np.save(npy_path, np.column_stack([t, sig]))

        cfg = ServerConfig(workspace_roots=[tmp_path])
        dm = DatasetManager(SecurityManager(cfg))
        tm = TransformManager(dm)
        pm = PlotManager(dm, tm)

        tracemalloc.start()
        t0 = time.perf_counter()
        entry = dm.register_file(npy_path)
        load_ms = (time.perf_counter() - t0) * 1000.0

        pm.create({"plot_id": f"p_{n}", "dataset_id": entry.dataset_id, "type": "line", "x": "col_0", "y": "col_1"})

        t1 = time.perf_counter()
        rendered = pm.render(f"p_{n}", max_points=4000)
        render_ms = (time.perf_counter() - t1) * 1000.0
        payload_bytes = len(json.dumps(rendered.to_dict()).encode("utf-8"))

        # Simulate zoom-in viewport refetch (1% window)
        t2 = time.perf_counter()
        zoomed = pm.render(f"p_{n}", x_min=495.0, x_max=505.0, max_points=4000)
        zoom_ms = (time.perf_counter() - t2) * 1000.0

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert rendered.downsampled is True
        assert 15.0 in rendered.traces[0]["y"], f"Spike missing in {n}-pt rendered output!"
        assert payload_bytes < 500_000, f"Payload too large: {payload_bytes} bytes"
        assert len(zoomed.traces[0]["x"]) <= 4004

        results[n] = {
            "load_ms": round(load_ms, 2),
            "render_downsample_ms": round(render_ms, 2),
            "zoom_refetch_ms": round(zoom_ms, 2),
            "payload_kb": round(payload_bytes / 1024.0, 1),
            "peak_mem_mb": round(peak_bytes / (1024 * 1024), 2),
        }
        tm.shutdown()

    # Print benchmark table for visibility with `pytest -s`
    print("\nPERFORMANCE_BENCHMARKS:", json.dumps(results, indent=2))
    assert results[100_000]["render_downsample_ms"] < 500.0
    assert results[1_000_000]["render_downsample_ms"] < 2000.0
