"""Tests for Layer 3 Data Transforms, provenance, caching, cancellation & sample_id preservation."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from plotscope.config import ServerConfig
from plotscope.datasets import DatasetManager
from plotscope.security import SecurityManager
from plotscope.transforms import TransformManager


def _setup(tmp_path: Path):
    dm = DatasetManager(SecurityManager(ServerConfig(workspace_roots=[tmp_path])))
    tm = TransformManager(dm, max_workers=2)
    return dm, tm


def test_numeric_transforms_pipeline_and_immutability(tmp_path: Path):
    dm, tm = _setup(tmp_path)
    t = np.linspace(0, 2.0, 200)
    sig = np.sin(2 * np.pi * 5.0 * t) + 0.5 * np.sin(2 * np.pi * 12.0 * t)
    csv_f = tmp_path / "sig.csv"
    lines = ["timestamp,val,group"] + [f"{ti:.4f},{vi:.5f},{'A' if i < 100 else 'B'}" for i, (ti, vi) in enumerate(zip(t, sig))]
    csv_f.write_text("\n".join(lines) + "\n")
    entry = dm.register_file(csv_f)
    orig_copy = entry.content.columns["val"].copy()

    # Composable pipeline: filter -> moving_average -> diff -> standardize -> normalize -> sort
    job = tm.run_pipeline(
        entry.dataset_id,
        [
            {"type": "filter", "conditions": [{"column": "group", "op": "==", "value": "A"}]},
            {"type": "moving_average", "columns": ["val"], "window": 5},
            {"type": "diff", "columns": ["val"], "wrt": "timestamp"},
            {"type": "standardize", "columns": ["val"], "suffix": "_std"},
            {"type": "normalize", "columns": ["val"], "method": "minmax", "suffix": "_norm"},
            {"type": "sort", "by": "timestamp", "ascending": False},
        ],
    )
    assert job.status == "completed"
    assert job.provenance is not None
    assert job.provenance["source_dataset_id"] == entry.dataset_id
    assert "numpy" in job.provenance["library_versions"]
    derived = dm.get(job.derived_dataset_id)
    assert derived.content.row_count == 100
    assert "val_ma5" in derived.content.columns
    assert "val_diff" in derived.content.columns
    assert np.isclose(np.min(derived.content.columns["val_norm"]), 0.0)
    assert np.isclose(np.max(derived.content.columns["val_norm"]), 1.0)
    # Original dataset must remain completely untouched
    assert np.array_equal(entry.content.columns["val"], orig_copy)

    # Cache hit on identical request
    job2 = tm.run_pipeline(
        entry.dataset_id,
        [
            {"type": "filter", "conditions": [{"column": "group", "op": "==", "value": "A"}]},
            {"type": "moving_average", "columns": ["val"], "window": 5},
            {"type": "diff", "columns": ["val"], "wrt": "timestamp"},
            {"type": "standardize", "columns": ["val"], "suffix": "_std"},
            {"type": "normalize", "columns": ["val"], "method": "minmax", "suffix": "_norm"},
            {"type": "sort", "by": "timestamp", "ascending": False},
        ],
    )
    assert job2.cache_hit is True
    assert job2.derived_dataset_id == job.derived_dataset_id

    # Group/aggregate, resample, FFT, PSD
    agg = tm.run_pipeline(entry.dataset_id, [{"type": "aggregate", "by": "group", "aggs": {"val": ["mean", "std"]}}])
    assert dm.get(agg.derived_dataset_id).content.row_count == 2

    resamp = tm.run_pipeline(entry.dataset_id, [{"type": "resample", "x_col": "timestamp", "n_points": 50}])
    assert dm.get(resamp.derived_dataset_id).content.row_count == 50

    fft_job = tm.run_pipeline(entry.dataset_id, [{"type": "fft", "column": "val"}])
    fft_c = dm.get(fft_job.derived_dataset_id).content
    peak_freq = float(fft_c.columns["frequency"][int(np.argmax(fft_c.columns["magnitude"]))])
    assert abs(peak_freq - 5.0) < 0.7

    psd_job = tm.run_pipeline(entry.dataset_id, [{"type": "psd", "column": "val", "nperseg": 64}])
    assert "psd_db" in dm.get(psd_job.derived_dataset_id).content.columns
    tm.shutdown()


def test_embedding_sample_id_preservation_and_joint_space(tmp_path: Path):
    dm, tm = _setup(tmp_path)
    rng = np.random.default_rng(1)
    f1 = tmp_path / "d1.npz"
    f2 = tmp_path / "d2.npz"
    np.savez(f1, features=rng.normal(0, 1, (30, 12)), label=np.array(["x"] * 15 + ["y"] * 15), sample_id=np.arange(100, 130))
    np.savez(f2, features=rng.normal(2, 1, (20, 12)), label=np.array(["x"] * 10 + ["y"] * 10), sample_id=np.arange(200, 220))
    e1 = dm.register_file(f1)
    e2 = dm.register_file(f2)

    for method in ("pca", "tsne", "umap", "anchormap"):
        step = {"type": method, "columns": "features", "n_components": 2, "random_state": 42}
        if method == "tsne":
            step["perplexity"] = 8
            step["max_iter"] = 250
            step["metric"] = "cosine"
        elif method == "umap":
            step["metric"] = "cosine"
            step["spread"] = 1.2
        elif method == "anchormap":
            step["preset"] = "global"
            step["n_iter"] = 120
        job = tm.run_pipeline(e1.dataset_id, [step])
        assert job.status == "completed", job.error
        dc = dm.get(job.derived_dataset_id).content
        assert f"{method}_0" in dc.columns and f"{method}_1" in dc.columns
        # Exact original sample IDs preserved!
        assert list(dc.sample_ids) == list(range(100, 130))
        # Drill-down resolves back to original raw dataset
        back = dm.resolve_original_rows(job.derived_dataset_id, [100, 115])
        assert back["source_dataset_id"] == e1.dataset_id
        assert [r["_sample_id"] for r in back["rows"]] == [100, 115]
        assert back["rows"][0]["label"] == "x"
        assert back["rows"][1]["label"] == "y"

    # Joint multi-dataset embedding maps back to BOTH original datasets
    joint = tm.run_pipeline(
        e1.dataset_id,
        [{"type": "pca", "columns": "features", "n_components": 2, "random_state": 42}],
        extra_dataset_ids=[e2.dataset_id],
    )
    assert joint.status == "completed"
    jc = dm.get(joint.derived_dataset_id).content
    assert jc.row_count == 50
    back_joint = dm.resolve_original_rows(joint.derived_dataset_id, [0, 35])
    assert back_joint["joint_sources"] is True
    assert back_joint["rows"][0]["_source_dataset_id"] == e1.dataset_id
    assert back_joint["rows"][0]["_sample_id"] == 100
    assert back_joint["rows"][1]["_source_dataset_id"] == e2.dataset_id
    assert back_joint["rows"][1]["_sample_id"] == 205
    tm.shutdown()


def test_async_transform_and_cancellation(tmp_path: Path):
    dm, tm = _setup(tmp_path)
    npz_f = tmp_path / "big.npz"
    np.savez(npz_f, features=np.random.randn(120, 16))
    e = dm.register_file(npz_f)

    job = tm.run_pipeline(
        e.dataset_id,
        [{"type": "tsne", "columns": "features", "n_components": 2, "perplexity": 15, "max_iter": 250}],
        async_mode=True,
    )
    cancelled = tm.cancel_job(job.job_id)
    assert cancelled.status == "cancelled"

    # Non-cancelled async job completes cleanly
    job_ok = tm.run_pipeline(
        e.dataset_id,
        [{"type": "pca", "columns": "features", "n_components": 2}],
        async_mode=True,
    )
    deadline = time.time() + 10.0
    while time.time() < deadline and tm.get_job(job_ok.job_id).status in ("pending", "running"):
        time.sleep(0.02)
    assert tm.get_job(job_ok.job_id).status == "completed"
    tm.shutdown()
