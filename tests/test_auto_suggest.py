"""Tests for Auto Mode plot suggestion heuristics and reasoning."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from plotscope.config import ServerConfig
from plotscope.datasets import DatasetManager
from plotscope.plots import suggest_plots
from plotscope.security import SecurityManager


def _dm(tmp_path: Path) -> DatasetManager:
    return DatasetManager(SecurityManager(ServerConfig(workspace_roots=[tmp_path])))


def test_suggest_timeseries_and_learning_curve(tmp_path: Path):
    dm = _dm(tmp_path)
    ts_f = tmp_path / "imu.csv"
    ts_f.write_text("timestamp,accel_x,accel_y\n0.0,0.1,0.2\n0.1,0.3,0.4\n")
    s_ts = suggest_plots(dm.register_file(ts_f))
    assert s_ts["suggestions"][0]["plot_type"] == "synced_timeseries"
    assert "timestamp" in s_ts["suggestions"][0]["reason"].lower()

    # Wide 7-channel IMU CSV with commented header & t_us must pick synced_timeseries #1 (NOT AnchorMap!)
    imu7 = tmp_path / "imu7.csv"
    imu7.write_text(
        "# t_us, gyr_x [rad/s], gyr_y [rad/s], gyr_z [rad/s], acc_x [m/s^2], acc_y [m/s^2], acc_z [m/s^2], temp [degC]\n"
        "# metadata comment\n"
        + "\n".join(f"{1000*i},0.01,0.02,0.03,0.1,0.2,-9.8,25.0" for i in range(20))
        + "\n"
    )
    s_imu7 = suggest_plots(dm.register_file(imu7))
    assert s_imu7["suggestions"][0]["plot_type"] == "synced_timeseries"
    assert s_imu7["suggestions"][0]["spec"]["x"] == "t_us"

    lc_f = tmp_path / "train.csv"
    lc_f.write_text("epoch,experiment,seed,train_loss\n1,A,0,2.5\n2,A,0,0.4\n1,B,0,2.2\n2,B,0,0.3\n")
    s_lc = suggest_plots(dm.register_file(lc_f))
    assert s_lc["suggestions"][0]["plot_type"] == "learning_curve"
    assert s_lc["suggestions"][0]["spec"]["axis_scale"]["y"] == "log"


def test_suggest_high_dim_never_silently_mutates(tmp_path: Path):
    dm = _dm(tmp_path)
    npz_f = tmp_path / "highdim.npz"
    np.savez(npz_f, features=np.random.randn(40, 64), label=np.array(["cat"] * 20 + ["dog"] * 20))
    entry = dm.register_file(npz_f)
    res = suggest_plots(entry)
    types = [s["spec"].get("transform", {}).get("type") for s in res["suggestions"]]
    assert {"anchormap", "pca", "tsne", "umap"}.issubset(set(types))
    # Original array untouched
    assert entry.content.arrays["features"].shape == (40, 64)

    # Wide tabular CSV (e.g. MNIST-like features + integer digit column) also suggests embeddings
    cols = ["digit"] + [f"f{i}" for i in range(8)]
    rows = [",".join(cols)]
    for r in range(20):
        rows.append(",".join([str(r % 10)] + [f"{(r + i) * 0.1:.2f}" for i in range(8)]))
    csv_f = tmp_path / "mnist_sample.csv"
    csv_f.write_text("\n".join(rows) + "\n")
    res_csv = suggest_plots(dm.register_file(csv_f))
    csv_tfs = [s["spec"].get("transform", {}).get("type") for s in res_csv["suggestions"]]
    assert "anchormap" in csv_tfs and "pca" in csv_tfs
    am_sug = next(s for s in res_csv["suggestions"] if s["spec"].get("transform", {}).get("type") == "anchormap")
    assert am_sug["spec"]["color"] == "digit"


def test_suggest_3d_pareto_and_category(tmp_path: Path):
    dm = _dm(tmp_path)
    t3d = tmp_path / "traj3d.csv"
    t3d.write_text("timestamp,x,y,z\n0,0,0,0\n1,1,2,3\n")
    assert suggest_plots(dm.register_file(t3d))["suggestions"][0]["plot_type"] in ("trajectory_3d", "synced_timeseries")

    dnn = tmp_path / "dnn.csv"
    dnn.write_text("model,latency_ms,accuracy_pct,memory_mb\nA,2.0,70.0,10\nB,5.0,80.0,30\n")
    s_dnn = suggest_plots(dm.register_file(dnn))
    assert any(s["plot_type"] == "pareto_front" for s in s_dnn["suggestions"])

    cat = tmp_path / "bars.csv"
    cat.write_text("method,score\nA,0.8\nB,0.9\n")
    s_cat = suggest_plots(dm.register_file(cat))
    assert any(s["plot_type"] == "bar" for s in s_cat["suggestions"])
