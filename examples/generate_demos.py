"""Generate reproducible synthetic datasets & PlotSpec/DashboardSpec files for all 4 demos."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent


def generate_demo1_learning_curve() -> Path:
    d = EXAMPLES_DIR / "demo1_learning_curve"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    experiments = [
        ("ResNet50-Baseline", 2.4, 0.055, 0.28, 0.36),
        ("ResNet50-CosineMixup", 2.3, 0.068, 0.16, 0.21),
        ("ViT-Small-EMA", 2.6, 0.074, 0.11, 0.15),
        ("ConvNeXt-Tiny", 2.2, 0.064, 0.14, 0.19),
    ]
    seeds = [0, 1, 2, 3, 4]
    epochs = np.arange(1, 61)

    csv_path = d / "training_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "experiment", "seed", "train_loss", "val_loss", "val_acc", "lr"])
        for name, init_l, decay, train_floor, val_floor in experiments:
            for seed in seeds:
                seed_bias = rng.normal(0.0, 0.015)
                for ep in epochs:
                    tl = train_floor + (init_l - train_floor) * np.exp(-decay * ep) + seed_bias + rng.normal(0, 0.012)
                    vl = val_floor + (init_l * 1.05 - val_floor) * np.exp(-decay * 0.92 * ep) + seed_bias * 1.2 + rng.normal(0, 0.018)
                    tl = max(0.02, float(tl))
                    vl = max(0.03, float(vl))
                    acc = min(98.5, max(12.0, 96.0 - 38.0 * vl + rng.normal(0, 0.6)))
                    lr = 0.001 * (0.5 * (1.0 + np.cos(np.pi * ep / 60.0)))
                    w.writerow([int(ep), name, seed, round(tl, 5), round(vl, 5), round(acc, 3), round(lr, 6)])

    # Also write a JSONL live log file for streaming demo
    jsonl_path = d / "live_run.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for ep in range(1, 21):
            rec = {
                "epoch": ep,
                "experiment": "LiveRun-ViT",
                "train_loss": round(float(0.12 + 2.2 * np.exp(-0.08 * ep)), 5),
                "val_loss": round(float(0.16 + 2.3 * np.exp(-0.075 * ep)), 5),
            }
            f.write(json.dumps(rec) + "\n")

    plot_spec = {
        "schema_version": 1,
        "plot_id": "demo1-learning-curve",
        "source": "examples/demo1_learning_curve/training_metrics.csv",
        "type": "learning_curve",
        "title": "Demo 1: Multi-Experiment Multi-Seed Learning Curve (Log Scale)",
        "x": "epoch",
        "y": ["train_loss", "val_loss"],
        "group": "experiment",
        "axis_label": {"x": "Epoch", "y": "Cross-Entropy Loss"},
        "axis_scale": {"y": "log"},
        "annotation": [
            {"kind": "vline", "x": 30, "text": "LR Cosine Midpoint", "color": "#38bdf8", "author": "demo"}
        ],
    }
    (d / "plot_spec.json").write_text(json.dumps(plot_spec, indent=2), encoding="utf-8")
    return d


def generate_demo2_imu_analysis() -> Path:
    d = EXAMPLES_DIR / "demo2_imu_analysis"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # High-rate IMU sensors (100 Hz, 40 seconds -> 4000 rows)
    t_imu = np.linspace(0.0, 40.0, 4000)
    # Figure-8 motion angular frequency
    w = 2.0 * np.pi / 40.0
    ax_true = -20.0 * (w**2) * np.sin(w * t_imu)
    ay_true = -10.0 * (2 * w) ** 2 * np.sin(2 * w * t_imu)
    az_true = np.full_like(t_imu, 9.81)

    gx_true = 0.08 * np.cos(w * t_imu)
    gy_true = 0.06 * np.sin(2 * w * t_imu)
    gz_true = 0.35 * np.cos(w * t_imu)

    # Inject a realistic gyroscope bias / shock anomaly between t=18s and t=24s
    anomaly = (t_imu >= 18.0) & (t_imu <= 24.0)
    ax_meas = ax_true + rng.normal(0, 0.12, len(t_imu)) + anomaly * 1.8 * np.sin(8 * t_imu)
    ay_meas = ay_true + rng.normal(0, 0.12, len(t_imu)) + anomaly * 1.4 * np.cos(6 * t_imu)
    az_meas = az_true + rng.normal(0, 0.15, len(t_imu)) + anomaly * 0.9
    gx_meas = gx_true + rng.normal(0, 0.015, len(t_imu))
    gy_meas = gy_true + rng.normal(0, 0.015, len(t_imu))
    gz_meas = gz_true + rng.normal(0, 0.02, len(t_imu)) + anomaly * 0.42

    imu_csv = d / "imu_sensors.csv"
    with imu_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow([
            "timestamp [s]", "accel_x [m/s^2]", "accel_y [m/s^2]", "accel_z [m/s^2]",
            "gyro_x [rad/s]", "gyro_y [rad/s]", "gyro_z [rad/s]",
        ])
        for i in range(len(t_imu)):
            wr.writerow([
                round(float(t_imu[i]), 4),
                round(float(ax_meas[i]), 5), round(float(ay_meas[i]), 5), round(float(az_meas[i]), 5),
                round(float(gx_meas[i]), 5), round(float(gy_meas[i]), 5), round(float(gz_meas[i]), 5),
            ])

    # Lower-rate Trajectory & Position Error (20 Hz -> 800 rows; tests multi-rate timestamp sync!)
    t_pose = np.linspace(0.0, 40.0, 800)
    gt_x = 20.0 * np.sin(w * t_pose)
    gt_y = 10.0 * np.sin(2 * w * t_pose)
    gt_z = 1.5 + 0.6 * np.sin(w * t_pose)

    # Drift builds during the anomaly window [18s, 24s] then partially corrects via loop closure at 32s
    drift = np.zeros_like(t_pose)
    for i, t in enumerate(t_pose):
        if 18.0 <= t <= 24.0:
            drift[i] = 2.6 * ((t - 18.0) / 6.0) ** 1.3
        elif 24.0 < t <= 32.0:
            drift[i] = 2.6 - 0.1 * (t - 24.0)
        elif t > 32.0:
            drift[i] = max(0.25, 1.8 * np.exp(-0.6 * (t - 32.0)))

    est_x = gt_x + drift * 0.85 + rng.normal(0, 0.06, len(t_pose))
    est_y = gt_y - drift * 0.55 + rng.normal(0, 0.06, len(t_pose))
    est_z = gt_z + drift * 0.15 + rng.normal(0, 0.04, len(t_pose))
    pos_err = np.sqrt((est_x - gt_x) ** 2 + (est_y - gt_y) ** 2 + (est_z - gt_z) ** 2)

    with (d / "gt_trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["timestamp [s]", "x [m]", "y [m]", "z [m]"])
        for i in range(len(t_pose)):
            wr.writerow([round(float(t_pose[i]), 4), round(float(gt_x[i]), 4), round(float(gt_y[i]), 4), round(float(gt_z[i]), 4)])

    with (d / "est_trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["timestamp [s]", "x [m]", "y [m]", "z [m]", "pos_error [m]"])
        for i in range(len(t_pose)):
            wr.writerow([
                round(float(t_pose[i]), 4),
                round(float(est_x[i]), 4), round(float(est_y[i]), 4), round(float(est_z[i]), 4),
                round(float(pos_err[i]), 5),
            ])

    # Also save TUM format trajectory
    with (d / "est_trajectory.tum").open("w", encoding="utf-8") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for i in range(len(t_pose)):
            f.write(f"{t_pose[i]:.4f} {est_x[i]:.4f} {est_y[i]:.4f} {est_z[i]:.4f} 0.0 0.0 0.0 1.0\n")

    dashboard_spec = {
        "schema_version": 1,
        "dashboard_id": "demo2-imu-dashboard",
        "title": "Demo 2: IMU Odometry & Synchronized Multi-Rate Analysis",
        "description": "Synchronized 20 Hz trajectory/error and 100 Hz IMU sensor dashboard",
        "plots": [
            {
                "schema_version": 1,
                "plot_id": "imu-traj-2d",
                "type": "trajectory_2d",
                "title": "GT vs Estimated 2D Trajectory",
                "series": [
                    {"name": "Ground Truth", "source": "examples/demo2_imu_analysis/gt_trajectory.csv", "x": "x", "y": "y", "timestamp_col": "timestamp", "line_style": {"color": "#22c55e", "width": 2.6}},
                    {"name": "EKF Estimate", "source": "examples/demo2_imu_analysis/est_trajectory.csv", "x": "x", "y": "y", "timestamp_col": "timestamp", "line_style": {"color": "#ef4444", "dash": "dash", "width": 2.2}},
                ],
                "unit": {"x": "m", "y": "m"},
                "interaction": {"sync_group": "imu-sync"},
            },
            {
                "schema_version": 1,
                "plot_id": "imu-pos-error",
                "source": "examples/demo2_imu_analysis/est_trajectory.csv",
                "type": "synced_timeseries",
                "title": "Position Error (20 Hz)",
                "x": "timestamp",
                "y": "pos_error",
                "timestamp_col": "timestamp",
                "annotation": [{"kind": "region", "x0": 18.0, "x1": 24.0, "text": "Drift Anomaly", "color": "#ef4444", "author": "demo"}],
                "interaction": {"sync_group": "imu-sync"},
            },
            {
                "schema_version": 1,
                "plot_id": "imu-accel",
                "source": "examples/demo2_imu_analysis/imu_sensors.csv",
                "type": "synced_timeseries",
                "title": "Accelerometer 3-Axis (100 Hz)",
                "x": "timestamp",
                "y": ["accel_x", "accel_y", "accel_z"],
                "axis_label": {"y": "Acceleration [m/s^2]"},
                "timestamp_col": "timestamp",
                "interaction": {"sync_group": "imu-sync"},
            },
            {
                "schema_version": 1,
                "plot_id": "imu-gyro",
                "source": "examples/demo2_imu_analysis/imu_sensors.csv",
                "type": "synced_timeseries",
                "title": "Gyroscope 3-Axis (100 Hz)",
                "x": "timestamp",
                "y": ["gyro_x", "gyro_y", "gyro_z"],
                "axis_label": {"y": "Angular Velocity [rad/s]"},
                "timestamp_col": "timestamp",
                "interaction": {"sync_group": "imu-sync"},
            },
        ],
        "tabs": [
            {
                "tab_id": "overview",
                "title": "Trajectory & IMU",
                "columns": 12,
                "items": [
                    {"plot_id": "imu-traj-2d", "x": 0, "y": 0, "w": 6, "h": 2},
                    {"plot_id": "imu-pos-error", "x": 6, "y": 0, "w": 6, "h": 1},
                    {"plot_id": "imu-accel", "x": 6, "y": 1, "w": 6, "h": 1},
                    {"plot_id": "imu-gyro", "x": 0, "y": 2, "w": 12, "h": 1},
                ],
            }
        ],
        "sync_groups": [
            {
                "group_id": "imu-sync",
                "mode": ["timestamp", "viewport", "selection", "cursor"],
                "plot_ids": ["imu-traj-2d", "imu-pos-error", "imu-accel", "imu-gyro"],
            }
        ],
    }
    (d / "dashboard_spec.json").write_text(json.dumps(dashboard_spec, indent=2), encoding="utf-8")
    return d


def generate_demo3_feature_embedding() -> Path:
    d = EXAMPLES_DIR / "demo3_feature_embedding"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    dim = 32
    classes = ["walking", "running", "stairs_up", "cycling", "idle"]
    centers = rng.normal(0, 3.0, size=(len(classes), dim))

    def _make_domain(domain_name: str, shift: np.ndarray, n_per_class: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feats, labels, domains, confs = [], [], [], []
        for ci, cname in enumerate(classes):
            pts = centers[ci] + shift + rng.normal(0, 0.9, size=(n_per_class, dim))
            feats.append(pts)
            labels.extend([cname] * n_per_class)
            domains.extend([domain_name] * n_per_class)
            confs.extend(np.clip(rng.normal(0.92 if domain_name == "source_sim" else 0.84, 0.06, n_per_class), 0.4, 0.999))
        return (
            np.vstack(feats).astype(np.float32),
            np.array(labels),
            np.array(domains),
            np.array(confs, dtype=np.float32),
        )

    f_src, l_src, dom_src, conf_src = _make_domain("source_sim", np.zeros(dim), 45)
    f_tgt, l_tgt, dom_tgt, conf_tgt = _make_domain("target_real", rng.normal(0.5, 0.4, size=dim), 35)

    np.savez(
        d / "domain_source.npz",
        features=f_src,
        label=l_src,
        domain=dom_src,
        confidence=conf_src,
        sample_id=np.arange(len(l_src), dtype=np.int64),
    )
    np.savez(
        d / "domain_target.npz",
        features=f_tgt,
        label=l_tgt,
        domain=dom_tgt,
        confidence=conf_tgt,
        sample_id=np.arange(len(l_tgt), dtype=np.int64),
    )
    np.savez(
        d / "features_combined.npz",
        features=np.vstack([f_src, f_tgt]),
        label=np.concatenate([l_src, l_tgt]),
        domain=np.concatenate([dom_src, dom_tgt]),
        confidence=np.concatenate([conf_src, conf_tgt]),
        sample_id=np.arange(len(l_src) + len(l_tgt), dtype=np.int64),
    )

    specs = {
        "pca": {
            "schema_version": 1,
            "plot_id": "demo3-embedding-pca",
            "source": "examples/demo3_feature_embedding/features_combined.npz",
            "transform": {"type": "pca", "columns": "features", "n_components": 2, "random_state": 42},
            "type": "embedding",
            "title": "Demo 3: 32D Feature Embedding — PCA (Lasso Enabled)",
            "x": "pca_0",
            "y": "pca_1",
            "color": "label",
            "interaction": {"dragmode": "lasso"},
        },
        "tsne": {
            "schema_version": 1,
            "plot_id": "demo3-embedding-tsne",
            "source": "examples/demo3_feature_embedding/features_combined.npz",
            "transform": {"type": "tsne", "columns": "features", "n_components": 2, "perplexity": 25, "random_state": 42},
            "type": "embedding",
            "title": "Demo 3: 32D Feature Embedding — t-SNE (Lasso Enabled)",
            "x": "tsne_0",
            "y": "tsne_1",
            "color": "label",
            "interaction": {"dragmode": "lasso"},
        },
        "umap": {
            "schema_version": 1,
            "plot_id": "demo3-embedding-umap",
            "source": "examples/demo3_feature_embedding/domain_source.npz",
            "series": [
                {"name": "source_sim", "source": "examples/demo3_feature_embedding/domain_source.npz"},
                {"name": "target_real", "source": "examples/demo3_feature_embedding/domain_target.npz"},
            ],
            "transform": {"type": "umap", "columns": "features", "n_components": 2, "n_neighbors": 15, "random_state": 42},
            "type": "embedding",
            "title": "Demo 3: Joint Multi-Dataset UMAP Embedding (Source vs Target)",
            "x": "umap_0",
            "y": "umap_1",
            "color": "label",
            "interaction": {"dragmode": "lasso"},
        },
    }
    for name, sp in specs.items():
        (d / f"plot_spec_{name}.json").write_text(json.dumps(sp, indent=2), encoding="utf-8")
    return d


def generate_demo4_dnn_optimization() -> Path:
    d = EXAMPLES_DIR / "demo4_dnn_optimization"
    d.mkdir(parents=True, exist_ok=True)

    models = [
        # (model, family, precision, params_m, latency_ms, memory_mb, accuracy_pct)
        ("MobileNetV3-Small-INT8", "MobileNet", "INT8", 2.5, 1.8, 12.0, 67.4),
        ("MobileNetV3-Large-INT8", "MobileNet", "INT8", 5.4, 3.1, 21.0, 74.8),
        ("MobileNetV3-Large-FP16", "MobileNet", "FP16", 5.4, 4.6, 36.0, 75.5),
        ("EfficientNet-B0-INT8", "EfficientNet", "INT8", 5.3, 3.9, 26.0, 76.9),
        ("EfficientNet-B0-FP16", "EfficientNet", "FP16", 5.3, 6.2, 44.0, 77.6),
        ("EfficientNet-B2-FP16", "EfficientNet", "FP16", 9.1, 10.5, 68.0, 80.1),
        ("ResNet-18-FP32", "ResNet", "FP32", 11.7, 8.9, 92.0, 69.8),
        ("ResNet-50-INT8", "ResNet", "INT8", 25.6, 7.4, 78.0, 76.1),
        ("ResNet-50-FP32", "ResNet", "FP32", 25.6, 18.2, 210.0, 76.6),
        ("ConvNeXt-Tiny-INT8", "ConvNeXt", "INT8", 28.6, 8.8, 86.0, 81.6),
        ("ConvNeXt-Tiny-FP16", "ConvNeXt", "FP16", 28.6, 13.4, 152.0, 82.1),
        ("ConvNeXt-Small-FP16", "ConvNeXt", "FP16", 50.2, 22.8, 248.0, 83.2),
        ("ViT-Tiny-INT8", "ViT", "INT8", 5.7, 4.3, 30.0, 74.1),
        ("ViT-Small-FP16", "ViT", "FP16", 22.1, 11.9, 135.0, 80.8),
        ("ViT-Base-FP16", "ViT", "FP16", 86.6, 29.5, 390.0, 84.4),
        ("ViT-Base-FP32", "ViT", "FP32", 86.6, 54.0, 740.0, 84.5),
        ("Swin-Tiny-INT8", "Swin", "INT8", 28.3, 9.6, 94.0, 81.2),
        ("Swin-Base-FP16", "Swin", "FP16", 87.8, 34.0, 420.0, 83.9),
    ]

    csv_path = d / "dnn_benchmarks.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "precision", "params_m [M]", "latency_ms [ms]", "memory_mb [MB]", "accuracy_pct [%]"])
        for row in models:
            w.writerow(row)

    plot_spec = {
        "schema_version": 1,
        "plot_id": "demo4-dnn-pareto",
        "source": "examples/demo4_dnn_optimization/dnn_benchmarks.csv",
        "type": "pareto_front",
        "title": "Demo 4: DNN Optimization — Accuracy vs Latency Pareto Front (Size = Memory MB)",
        "x": "latency_ms",
        "y": "accuracy_pct",
        "color": "family",
        "size": "memory_mb",
        "pareto_objectives": {"x": "min", "y": "max"},
        "axis_label": {"x": "Inference Latency", "y": "Top-1 Accuracy"},
    }
    (d / "plot_spec.json").write_text(json.dumps(plot_spec, indent=2), encoding="utf-8")
    return d


def generate_all() -> dict[str, str]:
    return {
        "demo1": str(generate_demo1_learning_curve()),
        "demo2": str(generate_demo2_imu_analysis()),
        "demo3": str(generate_demo3_feature_embedding()),
        "demo4": str(generate_demo4_dnn_optimization()),
    }


if __name__ == "__main__":
    out = generate_all()
    print(json.dumps(out, indent=2))
