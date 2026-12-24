"""Unit tests for Layer 1 Data Adapters (all initial & extended formats + pickle safety)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from plotscope.adapters import build_default_registry, from_torch_tensor


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _make_tfevents(path: Path, scalars: list[tuple[int, float, str, float]]) -> None:
    """Create a valid minimal TensorBoard .tfevents file without tensorflow."""
    buf = bytearray()
    for step, wall_time, tag, val in scalars:
        tag_b = tag.encode("utf-8")
        # Summary.Value: field 1 (tag, wire 2), field 2 (simple_value, wire 5 float32)
        val_msg = b"\x0a" + _encode_varint(len(tag_b)) + tag_b + b"\x15" + struct.pack("<f", val)
        # Summary: field 1 (value, wire 2)
        sum_msg = b"\x0a" + _encode_varint(len(val_msg)) + val_msg
        # Event: field 1 (wall_time, wire 1 double), field 2 (step, wire 0), field 5 (summary, wire 2)
        ev_msg = (
            b"\x09" + struct.pack("<d", wall_time)
            + b"\x10" + _encode_varint(step)
            + b"\x2a" + _encode_varint(len(sum_msg)) + sum_msg
        )
        buf.extend(struct.pack("<Q", len(ev_msg)))
        buf.extend(struct.pack("<I", 0))  # masked crc placeholder
        buf.extend(ev_msg)
        buf.extend(struct.pack("<I", 0))
    path.write_bytes(bytes(buf))


def test_csv_tsv_units_missing_and_sample_ids(tmp_path: Path):
    reg = build_default_registry()
    csv_f = tmp_path / "sensor.csv"
    csv_f.write_text("timestamp [s],accel_x [m/s^2],mode\n0.0,1.2,walk\n0.1,,run\n0.2,3.4,walk\n")
    c = reg.resolve(csv_f).load(csv_f)
    assert c.format == "csv"
    assert c.row_count == 3
    assert c.timestamp_col == "timestamp"
    assert c.units == {"timestamp": "s", "accel_x": "m/s^2"}
    assert list(c.sample_ids) == [0, 1, 2]
    metas = {m.name: m for m in c.column_metas()}
    assert metas["accel_x"].missing_count == 1
    assert "accel_x" in c.numeric_columns()
    assert "mode" in c.categorical_columns()

    tsv_f = tmp_path / "data.tsv"
    tsv_f.write_text("x\ty\n1\t2.5\n3\t4.5\n")
    ct = reg.resolve(tsv_f).load(tsv_f)
    assert ct.format == "tsv"
    assert ct.row_count == 2

    # Commented header + metadata comment line (e.g. EuRoC / INSLIB IMU CSV)
    imu_f = tmp_path / "imu_commented.csv"
    imu_f.write_text(
        "# t_us, gyr_frd_x [rad/s], gyr_frd_y [rad/s], acc_frd_z [m/s^2]\n"
        "# block-averaged from 798 Hz by 4\n"
        "3228083972,0.003,0.001,-9.84\n"
        "3228088972,0.004,0.002,-9.81\n"
    )
    ci = reg.resolve(imu_f).load(imu_f)
    assert ci.row_count == 2
    assert ci.timestamp_col == "t_us"
    assert "t_us" in ci.numeric_columns()
    assert ci.units == {"gyr_frd_x": "rad/s", "gyr_frd_y": "rad/s", "acc_frd_z": "m/s^2"}


def test_json_and_jsonl_adapters(tmp_path: Path):
    reg = build_default_registry()
    jf = tmp_path / "records.json"
    jf.write_text(json.dumps([{"epoch": 1, "loss": 0.9}, {"epoch": 2, "loss": 0.5}]))
    cj = reg.resolve(jf).load(jf)
    assert cj.row_count == 2
    assert set(cj.column_names) == {"epoch", "loss"}

    jlf = tmp_path / "log.jsonl"
    jlf.write_text('{"step": 1, "loss": 1.2}\n{"step": 2, "loss": 0.8}\n')
    cjl = reg.resolve(jlf).load(jlf)
    assert cjl.format == "jsonl"
    assert cjl.row_count == 2


def test_npy_npz_and_pickle_rejection(tmp_path: Path):
    reg = build_default_registry()
    npy_f = tmp_path / "mat.npy"
    np.save(npy_f, np.random.randn(20, 16).astype(np.float32))
    cn = reg.resolve(npy_f).load(npy_f)
    assert cn.row_count == 20
    assert "features" in cn.arrays
    assert cn.arrays["features"].shape == (20, 16)

    npz_f = tmp_path / "feats.npz"
    np.savez(npz_f, features=np.randn(10, 8) if hasattr(np, "randn") else np.random.randn(10, 8), label=np.array(["a"] * 5 + ["b"] * 5))
    cz = reg.resolve(npz_f).load(npz_f)
    assert cz.row_count == 10
    assert "features" in cz.arrays
    assert "label" in cz.columns

    # Security: pickled object array MUST be rejected
    evil_npy = tmp_path / "evil.npy"
    obj_arr = np.array([{"evil": 1}, {"evil": 2}], dtype=object)
    np.save(evil_npy, obj_arr, allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        reg.resolve(evil_npy).load(evil_npy)

    evil_npz = tmp_path / "evil.npz"
    np.savez(evil_npz, bad=obj_arr)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        reg.resolve(evil_npz).load(evil_npz)


def test_extended_adapters_parquet_hdf5_tum_kitti_tb_torch(tmp_path: Path):
    reg = build_default_registry()

    # Parquet
    pq_f = tmp_path / "metrics.parquet"
    pq.write_table(pa.table({"epoch": [1, 2, 3], "loss": [1.0, 0.5, 0.2]}), pq_f)
    cpq = reg.resolve(pq_f).load(pq_f)
    assert cpq.format == "parquet" and cpq.row_count == 3

    # HDF5
    h5_f = tmp_path / "sim.h5"
    with h5py.File(h5_f, "w") as f:
        ds = f.create_dataset("accel", data=np.array([0.1, 0.2, 0.3]))
        ds.attrs["unit"] = "m/s^2"
        f.create_dataset("latent", data=np.zeros((3, 12)))
    ch5 = reg.resolve(h5_f).load(h5_f)
    assert ch5.format == "hdf5"
    assert ch5.units.get("accel") == "m/s^2"
    assert ch5.arrays["latent"].shape == (3, 12)

    # TUM
    tum_f = tmp_path / "traj.tum"
    tum_f.write_text("# comment\n1.0 0.1 0.2 0.3 0 0 0 1\n1.1 0.4 0.5 0.6 0 0 0 1\n")
    ctum = reg.resolve(tum_f).load(tum_f)
    assert ctum.format == "tum" and ctum.timestamp_col == "timestamp" and ctum.row_count == 2

    # KITTI
    kitti_f = tmp_path / "poses.kitti"
    kitti_f.write_text("1 0 0 1.5 0 1 0 2.5 0 0 1 3.5\n1 0 0 2.0 0 1 0 3.0 0 0 1 4.0\n")
    ck = reg.resolve(kitti_f).load(kitti_f)
    assert ck.format == "kitti" and ck.row_count == 2 and float(ck.columns["x"][0]) == 1.5

    # TensorBoard
    tb_f = tmp_path / "events.out.tfevents.1234"
    _make_tfevents(tb_f, [(1, 100.0, "train/loss", 0.9), (2, 101.0, "train/loss", 0.4)])
    ctb = reg.resolve(tb_f).load(tb_f)
    assert ctb.format == "tensorboard" and ctb.row_count == 2

    # PyTorch-like Tensor helper
    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._arr

    ct = from_torch_tensor(FakeTensor(np.ones((5, 16))), extra_columns={"label": ["c0", "c1", "c0", "c1", "c0"]})
    assert ct.format == "pytorch_tensor"
    assert ct.arrays["features"].shape == (5, 16)
    assert len(ct.columns["label"]) == 5
