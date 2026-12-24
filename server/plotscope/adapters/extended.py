"""Extended Data Adapters: Parquet, HDF5, TUM, KITTI, TensorBoard Event File, PyTorch Tensor."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from plotscope.adapters.base import DataAdapter, DatasetContent, infer_typed_array


class ParquetAdapter(DataAdapter):
    name = "parquet"
    extensions = (".parquet", ".pq")

    def load(self, path: Path, **options: Any) -> DatasetContent:
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Parquet support requires optional dependency 'pyarrow'. Install with: pip install 'plotscope[formats]'"
            ) from exc

        table = pq.read_table(path)
        columns: dict[str, np.ndarray] = {}
        for col_name in table.column_names:
            arr = table[col_name].to_numpy(zero_copy_only=False)
            columns[col_name] = arr
        return DatasetContent(columns=columns, format="parquet", source_path=str(path))


class HDF5Adapter(DataAdapter):
    name = "hdf5"
    extensions = (".h5", ".hdf5")

    def load(self, path: Path, **options: Any) -> DatasetContent:
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError(
                "HDF5 support requires optional dependency 'h5py'. Install with: pip install 'plotscope[formats]'"
            ) from exc

        columns: dict[str, np.ndarray] = {}
        arrays: dict[str, np.ndarray] = {}
        units: dict[str, str] = {}
        h5_keys: list[str] = []

        with h5py.File(path, "r") as f:
            def _visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    h5_keys.append(name)
                    clean_name = name.replace("/", "_")
                    data = obj[()]
                    if isinstance(data, np.ndarray):
                        if data.ndim == 1:
                            columns[clean_name] = data
                        else:
                            arrays[clean_name] = data
                        if "unit" in obj.attrs:
                            u = obj.attrs["unit"]
                            units[clean_name] = u.decode("utf-8") if isinstance(u, bytes) else str(u)

            f.visititems(_visit)

        return DatasetContent(
            columns=columns,
            arrays=arrays,
            units=units,
            format="hdf5",
            source_path=str(path),
            metadata={"hdf5_keys": h5_keys},
        )


class TUMAdapter(DataAdapter):
    """TUM RGB-D / SLAM trajectory format: `timestamp tx ty tz qx qy qz qw`."""

    name = "tum"
    extensions = (".tum",)

    def can_handle(self, path: Path) -> bool:
        if path.suffix.lower() == ".tum":
            return True
        if path.suffix.lower() == ".txt" and "tum" in path.stem.lower():
            return True
        return False

    def load(self, path: Path, **options: Any) -> DatasetContent:
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) >= 8:
                    rows.append([float(p) for p in parts[:8]])

        if not rows:
            return DatasetContent(columns={}, format="tum", source_path=str(path))

        mat = np.asarray(rows, dtype=np.float64)
        names = ["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"]
        columns = {name: mat[:, i] for i, name in enumerate(names)}
        units = {"timestamp": "s", "x": "m", "y": "m", "z": "m"}
        return DatasetContent(
            columns=columns,
            units=units,
            format="tum",
            source_path=str(path),
            timestamp_col="timestamp",
        )


class KITTIAdapter(DataAdapter):
    """KITTI Odometry pose format: 12 floats per line (3x4 camera/world transform matrix)."""

    name = "kitti"
    extensions = (".kitti",)

    def can_handle(self, path: Path) -> bool:
        if path.suffix.lower() == ".kitti":
            return True
        if path.suffix.lower() == ".txt" and "kitti" in path.stem.lower():
            return True
        return False

    def load(self, path: Path, **options: Any) -> DatasetContent:
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) >= 12:
                    rows.append([float(p) for p in parts[:12]])

        if not rows:
            return DatasetContent(columns={}, format="kitti", source_path=str(path))

        mat = np.asarray(rows, dtype=np.float64)
        n = mat.shape[0]
        columns = {
            "frame": np.arange(n, dtype=np.int64),
            "x": mat[:, 3],
            "y": mat[:, 7],
            "z": mat[:, 11],
            "r00": mat[:, 0],
            "r01": mat[:, 1],
            "r02": mat[:, 2],
            "r10": mat[:, 4],
            "r11": mat[:, 5],
            "r12": mat[:, 6],
            "r20": mat[:, 8],
            "r21": mat[:, 9],
            "r22": mat[:, 10],
        }
        units = {"x": "m", "y": "m", "z": "m"}
        return DatasetContent(
            columns=columns,
            units=units,
            format="kitti",
            source_path=str(path),
        )


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated varint in protobuf")


def _parse_proto_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Minimal protobuf wire parser (no tensorflow/protobuf dependency)."""
    pos = 0
    fields: list[tuple[int, int, Any]] = []
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:  # 64-bit
            val = buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit
            val = buf[pos : pos + 4]
            pos += 4
        else:
            break
        fields.append((field_num, wire_type, val))
    return fields


class TensorBoardAdapter(DataAdapter):
    """Lightweight pure-Python TensorBoard Event File (.tfevents) scalar reader."""

    name = "tensorboard"
    extensions = (".tfevents",)

    def can_handle(self, path: Path) -> bool:
        return "events.out.tfevents" in path.name or path.suffix.lower() == ".tfevents"

    def load(self, path: Path, **options: Any) -> DatasetContent:
        records: list[dict[str, Any]] = []
        raw = path.read_bytes()
        pos = 0
        while pos + 12 <= len(raw):
            length = struct.unpack("<Q", raw[pos : pos + 8])[0]
            pos += 12  # skip length (8) + masked_crc32 (4)
            if pos + length + 4 > len(raw):
                break
            event_bytes = raw[pos : pos + length]
            pos += length + 4  # skip data + crc32

            wall_time = 0.0
            step = 0
            summary_bytes: bytes | None = None
            for fnum, wtype, val in _parse_proto_fields(event_bytes):
                if fnum == 1 and wtype == 1 and len(val) == 8:
                    wall_time = struct.unpack("<d", val)[0]
                elif fnum == 2 and wtype == 0:
                    step = int(val)
                elif fnum == 5 and wtype == 2:
                    summary_bytes = val

            if summary_bytes:
                for fnum, wtype, val in _parse_proto_fields(summary_bytes):
                    if fnum == 1 and wtype == 2:  # Summary.Value
                        tag = ""
                        simple_val: float | None = None
                        for vfnum, vwtype, vval in _parse_proto_fields(val):
                            if vfnum == 1 and vwtype == 2:
                                tag = vval.decode("utf-8", errors="replace")
                            elif vfnum == 2 and vwtype == 5 and len(vval) == 4:
                                simple_val = struct.unpack("<f", vval)[0]
                        if tag and simple_val is not None:
                            records.append(
                                {
                                    "wall_time": wall_time,
                                    "step": step,
                                    "tag": tag,
                                    "value": float(simple_val),
                                }
                            )

        if not records:
            return DatasetContent(columns={}, format="tensorboard", source_path=str(path))

        # Pivot scalar tags by step for convenient plotting while preserving long-form option
        columns = {
            "wall_time": np.array([r["wall_time"] for r in records], dtype=np.float64),
            "step": np.array([r["step"] for r in records], dtype=np.int64),
            "tag": infer_typed_array([r["tag"] for r in records]),
            "value": np.array([r["value"] for r in records], dtype=np.float64),
        }
        return DatasetContent(
            columns=columns,
            format="tensorboard",
            source_path=str(path),
            timestamp_col="wall_time",
        )


def from_torch_tensor(
    tensor: Any,
    *,
    columns: list[str] | None = None,
    name: str = "torch_tensor",
    extra_columns: dict[str, Any] | None = None,
) -> DatasetContent:
    """Convert a PyTorch Tensor (or tensor-like with .detach().cpu().numpy()) into DatasetContent."""
    if hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)

    cols: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {}

    if arr.ndim == 1:
        cols["index"] = np.arange(len(arr), dtype=np.int64)
        cols[columns[0] if columns else "value"] = arr
    elif arr.ndim == 2:
        if columns and len(columns) == arr.shape[1]:
            for i, c in enumerate(columns):
                cols[c] = arr[:, i]
        elif arr.shape[1] <= 8:
            arrays[name] = arr
            for i in range(arr.shape[1]):
                cols[f"dim_{i}"] = arr[:, i]
        else:
            arrays["features"] = arr
            cols["index"] = np.arange(arr.shape[0], dtype=np.int64)
    else:
        arrays[name] = arr
        cols["index"] = np.arange(arr.shape[0], dtype=np.int64)

    if extra_columns:
        for k, v in extra_columns.items():
            if hasattr(v, "detach"):
                cols[k] = v.detach().cpu().numpy()
            else:
                cols[k] = infer_typed_array(list(v))

    return DatasetContent(columns=cols, arrays=arrays, format="pytorch_tensor")
