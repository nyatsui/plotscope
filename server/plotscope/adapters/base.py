"""Layer 1: Data Adapter base classes, normalized DatasetContent, and registry."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

UNIT_PATTERN = re.compile(r"^(?P<name>.+?)\s*[\[\(](?P<unit>[^\]\)]+)[\]\)]\s*$")
TIMESTAMP_NAMES = {
    "timestamp",
    "time",
    "t",
    "ts",
    "t_s",
    "t_sec",
    "t_ms",
    "t_us",
    "t_ns",
    "time_s",
    "time_sec",
    "time_ms",
    "time_us",
    "time_ns",
    "wall_time",
    "gps_time",
    "imu_time",
    "stamp",
    "sec",
    "seconds",
    "datetime",
}


def _is_timestamp_name(col: str) -> bool:
    low = col.strip().lower()
    if low in TIMESTAMP_NAMES:
        return True
    if low.endswith("_time") or low.endswith("_ts") or low.endswith("_stamp") or low.startswith("time_"):
        return True
    return False


def parse_column_unit(raw_name: str) -> tuple[str, str | None]:
    """Extract optional unit suffix like `accel_x [m/s^2]` or `pos_x (m)`."""
    match = UNIT_PATTERN.match(raw_name.strip())
    if match:
        return match.group("name").strip(), match.group("unit").strip()
    return raw_name.strip(), None


@dataclass
class ColumnMeta:
    name: str
    dtype: str  # "float", "int", "bool", "string", "timestamp", "vector"
    kind: str  # "numeric", "categorical", "timestamp", "vector"
    shape: tuple[int, ...]
    missing_count: int = 0
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "kind": self.kind,
            "shape": list(self.shape),
            "missing_count": self.missing_count,
            "unit": self.unit,
        }


@dataclass
class DatasetContent:
    """Normalized in-memory representation produced by every DataAdapter.

    - `columns`: mapping of column name -> 1D numpy array (numeric/bool/str)
    - `arrays`: mapping of name -> ND numpy array (e.g. 2D feature matrix of shape (N, D))
    - `sample_ids`: guaranteed stable int64 array of length `row_count`
    """

    columns: dict[str, np.ndarray] = field(default_factory=dict)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    format: str = "unknown"
    source_path: str | None = None
    sample_ids: np.ndarray | None = None
    timestamp_col: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.row_count
        if self.sample_ids is None:
            self.sample_ids = np.arange(n, dtype=np.int64)
        else:
            self.sample_ids = np.asarray(self.sample_ids, dtype=np.int64)
        if self.timestamp_col is None:
            self.timestamp_col = self._detect_timestamp_col()

    @property
    def row_count(self) -> int:
        if self.columns:
            first = next(iter(self.columns.values()))
            return int(len(first))
        if self.arrays:
            first = next(iter(self.arrays.values()))
            return int(first.shape[0]) if first.ndim >= 1 else 1
        return 0

    @property
    def column_names(self) -> list[str]:
        return list(self.columns.keys())

    @property
    def array_names(self) -> list[str]:
        return list(self.arrays.keys())

    def _detect_timestamp_col(self) -> str | None:
        for col in self.columns:
            if _is_timestamp_name(col):
                arr = self.columns[col]
                if np.issubdtype(arr.dtype, np.number):
                    return col
        return None

    def column_metas(self) -> list[ColumnMeta]:
        metas: list[ColumnMeta] = []
        for name, arr in self.columns.items():
            dtype_str, kind, missing = _classify_array(arr, is_ts=(name == self.timestamp_col))
            metas.append(
                ColumnMeta(
                    name=name,
                    dtype=dtype_str,
                    kind=kind,
                    shape=tuple(int(s) for s in arr.shape),
                    missing_count=missing,
                    unit=self.units.get(name),
                )
            )
        for name, arr in self.arrays.items():
            missing = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
            metas.append(
                ColumnMeta(
                    name=name,
                    dtype=str(arr.dtype),
                    kind="vector",
                    shape=tuple(int(s) for s in arr.shape),
                    missing_count=missing,
                    unit=self.units.get(name),
                )
            )
        return metas

    def numeric_columns(self) -> list[str]:
        return [
            name
            for name, arr in self.columns.items()
            if np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_)
        ]

    def categorical_columns(self) -> list[str]:
        result: list[str] = []
        for name, arr in self.columns.items():
            if arr.dtype.kind in ("U", "S", "O", "b"):
                result.append(name)
            elif np.issubdtype(arr.dtype, np.integer):
                # Small cardinality integer columns (e.g., class label, seed) can also act as categorical
                if len(arr) > 0 and len(np.unique(arr)) <= min(20, max(2, len(arr) // 5)):
                    if name.lower() in ("label", "class", "cluster", "seed", "fold", "split", "group"):
                        result.append(name)
        return result

    def sample_rows(self, offset: int = 0, limit: int = 10, columns: list[str] | None = None) -> list[dict[str, Any]]:
        n = self.row_count
        start = max(0, min(offset, n))
        end = max(start, min(start + limit, n))
        cols = columns if columns is not None else list(self.columns.keys())
        rows: list[dict[str, Any]] = []
        for i in range(start, end):
            row: dict[str, Any] = {"_sample_id": int(self.sample_ids[i])}
            for c in cols:
                if c in self.columns:
                    row[c] = _py_scalar(self.columns[c][i])
            rows.append(row)
        return rows

    def rows_by_sample_ids(self, sample_ids: list[int], limit: int = 500) -> list[dict[str, Any]]:
        if not sample_ids or self.row_count == 0:
            return []
        id_set = set(int(x) for x in sample_ids)
        # Fast path when sample_ids == 0..N-1
        rows: list[dict[str, Any]] = []
        id_to_pos = {int(sid): idx for idx, sid in enumerate(self.sample_ids)}
        for sid in sample_ids:
            if len(rows) >= limit:
                break
            pos = id_to_pos.get(int(sid))
            if pos is None:
                continue
            row: dict[str, Any] = {"_sample_id": int(self.sample_ids[pos])}
            for c, arr in self.columns.items():
                row[c] = _py_scalar(arr[pos])
            rows.append(row)
        return rows


def _classify_array(arr: np.ndarray, is_ts: bool = False) -> tuple[str, str, int]:
    if np.issubdtype(arr.dtype, np.bool_):
        return "bool", "categorical", 0
    if np.issubdtype(arr.dtype, np.integer):
        return "int", "timestamp" if is_ts else "numeric", 0
    if np.issubdtype(arr.dtype, np.floating):
        missing = int(np.isnan(arr).sum())
        return "float", "timestamp" if is_ts else "numeric", missing
    # String / object
    missing = 0
    for v in arr:
        if v is None or (isinstance(v, str) and v == ""):
            missing += 1
        elif isinstance(v, float) and np.isnan(v):
            missing += 1
    return "string", "categorical", missing


def _py_scalar(val: Any) -> Any:
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, np.str_):
        return str(val)
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


def infer_typed_array(raw_values: list[Any]) -> np.ndarray:
    """Convert a list of raw parsed values into a compact typed numpy array."""
    if not raw_values:
        return np.array([], dtype=np.float64)

    all_int = True
    all_float = True
    all_bool = True
    parsed_nums: list[float] = []
    parsed_ints: list[int] = []
    parsed_bools: list[bool] = []

    for v in raw_values:
        if v is None or (isinstance(v, str) and v.strip() in ("", "nan", "NaN", "NA", "null", "None")):
            all_int = False
            all_bool = False
            parsed_nums.append(np.nan)
            continue

        if isinstance(v, bool):
            parsed_bools.append(v)
            all_int = False
            all_float = False
            continue

        if isinstance(v, str):
            s = v.strip()
            low = s.lower()
            if low in ("true", "false"):
                parsed_bools.append(low == "true")
                all_int = False
                all_float = False
                continue
            all_bool = False
            try:
                f = float(s)
                parsed_nums.append(f)
                if all_int:
                    try:
                        parsed_ints.append(int(s))
                    except ValueError:
                        all_int = False
                continue
            except ValueError:
                all_int = False
                all_float = False
                break
        elif isinstance(v, (int, np.integer)):
            all_bool = False
            parsed_nums.append(float(v))
            if all_int:
                parsed_ints.append(int(v))
        elif isinstance(v, (float, np.floating)):
            all_bool = False
            all_int = False
            parsed_nums.append(float(v))
        else:
            all_int = False
            all_float = False
            all_bool = False
            break

    if all_bool and len(parsed_bools) == len(raw_values):
        return np.array(parsed_bools, dtype=bool)
    if all_int and len(parsed_ints) == len(raw_values):
        return np.array(parsed_ints, dtype=np.int64)
    if all_float and len(parsed_nums) == len(raw_values):
        return np.array(parsed_nums, dtype=np.float64)
    return np.array(["" if v is None else str(v) for v in raw_values], dtype=object)


class DataAdapter(ABC):
    name: str = "base"
    extensions: tuple[str, ...] = ()

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    @abstractmethod
    def load(self, path: Path, **options: Any) -> DatasetContent:
        """Load dataset from path into normalized DatasetContent."""


class AdapterRegistry:
    def __init__(self) -> None:
        self._adapters: list[DataAdapter] = []

    def register(self, adapter: DataAdapter) -> None:
        self._adapters.append(adapter)

    def list_adapters(self) -> list[dict[str, Any]]:
        return [{"name": a.name, "extensions": list(a.extensions)} for a in self._adapters]

    def resolve(self, path: Path) -> DataAdapter:
        for adapter in self._adapters:
            if adapter.can_handle(path):
                return adapter
        raise ValueError(f"Unsupported data format for file: {path.name}")
