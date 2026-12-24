"""Tabular & JSON adapters: CSV, TSV, JSON, JSONL."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from plotscope.adapters.base import (
    DataAdapter,
    DatasetContent,
    infer_typed_array,
    parse_column_unit,
)


def _rows_to_content(
    headers: list[str],
    rows: list[list[Any]],
    *,
    fmt: str,
    source_path: Path,
) -> DatasetContent:
    clean_headers: list[str] = []
    units: dict[str, str] = {}
    seen: dict[str, int] = {}
    for idx, raw_h in enumerate(headers):
        base_name, unit = parse_column_unit(raw_h or f"col_{idx}")
        if base_name in seen:
            seen[base_name] += 1
            col_name = f"{base_name}_{seen[base_name]}"
        else:
            seen[base_name] = 0
            col_name = base_name
        clean_headers.append(col_name)
        if unit:
            units[col_name] = unit

    n_cols = len(clean_headers)
    col_buckets: list[list[Any]] = [[] for _ in range(n_cols)]
    for row in rows:
        for i in range(n_cols):
            col_buckets[i].append(row[i] if i < len(row) else None)

    columns = {
        name: infer_typed_array(bucket) for name, bucket in zip(clean_headers, col_buckets)
    }
    return DatasetContent(
        columns=columns,
        units=units,
        format=fmt,
        source_path=str(source_path),
    )


class CSVAdapter(DataAdapter):
    name = "csv"
    extensions = (".csv",)
    delimiter = ","

    def load(self, path: Path, **options: Any) -> DatasetContent:
        delimiter = options.get("delimiter", self.delimiter)
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, delimiter=delimiter)
            try:
                headers = next(reader)
            except StopIteration:
                return DatasetContent(columns={}, format=self.name, source_path=str(path))
            rows = [r for r in reader if r]

        # Fast-path numeric conversion for large pure-numeric CSVs (>10k rows)
        if len(rows) > 10_000:
            return self._load_large_fast(headers, rows, path)

        return _rows_to_content(headers, rows, fmt=self.name, source_path=path)

    def _load_large_fast(self, headers: list[str], rows: list[list[str]], path: Path) -> DatasetContent:
        clean_headers: list[str] = []
        units: dict[str, str] = {}
        for idx, raw_h in enumerate(headers):
            base_name, unit = parse_column_unit(raw_h or f"col_{idx}")
            clean_headers.append(base_name)
            if unit:
                units[base_name] = unit

        n_rows = len(rows)
        n_cols = len(clean_headers)
        columns: dict[str, np.ndarray] = {}
        for ci, cname in enumerate(clean_headers):
            # Probe first 64 non-empty values to see if numeric
            sample = [rows[r][ci] for r in range(min(64, n_rows)) if ci < len(rows[r]) and rows[r][ci] != ""]
            is_num = bool(sample)
            for s in sample:
                try:
                    float(s)
                except ValueError:
                    is_num = False
                    break
            if is_num:
                arr = np.empty(n_rows, dtype=np.float64)
                try:
                    for r in range(n_rows):
                        v = rows[r][ci] if ci < len(rows[r]) else ""
                        arr[r] = float(v) if v != "" else np.nan
                    columns[cname] = arr
                    continue
                except ValueError:
                    pass
            columns[cname] = np.array(
                [rows[r][ci] if ci < len(rows[r]) else "" for r in range(n_rows)],
                dtype=object,
            )
        return DatasetContent(
            columns=columns,
            units=units,
            format=self.name,
            source_path=str(path),
        )


class TSVAdapter(CSVAdapter):
    name = "tsv"
    extensions = (".tsv", ".tab")
    delimiter = "\t"


class JSONAdapter(DataAdapter):
    name = "json"
    extensions = (".json",)

    def load(self, path: Path, **options: Any) -> DatasetContent:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, list):
            return _records_to_content(payload, fmt="json", source_path=path)
        if isinstance(payload, dict):
            # Check for columnar dict: {"col1": [...], "col2": [...]}
            if payload and all(isinstance(v, list) for v in payload.values()):
                lengths = {len(v) for v in payload.values()}
                if len(lengths) == 1:
                    columns: dict[str, np.ndarray] = {}
                    units: dict[str, str] = {}
                    for raw_k, vals in payload.items():
                        cname, unit = parse_column_unit(raw_k)
                        columns[cname] = infer_typed_array(vals)
                        if unit:
                            units[cname] = unit
                    return DatasetContent(
                        columns=columns,
                        units=units,
                        format="json",
                        source_path=str(path),
                    )
            # Check for wrapped records under common keys ("data", "records", "rows")
            for key in ("data", "records", "rows", "metrics", "results"):
                if isinstance(payload.get(key), list):
                    return _records_to_content(payload[key], fmt="json", source_path=path)
            # Fallback: single record
            return _records_to_content([payload], fmt="json", source_path=path)

        raise ValueError("JSON file must contain a list of objects or a columnar dictionary.")


class JSONLAdapter(DataAdapter):
    name = "jsonl"
    extensions = (".jsonl", ".ndjson")

    def load(self, path: Path, **options: Any) -> DatasetContent:
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
        return _records_to_content(records, fmt="jsonl", source_path=path)


def _records_to_content(
    records: list[Any], *, fmt: str, source_path: Path
) -> DatasetContent:
    if not records:
        return DatasetContent(columns={}, format=fmt, source_path=str(source_path))

    if not isinstance(records[0], dict):
        return DatasetContent(
            columns={"value": infer_typed_array(records)},
            format=fmt,
            source_path=str(source_path),
        )

    keys: list[str] = []
    seen: set[str] = set()
    for rec in records:
        if isinstance(rec, dict):
            for k in rec:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)

    columns: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {}
    units: dict[str, str] = {}
    for raw_k in keys:
        cname, unit = parse_column_unit(raw_k)
        vals = [rec.get(raw_k) if isinstance(rec, dict) else None for rec in records]
        # Detect list-valued vector column
        first_non_null = next((v for v in vals if v is not None), None)
        if isinstance(first_non_null, list) and all(
            isinstance(x, (int, float)) for x in first_non_null
        ):
            try:
                arrays[cname] = np.asarray(vals, dtype=np.float64)
                continue
            except Exception:
                pass
        columns[cname] = infer_typed_array(vals)
        if unit:
            units[cname] = unit

    return DatasetContent(
        columns=columns,
        arrays=arrays,
        units=units,
        format=fmt,
        source_path=str(source_path),
    )
