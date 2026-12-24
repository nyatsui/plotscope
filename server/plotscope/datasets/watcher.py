"""Real-time incremental log tailer for CSV and JSONL training logs.

Handles:
- Incremental byte-offset reads (never re-reads the entire file on append)
- Partial trailing lines buffered until newline arrives
- File truncation / inode replacement (triggers clean full reload)
- Resumed training with duplicate step/epoch values (detected & flagged)
- Multiple concurrent watched files
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Awaitable

import numpy as np

from plotscope.adapters.base import DatasetContent, infer_typed_array, parse_column_unit


@dataclass
class WatchState:
    dataset_id: str
    path: Path
    fmt: str  # "csv" | "tsv" | "jsonl"
    byte_offset: int = 0
    inode: int | None = None
    partial_line: str = ""
    headers: list[str] = field(default_factory=list)
    duplicate_steps: int = 0
    last_step_by_group: dict[str, float] = field(default_factory=dict)
    poll_interval_s: float = 0.5
    enabled: bool = True


@dataclass
class TailUpdate:
    dataset_id: str
    new_rows: int
    total_rows: int
    reset: bool = False
    duplicate_steps_detected: int = 0


def _append_rows_to_content(
    content: DatasetContent,
    new_records: list[dict[str, Any]],
) -> int:
    """Append parsed dict records onto an existing DatasetContent in place (monotonic sample_ids)."""
    if not new_records:
        return 0
    old_n = content.row_count
    added = len(new_records)

    # Discover all column keys (existing + any new keys)
    all_keys = list(content.columns.keys())
    for rec in new_records:
        for k in rec:
            if k not in content.columns:
                all_keys.append(k)

    for k in all_keys:
        new_vals = [rec.get(k) for rec in new_records]
        new_arr = infer_typed_array(new_vals)
        if k not in content.columns:
            # Pad old rows with NaN or empty string
            if np.issubdtype(new_arr.dtype, np.number):
                pad = np.full(old_n, np.nan, dtype=np.float64)
                content.columns[k] = np.concatenate([pad, new_arr.astype(np.float64)])
            else:
                pad = np.full(old_n, "", dtype=object)
                content.columns[k] = np.concatenate([pad, new_arr.astype(object)])
        else:
            old_arr = content.columns[k]
            if old_arr.dtype == new_arr.dtype:
                content.columns[k] = np.concatenate([old_arr, new_arr])
            elif np.issubdtype(old_arr.dtype, np.number) and np.issubdtype(new_arr.dtype, np.number):
                content.columns[k] = np.concatenate(
                    [old_arr.astype(np.float64), new_arr.astype(np.float64)]
                )
            else:
                content.columns[k] = np.concatenate(
                    [old_arr.astype(object), new_arr.astype(object)]
                )

    # Extend monotonic stable sample IDs
    next_id = int(content.sample_ids[-1]) + 1 if old_n > 0 else 0
    new_ids = np.arange(next_id, next_id + added, dtype=np.int64)
    content.sample_ids = np.concatenate([content.sample_ids, new_ids])
    return added


class IncrementalTailer:
    """Stateless-interface incremental reader for a single watched CSV/TSV/JSONL file."""

    def __init__(self, state: WatchState) -> None:
        self.state = state

    def sync_initial(self, content: DatasetContent) -> None:
        """Align offset with current end of file after initial full load."""
        st = self.state.path.stat()
        self.state.inode = st.st_ino
        self.state.byte_offset = st.st_size
        self.state.partial_line = ""
        if self.state.fmt in ("csv", "tsv"):
            self.state.headers = list(content.columns.keys())
        self._seed_last_steps(content)

    def _seed_last_steps(self, content: DatasetContent) -> None:
        step_col = next((c for c in ("step", "epoch", "iteration") if c in content.columns), None)
        if not step_col:
            return
        group_col = next((c for c in ("experiment", "run", "seed", "model") if c in content.columns), None)
        steps = content.columns[step_col]
        if not np.issubdtype(steps.dtype, np.number):
            return
        for i in range(len(steps)):
            g = str(content.columns[group_col][i]) if group_col else "__default__"
            v = float(steps[i])
            if np.isfinite(v):
                self.state.last_step_by_group[g] = v

    def poll_once(
        self,
        content: DatasetContent,
        reload_fn: Callable[[], DatasetContent],
    ) -> tuple[DatasetContent, TailUpdate | None]:
        """Check file for appended lines, partial lines, or truncation."""
        path = self.state.path
        if not path.exists():
            return content, None

        st = path.stat()
        # Detect truncation or file replacement (new inode or smaller file size)
        if (
            self.state.inode is not None
            and (st.st_ino != self.state.inode or st.st_size < self.state.byte_offset)
        ):
            reloaded = reload_fn()
            self.state.duplicate_steps = 0
            self.state.last_step_by_group.clear()
            self.sync_initial(reloaded)
            return reloaded, TailUpdate(
                dataset_id=self.state.dataset_id,
                new_rows=reloaded.row_count,
                total_rows=reloaded.row_count,
                reset=True,
                duplicate_steps_detected=0,
            )

        if st.st_size == self.state.byte_offset:
            return content, None

        with path.open("rb") as f:
            f.seek(self.state.byte_offset)
            chunk_bytes = f.read()
            self.state.byte_offset = f.tell()

        if not chunk_bytes:
            return content, None

        text = self.state.partial_line + chunk_bytes.decode("utf-8", errors="replace")
        # Separate complete lines from any trailing partial line (no newline yet)
        if text.endswith("\n") or text.endswith("\r"):
            complete_text = text
            self.state.partial_line = ""
        else:
            last_nl = max(text.rfind("\n"), text.rfind("\r"))
            if last_nl == -1:
                self.state.partial_line = text
                return content, None
            complete_text = text[: last_nl + 1]
            self.state.partial_line = text[last_nl + 1 :]

        lines = [ln for ln in complete_text.splitlines() if ln.strip()]
        if not lines:
            return content, None

        new_records = self._parse_lines(lines)
        if not new_records:
            return content, None

        dup_count = self._check_duplicate_steps(new_records)
        added = _append_rows_to_content(content, new_records)
        if dup_count > 0:
            self.state.duplicate_steps += dup_count
            content.metadata["duplicate_steps_detected"] = self.state.duplicate_steps

        return content, TailUpdate(
            dataset_id=self.state.dataset_id,
            new_rows=added,
            total_rows=content.row_count,
            reset=False,
            duplicate_steps_detected=self.state.duplicate_steps,
        )

    def _parse_lines(self, lines: list[str]) -> list[dict[str, Any]]:
        if self.state.fmt == "jsonl":
            records: list[dict[str, Any]] = []
            for ln in lines:
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        cleaned = {}
                        for k, v in obj.items():
                            cname, _ = parse_column_unit(k)
                            cleaned[cname] = v
                        records.append(cleaned)
                except json.JSONDecodeError:
                    # Ignore malformed partial line safely
                    continue
            return records

        delimiter = "\t" if self.state.fmt == "tsv" else ","
        reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
        records = []
        for row in reader:
            if not row:
                continue
            if not self.state.headers:
                self.state.headers = [parse_column_unit(h)[0] for h in row]
                continue
            rec = {
                h: (row[i] if i < len(row) else None)
                for i, h in enumerate(self.state.headers)
            }
            records.append(rec)
        return records

    def _check_duplicate_steps(self, records: list[dict[str, Any]]) -> int:
        dups = 0
        for rec in records:
            step_key = next((k for k in ("step", "epoch", "iteration") if k in rec), None)
            if not step_key:
                continue
            try:
                val = float(rec[step_key])
            except (TypeError, ValueError):
                continue
            group_key = next((k for k in ("experiment", "run", "seed", "model") if k in rec), None)
            g = str(rec[group_key]) if group_key else "__default__"
            prev = self.state.last_step_by_group.get(g)
            if prev is not None and val <= prev:
                dups += 1
            self.state.last_step_by_group[g] = val
        return dups


class LogWatchManager:
    """Manages async polling tasks for multiple live log files simultaneously."""

    def __init__(self) -> None:
        self._tailers: dict[str, IncrementalTailer] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def is_watching(self, dataset_id: str) -> bool:
        return dataset_id in self._tailers

    def watched_ids(self) -> list[str]:
        return list(self._tailers.keys())

    def start(
        self,
        dataset_id: str,
        path: Path,
        fmt: str,
        get_content: Callable[[], DatasetContent],
        set_content: Callable[[DatasetContent], None],
        reload_fn: Callable[[], DatasetContent],
        on_update: Callable[[TailUpdate], Awaitable[None]],
        poll_interval_s: float = 0.5,
    ) -> None:
        if fmt not in ("csv", "tsv", "jsonl"):
            raise ValueError(f"Live watching is supported for csv, tsv, and jsonl (got '{fmt}').")
        self.stop(dataset_id)
        state = WatchState(
            dataset_id=dataset_id,
            path=path,
            fmt=fmt,
            poll_interval_s=max(0.1, poll_interval_s),
        )
        tailer = IncrementalTailer(state)
        tailer.sync_initial(get_content())
        self._tailers[dataset_id] = tailer

        async def _loop() -> None:
            while state.enabled:
                await asyncio.sleep(state.poll_interval_s)
                try:
                    current = get_content()
                    updated_content, update = tailer.poll_once(current, reload_fn)
                    if update is not None:
                        set_content(updated_content)
                        await on_update(update)
                except asyncio.CancelledError:
                    break
                except Exception:
                    # Keep watching resiliently across transient write races
                    continue

        try:
            loop = asyncio.get_running_loop()
            self._tasks[dataset_id] = loop.create_task(_loop())
        except RuntimeError:
            # No running loop (sync test context); caller can invoke poll_dataset() directly
            pass

    def poll_dataset(
        self,
        dataset_id: str,
        get_content: Callable[[], DatasetContent],
        set_content: Callable[[DatasetContent], None],
        reload_fn: Callable[[], DatasetContent],
    ) -> TailUpdate | None:
        """Synchronously execute one incremental poll (useful in tests & sync scripts)."""
        tailer = self._tailers.get(dataset_id)
        if tailer is None:
            return None
        updated_content, update = tailer.poll_once(get_content(), reload_fn)
        if update is not None:
            set_content(updated_content)
        return update

    def stop(self, dataset_id: str) -> None:
        tailer = self._tailers.pop(dataset_id, None)
        if tailer:
            tailer.state.enabled = False
        task = self._tasks.pop(dataset_id, None)
        if task and not task.done():
            task.cancel()

    def stop_all(self) -> None:
        for did in list(self._tailers.keys()):
            self.stop(did)
