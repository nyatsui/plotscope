"""Tests for real-time incremental log watching (CSV & JSONL, partial lines, truncation, duplicate steps)."""

from __future__ import annotations

import json
from pathlib import Path

from plotscope.config import ServerConfig
from plotscope.datasets import DatasetManager
from plotscope.security import SecurityManager


def test_csv_incremental_partial_truncation_and_duplicate_steps(tmp_path: Path):
    dm = DatasetManager(SecurityManager(ServerConfig(workspace_roots=[tmp_path])))
    log_f = tmp_path / "train.csv"
    log_f.write_text("epoch,train_loss\n1,1.5\n2,1.1\n")
    entry = dm.register_file(log_f)

    async def noop(_):
        pass

    dm.start_watch(entry.dataset_id, noop, poll_interval_ms=200)

    # 1. Partial line written without newline -> buffered, no corrupt row emitted
    with log_f.open("a", encoding="utf-8") as f:
        f.write("3,0.85")
    upd = dm.poll_watch_once(entry.dataset_id)
    assert upd is None
    assert entry.content.row_count == 2

    # 2. Complete the partial line + add another row
    with log_f.open("a", encoding="utf-8") as f:
        f.write("\n4,0.62\n")
    upd = dm.poll_watch_once(entry.dataset_id)
    assert upd is not None and upd.new_rows == 2 and upd.total_rows == 4 and not upd.reset
    assert list(entry.content.sample_ids) == [0, 1, 2, 3]

    # 3. Resumed training writes duplicate epoch (epoch=3 again) -> detected & preserved
    with log_f.open("a", encoding="utf-8") as f:
        f.write("3,0.79\n")
    upd_dup = dm.poll_watch_once(entry.dataset_id)
    assert upd_dup is not None and upd_dup.duplicate_steps_detected >= 1
    assert entry.content.row_count == 5

    # 4. File truncation -> clean full reload
    log_f.write_text("epoch,train_loss\n1,2.0\n")
    upd_trunc = dm.poll_watch_once(entry.dataset_id)
    assert upd_trunc is not None and upd_trunc.reset is True and upd_trunc.total_rows == 1
    dm.stop_watch(entry.dataset_id)


def test_jsonl_concurrent_watches(tmp_path: Path):
    dm = DatasetManager(SecurityManager(ServerConfig(workspace_roots=[tmp_path])))
    f1 = tmp_path / "run1.jsonl"
    f2 = tmp_path / "run2.jsonl"
    f1.write_text(json.dumps({"step": 1, "loss": 1.0}) + "\n")
    f2.write_text(json.dumps({"step": 1, "loss": 2.0}) + "\n")
    e1 = dm.register_file(f1)
    e2 = dm.register_file(f2)

    async def noop(_):
        pass

    dm.start_watch(e1.dataset_id, noop)
    dm.start_watch(e2.dataset_id, noop)
    assert set(dm.watcher.watched_ids()) == {e1.dataset_id, e2.dataset_id}

    with f1.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 2, "loss": 0.7}) + "\n")
    with f2.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 2, "loss": 1.4}) + "\n")

    u1 = dm.poll_watch_once(e1.dataset_id)
    u2 = dm.poll_watch_once(e2.dataset_id)
    assert u1 and u1.new_rows == 1 and u2 and u2.new_rows == 1
    dm.watcher.stop_all()
