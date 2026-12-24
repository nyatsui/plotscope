"""Layer 2: Dataset Manager package."""

from plotscope.datasets.downsampling import (
    downsample_lttb,
    downsample_minmax_envelope,
    select_downsampled_indices,
    viewport_indices,
)
from plotscope.datasets.manager import DatasetEntry, DatasetManager
from plotscope.datasets.watcher import IncrementalTailer, LogWatchManager, TailUpdate

__all__ = [
    "DatasetEntry",
    "DatasetManager",
    "IncrementalTailer",
    "LogWatchManager",
    "TailUpdate",
    "downsample_lttb",
    "downsample_minmax_envelope",
    "select_downsampled_indices",
    "viewport_indices",
]
