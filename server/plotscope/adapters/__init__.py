"""Data Adapter registry factory."""

from plotscope.adapters.base import AdapterRegistry, ColumnMeta, DataAdapter, DatasetContent
from plotscope.adapters.extended import (
    HDF5Adapter,
    KITTIAdapter,
    ParquetAdapter,
    TUMAdapter,
    TensorBoardAdapter,
    from_torch_tensor,
)
from plotscope.adapters.numpy_adapter import NPYAdapter, NPZAdapter
from plotscope.adapters.tabular import CSVAdapter, JSONAdapter, JSONLAdapter, TSVAdapter


def build_default_registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    # Order matters for .txt heuristic adapters (TUM/KITTI before generic)
    registry.register(CSVAdapter())
    registry.register(TSVAdapter())
    registry.register(JSONAdapter())
    registry.register(JSONLAdapter())
    registry.register(NPYAdapter())
    registry.register(NPZAdapter())
    registry.register(ParquetAdapter())
    registry.register(HDF5Adapter())
    registry.register(TUMAdapter())
    registry.register(KITTIAdapter())
    registry.register(TensorBoardAdapter())
    return registry


__all__ = [
    "AdapterRegistry",
    "ColumnMeta",
    "DataAdapter",
    "DatasetContent",
    "build_default_registry",
    "from_torch_tensor",
]
