"""Layers 4 & 5: PlotSpec, Auto Mode, and Visualization Backend."""

from plotscope.plots.builders import PlotTypeRegistry, RenderContext, RenderResult, build_default_plot_registry
from plotscope.plots.manager import PlotManager, PlotRecord
from plotscope.plots.spec import PLOT_TYPES, PlotSpec, PlotValidationError, validate_plot_spec_against_datasets
from plotscope.plots.suggest import suggest_plots

__all__ = [
    "PLOT_TYPES",
    "PlotManager",
    "PlotRecord",
    "PlotSpec",
    "PlotTypeRegistry",
    "PlotValidationError",
    "RenderContext",
    "RenderResult",
    "build_default_plot_registry",
    "suggest_plots",
    "validate_plot_spec_against_datasets",
]
