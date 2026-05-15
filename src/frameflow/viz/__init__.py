"""
Domain-agnostic plotting library plus pre-built applications.

The **core** is independent of frameflow's domain concepts. It revolves around a
single description type — :class:`FigureSpec` — composed from glyphs over
generic data sources (:class:`StaticVectorData` / :class:`SnapshotVectorData` /
:class:`PrefixVectorData`), arranged into :class:`PanelSpec` panels on a
:class:`GridLayout`. Animation is snapshot-based via :class:`AnimationTiming`.

Each backend (:class:`MatplotlibBackend`, :class:`BokehBackend`) renders a
``FigureSpec`` into a :class:`RenderedFigure` that exposes the live native
figure and supports ``save()`` without closing or discarding the underlying
plot. The same ``FigureSpec`` can be rendered to multiple backends.

The **applications** subpackage hosts higher-level wrappers (currently
:mod:`frameflow.viz.applications.recovery_stem`) that turn a frameflow run
result into a ``FigureSpec``.
"""

from __future__ import annotations

from frameflow.viz.animation import (
    AnimationTiming,
    frame_index_for_each_movie_frame,
    repeat_counts_for_animation,
)
from frameflow.viz.applications.recovery_stem import (
    RecoveryStemFigureConfig,
    activation_rhs_coefficients,
    activation_rhs_vector,
    build_recovery_stem_figure_spec,
    recovery_analysis_coefficient_timeseries,
    recovery_error_timeseries,
    recovery_estimate_timeseries,
)
from frameflow.viz.backends import FigureBackend, RenderedFigure
from frameflow.viz.backends.bokeh_backend import BokehBackend, BokehRenderedFigure
from frameflow.viz.backends.matplotlib_backend import (
    MatplotlibBackend,
    MatplotlibRenderedFigure,
)
from frameflow.viz.panels import make_growing_trace_panel, make_stem_panel
from frameflow.viz.spec import (
    FigureSpec,
    Glyph,
    GlyphData,
    GlyphStyle,
    GridLayout,
    LegendSpec,
    LineGlyph,
    PanelSpec,
    PrefixVectorData,
    ScatterGlyph,
    SnapshotVectorData,
    StaticVectorData,
    StemGlyph,
)
from frameflow.viz.trace_extract import (
    auto_ylim_from_arrays,
    field_from_first_row,
    field_per_step_with_fallback,
    stack_field_from_trace,
)

__all__ = [
    "AnimationTiming",
    "BokehBackend",
    "BokehRenderedFigure",
    "FigureBackend",
    "FigureSpec",
    "Glyph",
    "GlyphData",
    "GlyphStyle",
    "GridLayout",
    "LegendSpec",
    "LineGlyph",
    "MatplotlibBackend",
    "MatplotlibRenderedFigure",
    "PanelSpec",
    "PrefixVectorData",
    "RecoveryStemFigureConfig",
    "RenderedFigure",
    "ScatterGlyph",
    "SnapshotVectorData",
    "StaticVectorData",
    "StemGlyph",
    "activation_rhs_coefficients",
    "activation_rhs_vector",
    "auto_ylim_from_arrays",
    "build_recovery_stem_figure_spec",
    "field_from_first_row",
    "field_per_step_with_fallback",
    "frame_index_for_each_movie_frame",
    "make_growing_trace_panel",
    "make_stem_panel",
    "recovery_analysis_coefficient_timeseries",
    "recovery_error_timeseries",
    "recovery_estimate_timeseries",
    "repeat_counts_for_animation",
    "stack_field_from_trace",
]
