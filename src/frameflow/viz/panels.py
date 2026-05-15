"""
Generic panel composers.

These build :class:`~frameflow.viz.spec.PanelSpec` objects out of arbitrary
glyphs. They don't carry any domain-specific defaults (no ``target`` /
``estimate`` / ``rhs``); each glyph is passed in already styled. Applications
that want a single-call API (e.g. a stem panel with a fixed reference + moving
estimate + optional extras) compose those defaults in their own builder.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from frameflow.viz.spec import (
    GlyphStyle,
    LegendSpec,
    LineGlyph,
    PanelSpec,
    PrefixVectorData,
    SnapshotVectorData,
    StaticVectorData,
    StemGlyph,
)
from frameflow.viz.trace_extract import auto_ylim_from_arrays


def _y_arrays_for_ylim(glyphs: Sequence[StemGlyph | LineGlyph]) -> list[npt.NDArray[np.float64]]:
    arrays: list[npt.NDArray[np.float64]] = []
    for g in glyphs:
        d = g.data
        if isinstance(d, StaticVectorData):
            arrays.append(d.y)
        elif isinstance(d, SnapshotVectorData):
            arrays.append(d.ys)
        elif isinstance(d, PrefixVectorData):
            arrays.append(d.y)
    return arrays


def make_stem_panel(
    name: str,
    glyphs: Sequence[StemGlyph],
    *,
    row: int = 0,
    col: int = 0,
    row_span: int = 1,
    col_span: int = 1,
    title: str | None = None,
    title_includes_snapshot: bool = False,
    x_label: str = "",
    y_label: str = "value",
    legend: LegendSpec | None = None,
    grid: bool = True,
    x_lim: tuple[float, float] | None = None,
    y_lim: tuple[float, float] | None = None,
    auto_ylim: bool = True,
) -> PanelSpec:
    """
    Wrap a sequence of :class:`StemGlyph` into a :class:`PanelSpec`.

    When ``y_lim is None`` and ``auto_ylim`` is true the vertical limits are
    computed via :func:`auto_ylim_from_arrays` over every glyph's ``y`` data.
    """
    if y_lim is None and auto_ylim:
        y_lim = auto_ylim_from_arrays(*_y_arrays_for_ylim(list(glyphs)))
    return PanelSpec(
        name=name,
        row=row,
        col=col,
        row_span=row_span,
        col_span=col_span,
        title=title,
        x_label=x_label,
        y_label=y_label,
        x_lim=x_lim,
        y_lim=y_lim,
        grid=grid,
        legend=legend,
        glyphs=tuple(glyphs),
        title_includes_snapshot=title_includes_snapshot,
    )


def make_growing_trace_panel(
    name: str,
    *,
    x_values: npt.NDArray[np.floating[Any]],
    y_values: npt.NDArray[np.floating[Any]],
    style: GlyphStyle | None = None,
    row: int = 0,
    col: int = 0,
    row_span: int = 1,
    col_span: int = 1,
    title: str | None = None,
    title_includes_snapshot: bool = False,
    x_label: str = "snapshot",
    y_label: str = "",
    legend: LegendSpec | None = None,
    grid: bool = True,
    x_lim: tuple[float, float] | None = None,
    y_lim: tuple[float, float] | None = None,
    auto_ylim: bool = True,
) -> PanelSpec:
    """
    Single-glyph panel whose :class:`LineGlyph` over a :class:`PrefixVectorData`
    grows by one sample per snapshot.
    """
    xs = np.asarray(x_values, dtype=np.float64).reshape(-1)
    ys = np.asarray(y_values, dtype=np.float64).reshape(-1)
    if xs.size != ys.size:
        msg = f"x_values and y_values must have the same length, got {xs.size} and {ys.size}"
        raise ValueError(msg)
    line = LineGlyph(
        data=PrefixVectorData(x=xs, y=ys),
        style=style if style is not None else GlyphStyle(),
    )
    if y_lim is None and auto_ylim:
        y_lim = auto_ylim_from_arrays(ys, margin=0.06)
    return PanelSpec(
        name=name,
        row=row,
        col=col,
        row_span=row_span,
        col_span=col_span,
        title=title,
        x_label=x_label,
        y_label=y_label,
        x_lim=x_lim,
        y_lim=y_lim,
        grid=grid,
        legend=legend,
        glyphs=(line,),
        title_includes_snapshot=title_includes_snapshot,
    )
