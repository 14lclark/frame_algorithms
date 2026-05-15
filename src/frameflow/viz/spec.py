"""
Backend-agnostic plot specification dataclasses.

Nothing in this module knows about ``frameflow``-domain semantics (estimates,
rhs, traces). Specs describe **glyphs** (stem / line / scatter) over generic
**data sources** (static, per-snapshot, growing-prefix), arranged into
**panels** on a **grid**. A :class:`FigureSpec` is a reusable description; a
backend's ``render(spec)`` produces a live figure handle from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from frameflow.viz.animation import AnimationTiming

LegendLocation = Literal[
    "outside_right",
    "top_right",
    "top_left",
    "bottom_right",
    "bottom_left",
]


@dataclass(frozen=True)
class GlyphStyle:
    """Visual style shared by all glyph kinds."""

    label: str | None = None
    color: str = "C0"
    line_width: float = 2.0
    marker_size: float = 7.0
    basefmt: str = "k-"


@dataclass(frozen=True, eq=False)
class StaticVectorData:
    """Same ``(x, y)`` at every snapshot. Shapes: ``x``: ``(n,)``, ``y``: ``(n,)``."""

    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]

    def at_snapshot(
        self, snapshot_index: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        del snapshot_index
        return self.x, self.y


@dataclass(frozen=True, eq=False)
class SnapshotVectorData:
    """One full vector per snapshot. Shapes: ``x``: ``(n,)``, ``ys``: ``(n_snap, n)``."""

    x: npt.NDArray[np.float64]
    ys: npt.NDArray[np.float64]

    def at_snapshot(
        self, snapshot_index: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return self.x, self.ys[snapshot_index]


@dataclass(frozen=True, eq=False)
class PrefixVectorData:
    """
    Growing prefix.

    Shapes: ``x``: ``(n_snap,)``, ``y``: ``(n_snap,)``. At snapshot ``k`` the glyph
    renders ``x[: k + 1]`` and ``y[: k + 1]``.
    """

    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]

    def at_snapshot(
        self, snapshot_index: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return self.x[: snapshot_index + 1], self.y[: snapshot_index + 1]


GlyphData = StaticVectorData | SnapshotVectorData | PrefixVectorData


@dataclass(frozen=True)
class StemGlyph:
    """Vertical lines from ``y = 0`` to each ``(x_i, y_i)`` with a marker on top."""

    data: GlyphData
    style: GlyphStyle = field(default_factory=GlyphStyle)


@dataclass(frozen=True)
class LineGlyph:
    """Polyline through the data points."""

    data: GlyphData
    style: GlyphStyle = field(default_factory=GlyphStyle)


@dataclass(frozen=True)
class ScatterGlyph:
    """Marker-only scatter."""

    data: GlyphData
    style: GlyphStyle = field(default_factory=GlyphStyle)


Glyph = StemGlyph | LineGlyph | ScatterGlyph


@dataclass(frozen=True)
class LegendSpec:
    location: LegendLocation = "outside_right"
    visible: bool = True


@dataclass(frozen=True)
class PanelSpec:
    """One axes in the figure grid, with any number of glyphs."""

    name: str
    row: int = 0
    col: int = 0
    row_span: int = 1
    col_span: int = 1
    title: str | None = None
    x_label: str = ""
    y_label: str = ""
    x_lim: tuple[float, float] | None = None
    y_lim: tuple[float, float] | None = None
    grid: bool = True
    legend: LegendSpec | None = None
    glyphs: tuple[Glyph, ...] = ()
    title_includes_snapshot: bool = False


@dataclass(frozen=True)
class GridLayout:
    rows: int = 1
    cols: int = 1
    width_ratios: tuple[float, ...] | None = None
    height_ratios: tuple[float, ...] | None = None


@dataclass(frozen=True)
class FigureSpec:
    """
    Full backend-agnostic description of a figure.

    ``figsize`` and ``dpi`` are matplotlib-only hints. ``num_snapshots`` is the
    extent of any snapshot-indexed data; it must equal the leading dimension of
    every :class:`SnapshotVectorData` / :class:`PrefixVectorData` glyph in the
    spec. ``animation`` is matplotlib timing; bokeh ignores it. ``num_snapshots
    == 1`` (or ``animation is None``) produces a static figure.
    """

    panels: tuple[PanelSpec, ...]
    grid: GridLayout = field(default_factory=GridLayout)
    figsize: tuple[float, float] = (9.0, 5.0)
    dpi: int = 120
    title: str | None = None
    num_snapshots: int = 1
    animation: AnimationTiming | None = None
