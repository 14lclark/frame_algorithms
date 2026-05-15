"""
Rendering backends.

A backend turns a :class:`~frameflow.viz.spec.FigureSpec` into a
:class:`RenderedFigure` that wraps native plot objects (matplotlib ``Figure``,
bokeh ``LayoutDOM``, ...). Calling ``rendered.save(path)`` writes an artifact
**without** closing or discarding the underlying figure, so callers can keep
modifying it (decorating axes, hooking events, embedding in a notebook, ...).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from frameflow.viz.spec import FigureSpec


@runtime_checkable
class RenderedFigure(Protocol):
    """A rendered figure that can be saved while remaining usable in memory."""

    num_snapshots: int

    def save(self, path: str | Path, **opts: Any) -> Path: ...

    def set_snapshot(self, snapshot_index: int) -> None: ...


class FigureBackend(Protocol):
    """A renderer for :class:`FigureSpec` instances."""

    def render(self, spec: FigureSpec) -> RenderedFigure: ...
