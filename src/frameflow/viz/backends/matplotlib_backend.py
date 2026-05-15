"""
Matplotlib backend.

Builds a :class:`matplotlib.figure.Figure` from a
:class:`~frameflow.viz.spec.FigureSpec`, caching one artist (or set of artists)
per glyph and updating those artists in place when the snapshot index changes.
``save()`` does **not** close the figure; the returned handle remains usable
for further decoration or display.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from frameflow.viz.spec import (
    FigureSpec,
    Glyph,
    LegendSpec,
    LineGlyph,
    PanelSpec,
    ScatterGlyph,
    StaticVectorData,
    StemGlyph,
)

if TYPE_CHECKING:
    from matplotlib.animation import FuncAnimation
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


SnapshotSetter = Callable[[int], None]


class AnimationTimingHandle:
    """Tiny container for the precomputed timing arrays we need to (re)build a FuncAnimation."""

    __slots__ = ("fps", "frame_to_snapshot", "interval_ms")

    def __init__(self, fps: float, frame_to_snapshot: npt.NDArray[np.int64], interval_ms: int):
        self.fps = float(fps)
        self.frame_to_snapshot = frame_to_snapshot
        self.interval_ms = int(interval_ms)


def _stem_segments(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> list[list[tuple[float, float]]]:
    return [[(float(xi), 0.0), (float(xi), float(yi))] for xi, yi in zip(x, y, strict=True)]


def _add_stem(ax: Axes, glyph: StemGlyph) -> SnapshotSetter | None:
    s = glyph.style
    x0, y0 = glyph.data.at_snapshot(0)
    container = ax.stem(
        x0,
        y0,
        linefmt=f"{s.color}-",
        markerfmt=f"{s.color}o",
        basefmt=s.basefmt,
        label=s.label,
    )
    container.markerline.set_markersize(s.marker_size)
    container.stemlines.set_linewidth(s.line_width)
    if isinstance(glyph.data, StaticVectorData):
        return None

    data = glyph.data

    def update(k: int) -> None:
        xk, yk = data.at_snapshot(k)
        container.markerline.set_data(xk, yk)
        container.stemlines.set_segments(_stem_segments(xk, yk))

    return update


def _add_line(ax: Axes, glyph: LineGlyph) -> SnapshotSetter | None:
    s = glyph.style
    x0, y0 = glyph.data.at_snapshot(0)
    marker = "o" if s.marker_size > 0 else None
    (line,) = ax.plot(
        x0,
        y0,
        color=s.color,
        linewidth=s.line_width,
        marker=marker,
        markersize=s.marker_size,
        label=s.label,
    )
    if isinstance(glyph.data, StaticVectorData):
        return None

    data = glyph.data

    def update(k: int) -> None:
        xk, yk = data.at_snapshot(k)
        line.set_data(xk, yk)

    return update


def _add_scatter(ax: Axes, glyph: ScatterGlyph) -> SnapshotSetter | None:
    s = glyph.style
    x0, y0 = glyph.data.at_snapshot(0)
    coll = ax.scatter(
        x0,
        y0,
        c=s.color,
        s=float(s.marker_size) ** 2,
        label=s.label,
    )
    if isinstance(glyph.data, StaticVectorData):
        return None

    data = glyph.data

    def update(k: int) -> None:
        xk, yk = data.at_snapshot(k)
        coll.set_offsets(np.column_stack([xk, yk]))

    return update


def _add_glyph(ax: Axes, glyph: Glyph) -> SnapshotSetter | None:
    if isinstance(glyph, StemGlyph):
        return _add_stem(ax, glyph)
    if isinstance(glyph, LineGlyph):
        return _add_line(ax, glyph)
    return _add_scatter(ax, glyph)


def _apply_legend(ax: Axes, legend: LegendSpec) -> None:
    if not legend.visible:
        return
    loc = legend.location
    if loc == "outside_right":
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.5,
            framealpha=1.0,
        )
    elif loc == "top_right":
        ax.legend(loc="upper right")
    elif loc == "top_left":
        ax.legend(loc="upper left")
    elif loc == "bottom_right":
        ax.legend(loc="lower right")
    elif loc == "bottom_left":
        ax.legend(loc="lower left")


def _setup_panel(fig: Figure, gs: Any, panel: PanelSpec) -> tuple[Axes, list[SnapshotSetter]]:
    ax = fig.add_subplot(
        gs[
            panel.row : panel.row + panel.row_span,
            panel.col : panel.col + panel.col_span,
        ]
    )
    ax.set_xlabel(panel.x_label)
    ax.set_ylabel(panel.y_label)
    if panel.x_lim is not None:
        ax.set_xlim(*panel.x_lim)
    if panel.y_lim is not None:
        ax.set_ylim(*panel.y_lim)
    if panel.grid:
        ax.grid(True, alpha=0.3)

    setters: list[SnapshotSetter] = []
    for glyph in panel.glyphs:
        upd = _add_glyph(ax, glyph)
        if upd is not None:
            setters.append(upd)

    if panel.legend is not None and panel.legend.visible:
        _apply_legend(ax, panel.legend)

    return ax, setters


def _video_suffixes() -> frozenset[str]:
    return frozenset({".gif", ".mp4", ".mov", ".mkv"})


class MatplotlibRenderedFigure:
    """
    Live matplotlib output.

    Wraps the :class:`matplotlib.figure.Figure` plus a per-snapshot update plan.
    The handle does **not** retain a long-lived :class:`FuncAnimation`; saving
    to a video format builds one on demand, writes it, then discards it. That
    avoids matplotlib's first-draw behavior of resetting an animated figure to
    frame 0 whenever ``savefig`` is called, which would otherwise clobber
    :meth:`set_snapshot`.

    Call :meth:`set_snapshot` to scrub to a specific snapshot index, or
    :meth:`build_animation` to obtain an explicit :class:`FuncAnimation` (e.g.
    for embedding in a notebook).
    """

    def __init__(
        self,
        figure: Figure,
        axes_by_name: dict[str, Axes],
        snapshot_setters: Iterable[SnapshotSetter],
        num_snapshots: int,
        animation_spec: AnimationTimingHandle | None,
    ) -> None:
        self.figure = figure
        self.axes_by_name: dict[str, Axes] = dict(axes_by_name)
        self._snapshot_setters = list(snapshot_setters)
        self.num_snapshots = int(num_snapshots)
        self._animation_spec = animation_spec

    @property
    def is_animated(self) -> bool:
        return self._animation_spec is not None

    def set_snapshot(self, snapshot_index: int) -> None:
        """Update every artist to display snapshot ``snapshot_index`` (0-indexed)."""
        if not 0 <= snapshot_index < self.num_snapshots:
            msg = f"snapshot_index must be in [0, {self.num_snapshots}); got {snapshot_index}"
            raise ValueError(msg)
        for setter in self._snapshot_setters:
            setter(snapshot_index)
        self.figure.canvas.draw_idle()

    def build_animation(self) -> FuncAnimation:
        """
        Build a fresh :class:`FuncAnimation` driving this figure.

        Returns a new ``FuncAnimation`` on every call. Callers that hold onto
        the returned object should keep :attr:`figure` alive too.
        """
        from matplotlib.animation import FuncAnimation

        if self._animation_spec is None:
            msg = "no animation timing on this figure (set FigureSpec.animation)"
            raise ValueError(msg)
        setters = self._snapshot_setters
        frame_to_snap = self._animation_spec.frame_to_snapshot
        interval_ms = self._animation_spec.interval_ms

        def draw_frame(i: int) -> list[Any]:
            k = int(frame_to_snap[i])
            for setter in setters:
                setter(k)
            return []

        return FuncAnimation(
            self.figure,
            draw_frame,
            frames=int(frame_to_snap.size),
            interval=interval_ms,
            blit=False,
            cache_frame_data=False,
        )

    def save(
        self,
        path: str | Path,
        *,
        dpi: int | None = None,
        fps: float | None = None,
    ) -> Path:
        """
        Write the figure to disk **without closing it**.

        Video / GIF suffixes build a fresh :class:`FuncAnimation` and save it;
        anything else uses :meth:`Figure.savefig` of the current artist state
        (call :meth:`set_snapshot` first to pick a specific frame).
        """
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()
        real_dpi = int(dpi) if dpi is not None else int(self.figure.get_dpi())
        if suffix in _video_suffixes():
            if self._animation_spec is None:
                msg = f"cannot save {suffix!r} from a static figure; use .png/.svg/.pdf instead"
                raise ValueError(msg)
            real_fps = float(fps) if fps is not None else float(self._animation_spec.fps)
            real_fps = max(1.0, real_fps)
            anim = self.build_animation()
            try:
                if suffix == ".gif":
                    from matplotlib.animation import PillowWriter

                    anim.save(out, writer=PillowWriter(fps=int(round(real_fps))), dpi=real_dpi)
                else:
                    anim.save(out, fps=int(round(real_fps)), dpi=real_dpi)
            finally:
                anim.event_source.stop()
        else:
            self.figure.savefig(out, dpi=real_dpi)
        return out


class MatplotlibBackend:
    """Render a :class:`FigureSpec` with matplotlib."""

    def render(self, spec: FigureSpec) -> MatplotlibRenderedFigure:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=spec.figsize, dpi=spec.dpi, layout="constrained")
        if spec.title is not None:
            fig.suptitle(spec.title)

        gs_kwargs: dict[str, Any] = {}
        if spec.grid.width_ratios is not None:
            gs_kwargs["width_ratios"] = list(spec.grid.width_ratios)
        if spec.grid.height_ratios is not None:
            gs_kwargs["height_ratios"] = list(spec.grid.height_ratios)
        gs = fig.add_gridspec(spec.grid.rows, spec.grid.cols, **gs_kwargs)

        axes_by_name: dict[str, Axes] = {}
        snapshot_setters: list[SnapshotSetter] = []
        title_updaters: list[SnapshotSetter] = []
        for panel in spec.panels:
            ax, setters = _setup_panel(fig, gs, panel)
            axes_by_name[panel.name] = ax
            snapshot_setters.extend(setters)
            base = panel.title or ""
            if panel.title_includes_snapshot:
                ax_for_title, base_title, total = ax, base, spec.num_snapshots

                def make_updater(
                    ax_t: Axes = ax_for_title,
                    b: str = base_title,
                    n: int = total,
                ) -> SnapshotSetter:
                    def setter(k: int) -> None:
                        suffix = f"snapshot {k + 1}/{n}"
                        ax_t.set_title(f"{b} — {suffix}" if b else suffix)

                    return setter

                title_updaters.append(make_updater())
            elif base:
                ax.set_title(base)

        all_setters = [*snapshot_setters, *title_updaters]
        for setter in all_setters:
            setter(0)

        timing_handle: AnimationTimingHandle | None = None
        if spec.animation is not None and spec.num_snapshots > 1:
            timing_handle = AnimationTimingHandle(
                fps=spec.animation.fps,
                frame_to_snapshot=spec.animation.frame_to_snapshot(spec.num_snapshots),
                interval_ms=spec.animation.interval_ms(),
            )

        return MatplotlibRenderedFigure(
            figure=fig,
            axes_by_name=axes_by_name,
            snapshot_setters=all_setters,
            num_snapshots=spec.num_snapshots,
            animation_spec=timing_handle,
        )
