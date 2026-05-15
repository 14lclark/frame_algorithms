"""
Bokeh backend.

Renders a :class:`~frameflow.viz.spec.FigureSpec` as a standalone Bokeh
``LayoutDOM`` with one ``figure`` per panel, snapshot-animated glyphs driven by
a ``Slider`` + ``CustomJS`` callback. ``save()`` writes HTML without disposing
the layout.

Compromises vs. matplotlib:

- Bokeh has no native stem; stems are rendered as ``segment`` + ``scatter``.
- The ``LegendSpec.location`` value ``"outside_right"`` collapses to ``"top_right"``
  (inline) for Bokeh, which doesn't support outside-axes legends out of the box.
- ``AnimationTiming.fps`` / hold times are ignored; the slider scrubs at user
  pace with one step per snapshot.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from frameflow.viz.spec import (
    FigureSpec,
    Glyph,
    LegendSpec,
    LineGlyph,
    PanelSpec,
    PrefixVectorData,
    ScatterGlyph,
    SnapshotVectorData,
    StaticVectorData,
    StemGlyph,
)

if TYPE_CHECKING:
    from bokeh.layouts import LayoutDOM
    from bokeh.models import ColumnDataSource, Slider
    from bokeh.plotting import figure as BokehFigure


_BOKEH_LEGEND_LOC: dict[str, str] = {
    "outside_right": "top_right",
    "top_right": "top_right",
    "top_left": "top_left",
    "bottom_right": "bottom_right",
    "bottom_left": "bottom_left",
}


# matplotlib's default ``tab10`` palette, indexed by the "C0".."C9" shortcuts so
# specs that use those names render with the same colors in bokeh.
_MPL_TAB10: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


def _color_to_bokeh(color: str) -> str:
    """Translate ``"C0"``..``"C9"`` matplotlib aliases into hex; pass everything else through."""
    if len(color) == 2 and color[0] in "Cc" and color[1].isdigit():
        return _MPL_TAB10[int(color[1])]
    return color


def _legend_kw(label: str | None, legend: LegendSpec | None) -> dict[str, str]:
    if label is None or legend is None or not legend.visible:
        return {}
    return {"legend_label": label}


def _add_stem_to_panel(
    fig: BokehFigure,
    glyph: StemGlyph,
    panel_legend: LegendSpec | None,
) -> tuple[ColumnDataSource, str | None]:
    from bokeh.models import ColumnDataSource

    x0, y0 = glyph.data.at_snapshot(0)
    src = ColumnDataSource(
        data={
            "x": np.asarray(x0, dtype=np.float64).copy(),
            "y": np.asarray(y0, dtype=np.float64).copy(),
            "zero": np.zeros_like(x0, dtype=np.float64),
        }
    )
    s = glyph.style
    color = _color_to_bokeh(s.color)
    kw = _legend_kw(s.label, panel_legend)
    fig.segment(
        x0="x",
        y0="zero",
        x1="x",
        y1="y",
        source=src,
        line_color=color,
        line_width=s.line_width,
        **kw,
    )
    fig.scatter(
        x="x",
        y="y",
        source=src,
        marker="circle",
        color=color,
        size=s.marker_size,
        **kw,
    )
    mode = _animation_mode(glyph)
    return src, mode


def _add_line_to_panel(
    fig: BokehFigure,
    glyph: LineGlyph,
    panel_legend: LegendSpec | None,
) -> tuple[ColumnDataSource, str | None]:
    from bokeh.models import ColumnDataSource

    x0, y0 = glyph.data.at_snapshot(0)
    src = ColumnDataSource(
        data={
            "x": np.asarray(x0, dtype=np.float64).copy(),
            "y": np.asarray(y0, dtype=np.float64).copy(),
        }
    )
    s = glyph.style
    color = _color_to_bokeh(s.color)
    kw = _legend_kw(s.label, panel_legend)
    fig.line(x="x", y="y", source=src, color=color, line_width=s.line_width, **kw)
    if s.marker_size > 0:
        fig.scatter(
            x="x",
            y="y",
            source=src,
            marker="circle",
            color=color,
            size=s.marker_size,
            **kw,
        )
    mode = _animation_mode(glyph)
    return src, mode


def _add_scatter_to_panel(
    fig: BokehFigure,
    glyph: ScatterGlyph,
    panel_legend: LegendSpec | None,
) -> tuple[ColumnDataSource, str | None]:
    from bokeh.models import ColumnDataSource

    x0, y0 = glyph.data.at_snapshot(0)
    src = ColumnDataSource(
        data={
            "x": np.asarray(x0, dtype=np.float64).copy(),
            "y": np.asarray(y0, dtype=np.float64).copy(),
        }
    )
    s = glyph.style
    color = _color_to_bokeh(s.color)
    kw = _legend_kw(s.label, panel_legend)
    fig.scatter(
        x="x",
        y="y",
        source=src,
        marker="circle",
        color=color,
        size=s.marker_size,
        **kw,
    )
    mode = _animation_mode(glyph)
    return src, mode


def _animation_mode(glyph: Glyph) -> str | None:
    if isinstance(glyph.data, StaticVectorData):
        return None
    if isinstance(glyph.data, SnapshotVectorData):
        return "snapshot"
    if isinstance(glyph.data, PrefixVectorData):
        return "prefix"
    return None


def _payload_for_glyph(glyph: Glyph) -> dict[str, Any]:
    """JS-friendly payload describing how to update a glyph's CDS at snapshot ``i``."""
    if isinstance(glyph.data, SnapshotVectorData):
        return {
            "ys": [
                np.asarray(glyph.data.ys[i], dtype=np.float64).tolist()
                for i in range(glyph.data.ys.shape[0])
            ],
        }
    if isinstance(glyph.data, PrefixVectorData):
        return {
            "x_all": np.asarray(glyph.data.x, dtype=np.float64).tolist(),
            "y_all": np.asarray(glyph.data.y, dtype=np.float64).tolist(),
        }
    return {}


def _add_glyph_to_panel(
    fig: BokehFigure, glyph: Glyph, panel_legend: LegendSpec | None
) -> tuple[ColumnDataSource, str | None]:
    if isinstance(glyph, StemGlyph):
        return _add_stem_to_panel(fig, glyph, panel_legend)
    if isinstance(glyph, LineGlyph):
        return _add_line_to_panel(fig, glyph, panel_legend)
    if isinstance(glyph, ScatterGlyph):
        return _add_scatter_to_panel(fig, glyph, panel_legend)
    msg = f"unsupported glyph type: {type(glyph).__name__}"
    raise TypeError(msg)


def _build_panel_figure(
    panel: PanelSpec,
) -> tuple[BokehFigure, list[tuple[Any, str, dict[str, Any]]]]:
    from bokeh.plotting import figure

    fig = figure(
        width=480,
        height=380,
        title=panel.title or "",
        x_axis_label=panel.x_label,
        y_axis_label=panel.y_label,
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )
    if panel.x_lim is not None:
        fig.x_range.start = panel.x_lim[0]
        fig.x_range.end = panel.x_lim[1]
    if panel.y_lim is not None:
        fig.y_range.start = panel.y_lim[0]
        fig.y_range.end = panel.y_lim[1]

    animated: list[tuple[Any, str, dict[str, Any]]] = []
    for glyph in panel.glyphs:
        src, mode = _add_glyph_to_panel(fig, glyph, panel.legend)
        if mode is not None:
            animated.append((src, mode, _payload_for_glyph(glyph)))

    if panel.legend is not None and panel.legend.visible:
        fig.legend.location = _BOKEH_LEGEND_LOC.get(panel.legend.location, "top_right")
        fig.legend.click_policy = "hide"
    return fig, animated


def _layout_panels(figures: dict[tuple[int, int], Any], spec: FigureSpec) -> LayoutDOM:
    from bokeh.layouts import column, row

    rows: list[Any] = []
    for r in range(spec.grid.rows):
        cells: list[Any] = []
        for c in range(spec.grid.cols):
            f = figures.get((r, c))
            if f is not None:
                cells.append(f)
        if cells:
            rows.append(row(*cells) if len(cells) > 1 else cells[0])
    if len(rows) > 1:
        return column(*rows)
    return rows[0]


class BokehRenderedFigure:
    """Live Bokeh layout produced from a :class:`FigureSpec`."""

    def __init__(
        self,
        layout: LayoutDOM,
        figures_by_name: dict[str, BokehFigure],
        snapshot_slider: Slider | None,
        sources_by_glyph: dict[tuple[str, int], ColumnDataSource],
        num_snapshots: int,
    ) -> None:
        self.layout = layout
        self.figures_by_name = dict(figures_by_name)
        self.snapshot_slider = snapshot_slider
        self.sources_by_glyph = dict(sources_by_glyph)
        self.num_snapshots = int(num_snapshots)

    def set_snapshot(self, snapshot_index: int) -> None:
        """Move the slider (if present) to ``snapshot_index``."""
        if self.snapshot_slider is None:
            return
        if not 0 <= snapshot_index < self.num_snapshots:
            msg = f"snapshot_index must be in [0, {self.num_snapshots}); got {snapshot_index}"
            raise ValueError(msg)
        self.snapshot_slider.value = int(snapshot_index)

    def save(self, path: str | Path, *, title: str | None = None) -> Path:
        """Write a standalone HTML file. The layout remains usable in memory."""
        from bokeh.io import output_file, save

        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        output_file(out, title=title or "")
        save(self.layout)
        return out


class BokehBackend:
    """Render a :class:`FigureSpec` to a Bokeh layout."""

    def render(self, spec: FigureSpec) -> BokehRenderedFigure:
        try:
            from bokeh.layouts import column
            from bokeh.models import CustomJS, Slider
        except ImportError as exc:
            msg = "Bokeh is required for BokehBackend; install with pip install '.[viz]'"
            raise ImportError(msg) from exc

        figures_by_name: dict[str, Any] = {}
        figures_by_pos: dict[tuple[int, int], Any] = {}
        animated_glyphs: list[tuple[Any, str, dict[str, Any]]] = []
        sources_by_glyph: dict[tuple[str, int], Any] = {}
        snapshot_titled_figures: list[tuple[Any, str]] = []

        for panel in spec.panels:
            fig, animated = _build_panel_figure(panel)
            figures_by_name[panel.name] = fig
            figures_by_pos[(panel.row, panel.col)] = fig
            for idx, (src, mode, payload) in enumerate(animated):
                sources_by_glyph[(panel.name, idx)] = src
                animated_glyphs.append((src, mode, payload))
            if panel.title_includes_snapshot:
                snapshot_titled_figures.append((fig, panel.title or ""))
                fig.title.text = f"{panel.title or ''} — snapshot 1/{spec.num_snapshots}"
                if not panel.title:
                    fig.title.text = f"snapshot 1/{spec.num_snapshots}"

        layout = _layout_panels(figures_by_pos, spec)

        slider: Slider | None = None
        if spec.num_snapshots > 1:
            slider = Slider(
                start=0,
                end=spec.num_snapshots - 1,
                value=0,
                step=1,
                title="snapshot",
            )
            sources = [g[0] for g in animated_glyphs]
            modes = [g[1] for g in animated_glyphs]
            payloads = [g[2] for g in animated_glyphs]
            title_figs = [tf[0] for tf in snapshot_titled_figures]
            title_bases = [tf[1] for tf in snapshot_titled_figures]
            callback = CustomJS(
                args={
                    "sources": sources,
                    "modes": modes,
                    "payloads": payloads,
                    "title_figures": title_figs,
                    "title_bases": title_bases,
                    "n_snap": spec.num_snapshots,
                },
                code=_SLIDER_JS,
            )
            slider.js_on_change("value", callback)
            layout = column(layout, slider)

        return BokehRenderedFigure(
            layout=layout,
            figures_by_name=figures_by_name,
            snapshot_slider=slider,
            sources_by_glyph=sources_by_glyph,
            num_snapshots=spec.num_snapshots,
        )


_SLIDER_JS = """
const i = Math.round(cb_obj.value);
for (let g = 0; g < sources.length; g++) {
    const src = sources[g];
    const mode = modes[g];
    const payload = payloads[g];
    if (mode === 'snapshot') {
        src.data['y'] = payload['ys'][i];
        src.change.emit();
    } else if (mode === 'prefix') {
        const k = i + 1;
        const x_all = payload['x_all'];
        const y_all = payload['y_all'];
        src.data = {x: x_all.slice(0, k), y: y_all.slice(0, k)};
        src.change.emit();
    }
}
for (let t = 0; t < title_figures.length; t++) {
    const base = title_bases[t];
    const suffix = "snapshot " + (i + 1) + " / " + n_snap;
    title_figures[t].title.text = base ? (base + " — " + suffix) : suffix;
}
"""
