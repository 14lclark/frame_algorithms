# Visualization (`frameflow.viz`)

```{contents}
:local:
:depth: 2
```

`frameflow` has two visualisation layers:

- **High-level wrappers** on the `frameflow` facade
  ({func}`~frameflow.reconstruct.plot_recovery_stems`,
  {func}`~frameflow.reconstruct.plot_error_trace`,
  {func}`~frameflow.reconstruct.plot_coefficients`). Each is a one-line
  wrapper over the spec-builder + backend dance below, returns the *live*
  backend handle, and is the right starting point for 90 % of cases.
- A **backend-agnostic plotting library** ({mod}`frameflow.viz`) built on
  plain dataclasses, with **applications** (currently
  {mod}`~frameflow.viz.applications.recovery_stem`) that turn a frameflow
  result into a ready-made figure. The same description renders to
  **matplotlib** (static images, GIFs, MP4s) or **bokeh** (interactive HTML
  with a snapshot slider).

```{tip}
If you only want a quick GIF or PNG, use the wrappers below. Drop down to
[`FigureSpec` and its pieces](#figurespec-and-its-pieces) when you want
multi-panel layouts, custom glyphs, or your own backend.
```

## High-level wrappers

Each wrapper composes a `FigureSpec`, renders it with the chosen backend,
optionally writes it to disk, and returns the rendered figure so you can
keep customising:

```python
import frameflow as ff

out = ff.frame_algorithm(frame, x, num_iters=20)

# Animated stem plot (signal or coefficient space).
fig = ff.plot_recovery_stems(
    out, "recovery.gif",
    stem_quantity="signal",            # or "analysis_coefficients"
    show_rhs_stems=True,
    animation_seconds=4.0,
)
# fig is a frameflow.viz.MatplotlibRenderedFigure — figure, axes_by_name, etc.

# Static semilog-y error trace.
ff.plot_error_trace(out, "error.png", log_y=True)

# Static stem of analysis coefficients at one snapshot.
ff.plot_coefficients(out, "coefficients.png", snapshot_index=-1)
```

Every wrapper accepts `backend="bokeh"` for the interactive HTML output and
takes additional keyword arguments forwarded to the underlying spec config.
For **complex-valued frames**, convert coefficients to real values
(`np.abs`, `np.real`, …) before plotting; the built-in stem renderers draw
real-valued data only.

### Looking under the hood

Each wrapper's docstring shows the exact `viz` composition it expands to,
e.g. {func}`~frameflow.reconstruct.plot_recovery_stems` is equivalent to::

    from frameflow import viz
    spec = viz.build_recovery_stem_figure_spec(
        result,
        viz.RecoveryStemFigureConfig(stem_quantity=..., show_rhs_stems=..., ...),
        animation=viz.AnimationTiming(body_animation_seconds=...),
    )
    rendered = viz.MatplotlibBackend().render(spec)
    rendered.save(path)
    return rendered

So when you outgrow the wrappers, you can paste that block into your script
and start customising the spec.

## Mental model

```{mermaid}
flowchart TD
    DATA[trace / arrays] --> APP[application or panel composer]
    APP -->|build| SPEC[FigureSpec]
    SPEC -->|render| MB[MatplotlibBackend]
    SPEC -->|render| BB[BokehBackend]
    SPEC -->|render| CB[your backend]
    MB --> MR[RenderedFigure - live mpl Figure]
    BB --> BR[RenderedFigure - live bokeh layout]
    CB --> CR[RenderedFigure - your handle]
    MR -->|save| MF[(file)]
    BR -->|save| BF[(file)]
    CR -->|save| CF[(file)]
```

The four layers:

```{list-table}
:header-rows: 1

* - Layer
  - Lives in
  - Cares about
* - **Spec**
  - {mod}`frameflow.viz.spec`
  - Glyphs, data, panels, grid — *what* to draw. No backend code.
* - **Panel composers**
  - {mod}`frameflow.viz.panels`
  - Convenience builders for common panel patterns (stems, growing traces).
* - **Backends**
  - {mod}`frameflow.viz.backends.matplotlib_backend`,
    {mod}`frameflow.viz.backends.bokeh_backend`
  - *How* to draw — render a `FigureSpec` to a live figure handle.
* - **Applications**
  - {mod}`frameflow.viz.applications.recovery_stem`
  - Domain glue (e.g. `recovery_stem` reads a
    {class}`~frameflow.reconstruct.RunResult`).
```

Everything except `applications/` is **domain-agnostic**: no references to
"estimate", "rhs", or anything else specific to frame reconstruction. You can
use a `FigureSpec` + a backend to plot anything that fits the
**stem / line / scatter × static / per-snapshot / growing-prefix** matrix.

## Recovery stem application

The fast path for a frameflow run: one helper builds a complete
[`FigureSpec`](#figurespec-and-its-pieces), one backend renders it. This is
what {func}`~frameflow.reconstruct.plot_recovery_stems` wraps.

```python
import numpy as np
import frameflow as ff
from frameflow import viz
from frameflow.pipeline import frame_algorithm_steps

rng = np.random.default_rng(0)
frame = ff.RandomFrame(8, 24, is_unit=True, rng=rng)
x = ff.random_unit_vector(8, rng=rng)
out = ff.reconstruct(frame, x, frame_algorithm_steps(20, alpha=None))

spec = viz.build_recovery_stem_figure_spec(
    out,
    viz.RecoveryStemFigureConfig(
        stem_quantity="signal",        # or "analysis_coefficients"
        show_rhs_stems=True,           # optional second static stem
        show_error_panel=True,         # adds the ||x - y|| trace panel
        show_legend=True,
        title="Recovery (stem)",
    ),
    animation=viz.AnimationTiming(
        fps=8.0,
        first_snapshot_hold_seconds=0.5,
        body_animation_seconds=4.0,
    ),
)

rendered = viz.MatplotlibBackend().render(spec)
rendered.save("recovery.gif")
```

{class}`~frameflow.viz.RecoveryStemFigureConfig` bundles every
recovery-specific knob; pass the defaults
(`RecoveryStemFigureConfig()`) for "just plot it". The pieces:

```{list-table}
:header-rows: 1

* - Field
  - Meaning
* - `stem_quantity`
  - `"signal"` — stems in signal space (target / rhs / estimate);
    `"analysis_coefficients"` — stems in coefficient space (`raw_coefficients`,
    optionally `rhs_coefficients`, and `T* y` per iteration with snapshot 0
    being the activated coefficients).
* - `step_name`, `entrypoint_step_name`
  - Trace keys; defaults are ``"frame_algorithm"`` and ``"entrypoint"``,
    matching {func}`frameflow.pipeline.frame_algorithm_steps`.
* - `target`
  - Override the signal-space reference (defaults to `result["target"]`,
    which may be `None` in the coefficient-data path).
* - `show_rhs_stems`
  - Add a second static stem at `rhs` (signal) or `rhs_coefficients`
    (analysis).
* - `show_error_panel`
  - Add a growing-trace panel of $\|x - y_k\|$ aligned with the stem
    timeline. When `result["target"]` is `None`, the panel switches
    automatically to the algorithm-side residual norm
    $\|\mathrm{rhs} - S y_k\|$, which is defined whether or not the
    ground truth is known.
* - `target_label`, `estimate_label`, `rhs_label`
  - Legend labels.
* - `title`, `figsize`, `dpi`, `show_legend`
  - Cosmetics; matplotlib-specific values are no-ops in the bokeh backend
    (with a couple of exceptions noted below).
```

### Switching to bokeh

Same spec, different backend. Pass `bokeh` extras
(`uv sync --extra viz` or `pip install '.[viz]'`) to get the slider + HTML
output:

```python
viz.BokehBackend().render(spec).save("recovery.html")
```

The bokeh backend ignores `AnimationTiming` (no fps; you scrub the slider).
See [Backends in detail](#backends-in-detail) for the rest.

## `FigureSpec` and its pieces

A {class}`~frameflow.viz.FigureSpec` is a frozen, hashable description with
no plotting deps. The key dataclasses:

```python
viz.GlyphStyle(label="target", color="C0", line_width=2.0, marker_size=7.0)
```

`color` is anything matplotlib understands. The `C0`..`C9` shortcuts are
translated to their `tab10` hex equivalents when rendered with bokeh so the
two backends look the same.

```python
viz.StaticVectorData(x, y)        # same (x, y) at every snapshot
viz.SnapshotVectorData(x, ys)     # ys.shape == (num_snapshots, n)
viz.PrefixVectorData(x, y)        # at snapshot k, render x[:k+1], y[:k+1]
```

Each glyph wraps one data source plus one style:

```python
viz.StemGlyph(data=viz.StaticVectorData(x, target), style=viz.GlyphStyle(...))
viz.LineGlyph(data=viz.PrefixVectorData(steps, errs), style=viz.GlyphStyle(...))
viz.ScatterGlyph(data=viz.SnapshotVectorData(x, ys), style=viz.GlyphStyle(...))
```

Panels collect glyphs onto an axes; the figure collects panels onto a grid:

```python
panel = viz.PanelSpec(
    name="stem",
    row=0, col=0,
    title="Recovery (stem)", title_includes_snapshot=True,
    x_label="index", y_label="value",
    legend=viz.LegendSpec(location="outside_right", visible=True),
    glyphs=(target_glyph, estimate_glyph),
)
spec = viz.FigureSpec(
    panels=(panel,),
    grid=viz.GridLayout(rows=1, cols=1),
    figsize=(9.0, 5.0), dpi=120,
    num_snapshots=int(estimate_glyph.data.ys.shape[0]),
    animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=4.0),
)
```

`num_snapshots` is the leading dimension of every `SnapshotVectorData` /
`PrefixVectorData` in the spec; mismatches blow up at render time. With
`num_snapshots == 1` or `animation is None`, the figure is static.

```{mermaid}
classDiagram
    class FigureSpec {
        panels: tuple[PanelSpec]
        grid: GridLayout
        num_snapshots: int
        animation: AnimationTiming
        figsize, dpi, suptitle
    }
    class PanelSpec {
        name: str
        row, col: int
        title, x_label, y_label
        glyphs: tuple[Glyph]
        legend: LegendSpec
    }
    class GlyphStyle {
        label, color, line_width, marker_size
    }
    class StemGlyph {
        data
        style
    }
    class LineGlyph {
        data
        style
    }
    class ScatterGlyph {
        data
        style
    }
    class StaticVectorData
    class SnapshotVectorData
    class PrefixVectorData

    FigureSpec o-- PanelSpec
    PanelSpec o-- StemGlyph
    PanelSpec o-- LineGlyph
    PanelSpec o-- ScatterGlyph
    StemGlyph o-- GlyphStyle
    StemGlyph o-- StaticVectorData
    StemGlyph o-- SnapshotVectorData
    LineGlyph o-- PrefixVectorData
```

### Panel composers (`viz.panels`)

{func}`~frameflow.viz.make_stem_panel` and
{func}`~frameflow.viz.make_growing_trace_panel` are tiny convenience wrappers
that compute sensible `y_lim` defaults from the glyph data:

```python
stem_panel = viz.make_stem_panel(
    "stem", glyphs=[target_g, rhs_g, estimate_g],
    title="Recovery (stem)", title_includes_snapshot=True,
    legend=viz.LegendSpec(),
)

err_panel = viz.make_growing_trace_panel(
    "error",
    x_values=np.arange(num_snapshots, dtype=np.float64),
    y_values=err_per_snapshot,
    style=viz.GlyphStyle(color="C2", line_width=1.5, marker_size=4),
    title="Reconstruction error",
    x_label="snapshot",
    y_label=r"$\|x - y\|$",
)
```

These composers carry no domain semantics — they just bundle the args. If you
prefer hand-rolling `PanelSpec(...)` directly, that works too.

## Trace extraction helpers (`viz.trace_extract`)

For applications other than `recovery_stem`, four generic helpers turn a
`Mapping[str, list[dict[str, Any]]]` trace into plottable arrays:

```{list-table}
:header-rows: 1

* - Helper
  - What it returns
* - {func}`~frameflow.viz.trace_extract.stack_field_from_trace`
  - 2-D matrix `(num_snapshots, n)` of one vector field per trace row,
    optionally prepending another field from row 0.
* - {func}`~frameflow.viz.trace_extract.field_from_first_row`
  - 1-D array from `trace[step_name][0][key]`, or `None` if missing.
* - {func}`~frameflow.viz.trace_extract.field_per_step_with_fallback`
  - 1-D float array of scalar field values, with a per-index fallback (useful
    when some rows skip the key or when the array has one more sample than
    there are trace rows).
* - {func}`~frameflow.viz.trace_extract.auto_ylim_from_arrays`
  - Symmetric padded `(lo, hi)` over any number of arrays (ignores `None` /
    empty inputs).
```

The recovery-named wrappers in {mod}`frameflow.viz.applications.recovery_stem`
are thin shims over these — they pick the conventional key names
(`estimate`, `estimate_before`, `error`, ...) and nothing else.

## Animation timing (`viz.animation`)

```python
timing = viz.AnimationTiming(
    fps=8.0,
    first_snapshot_hold_seconds=1.0,    # how long to dwell on snapshot 0
    body_animation_seconds=6.0,         # spread snapshots 1..N-1 over this
)
```

```{mermaid}
gantt
    title AnimationTiming timeline (fps=8, hold=1.0s, body=4.0s)
    dateFormat  X
    axisFormat  %S s
    section snapshots
    snapshot 0 (hold)     :crit, 0, 1.0
    snapshots 1..N-1      :     1.0, 4.0
```

Matplotlib uses both fps and the hold durations. Bokeh ignores everything in
`AnimationTiming` and renders one slider step per snapshot.

Two lower-level helpers are exposed for users who want to drive their own
animation loop:

- {func}`~frameflow.viz.repeat_counts_for_animation` — per-snapshot integer
  frame counts.
- {func}`~frameflow.viz.frame_index_for_each_movie_frame` — flat mapping
  movie-frame index → snapshot index.

```{tip}
**GIF compression note.** Matplotlib's `PillowWriter` collapses runs of
identical consecutive frames into one frame with extended duration metadata.
The animation **looks** the same; if you inspect the GIF, expect
`len(frames) <= sum(repeat_counts)`.
```

## Backends in detail

Each backend exposes a `render(spec)` method that returns a
{class}`~frameflow.viz.RenderedFigure` object. The shared contract:

- `rendered.num_snapshots` — same value as `spec.num_snapshots`.
- `rendered.set_snapshot(k)` — scrub all artists / sources to snapshot `k`.
- `rendered.save(path, **opts)` — write to disk **without closing or
  destroying the figure**, so you can keep editing it afterward.

The backends are wrapped behind the {class}`~frameflow.viz.FigureBackend` /
{class}`~frameflow.viz.RenderedFigure` protocols, so library code can accept
any backend.

### Matplotlib backend

```python
rendered = viz.MatplotlibBackend().render(spec)
rendered.figure                  # matplotlib Figure (live, never closed by .save)
rendered.axes_by_name["stem"]    # Axes for the "stem" panel
rendered.is_animated             # True if FigureSpec.animation was set

rendered.set_snapshot(7)
rendered.save("snap7.png")       # saves the current artist state

rendered.save("anim.gif")        # builds a FuncAnimation on demand, writes, discards
rendered.save("anim.mp4", fps=12)

anim = rendered.build_animation()   # explicit FuncAnimation (e.g. for a notebook)
```

Three things worth knowing:

1. **`save()` never closes the figure.** Decorate axes before or after as
   you like:
   ```python
   rendered.axes_by_name["stem"].set_facecolor("#fafafa")
   rendered.figure.suptitle("With annotations")
   ```
2. **`set_snapshot` survives `savefig`.** The handle does not retain a
   long-lived `FuncAnimation`; one is built on demand inside `save()` for
   video / GIF output and discarded afterward. Without this, matplotlib's
   first-draw callback would reset the figure back to frame 0 every time you
   called `savefig`.
3. **Suffix routing.** `.gif`, `.mp4`, `.mov`, `.mkv` build an animation;
   anything else uses `Figure.savefig` of the current artist state. Calling
   `save("anim.gif")` on a static spec raises `ValueError`.

### Bokeh backend

```python
rendered = viz.BokehBackend().render(spec)
rendered.layout                          # bokeh LayoutDOM (live)
rendered.figures_by_name["stem"]         # bokeh Figure per panel
rendered.snapshot_slider                 # Slider, or None for single-snapshot specs
rendered.sources_by_glyph                # (panel_name, glyph_idx) -> ColumnDataSource

rendered.set_snapshot(7)                 # equivalent to slider.value = 7
rendered.save("recovery.html")           # standalone HTML, layout stays in memory
```

Quirks vs matplotlib:

- **Stems** are rendered as `segment` + `scatter` (Bokeh has no native stem).
- **Legend location.** `"outside_right"` collapses to in-plot `"top_right"`
  because Bokeh doesn't ship an outside-axes legend out of the box. The
  {attr}`viz.LegendSpec.click_policy <frameflow.viz.LegendSpec.click_policy>`
  is set to `"hide"`, so users can toggle traces by clicking legend entries.
- **No fps / hold timing.** `AnimationTiming` is ignored; the slider has one
  step per snapshot.
- **`"C0"`..`"C9"` colors** are mapped to the matplotlib `tab10` hex palette
  before they're handed to Bokeh, so cross-backend specs look identical.
- **Lazy import.** Bokeh isn't a hard dependency of `frameflow`. The backend
  module imports fine without it; `BokehBackend().render(spec)` raises
  `ImportError` with install instructions if bokeh isn't on the path.

## Extending

### Custom application

If you want a single function that builds your figure from your run result,
write a builder next to `applications/recovery_stem.py`:

```python
from frameflow.viz import (
    FigureSpec, GlyphStyle, LegendSpec, GridLayout,
    SnapshotVectorData, StemGlyph,
    make_stem_panel,
)
from frameflow.viz.trace_extract import stack_field_from_trace
import numpy as np

def build_my_figure_spec(result, *, animation=None) -> FigureSpec:
    trace = result["trace"]
    ys = stack_field_from_trace(trace, step_name="my_step", key="state")
    x = np.arange(ys.shape[1], dtype=np.float64)
    stems = [
        StemGlyph(SnapshotVectorData(x=x, ys=ys), GlyphStyle(color="C1", label="state")),
    ]
    return FigureSpec(
        panels=(make_stem_panel("state", stems, title="My algorithm",
                                title_includes_snapshot=True,
                                legend=LegendSpec()),),
        grid=GridLayout(rows=1, cols=1),
        num_snapshots=int(ys.shape[0]),
        animation=animation,
    )
```

Then render it like any other spec.

### Custom backend

Implement the {class}`~frameflow.viz.FigureBackend` protocol — one
`render(spec) -> RenderedFigure` method. The returned object needs
`num_snapshots: int`, `save(path, **opts) -> Path`, and
`set_snapshot(k) -> None`. You're free to keep arbitrary native handles on
the same object (e.g. a Plotly `Figure`, a Three.js scene, …) so callers
can decorate the output before saving.

## Testing without plotting deps

The spec layer is pure Python + NumPy. The dedicated test files mirror the
package layout, so unit tests don't drag in matplotlib unless they need it:

```{list-table}
:header-rows: 1

* - Test
  - What it covers
  - Imports plotting?
* - ``tests/test_viz_animation.py``
  - `AnimationTiming`, `repeat_counts_for_animation`, `frame_index_for_each_movie_frame`
  - no
* - ``tests/test_viz_trace_extract.py``
  - Generic trace helpers + `auto_ylim_from_arrays`
  - no
* - ``tests/test_viz_panels.py``
  - Generic panel composers
  - no
* - ``tests/test_viz_recovery_spec.py``
  - `build_recovery_stem_figure_spec`, recovery extractors
  - no
* - ``tests/test_viz_backend_matplotlib.py``
  - Render → GIF/PNG, `set_snapshot`, post-render mutation
  - yes (matplotlib)
* - ``tests/test_viz_backend_bokeh.py``
  - Render → HTML, slider wiring
  - yes (bokeh, ``importorskip``)
* - ``tests/test_reconstruct_plots.py``
  - High-level wrappers: `plot_recovery_stems`, `plot_error_trace`,
    `plot_coefficients`
  - yes (matplotlib)
```

The same split is recommended for downstream code: keep your spec builders
free of `matplotlib` / `bokeh` imports and they stay testable on minimal
installs.

## See also

- {doc}`pipeline-and-context` — what trace payloads contain.
- {doc}`activation-functions` — how the `"analysis_coefficients"` mode shows
  saturation.
- {doc}`devcontainer-plotting` — interactive matplotlib inside the dev image.
- {mod}`frameflow.viz` — the module reference.
