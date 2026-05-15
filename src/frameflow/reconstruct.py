"""Easy facade for running reconstructions and plotting results.

This module is the on-ramp for first-time users. The :func:`frame_algorithm`
function and the three ``plot_*`` wrappers cover the common case in a
single call each. They are deliberately thin: each docstring shows the
exact composition of pipeline primitives the facade expands to so users
can drop down to the explicit form when they need more control.

For advanced compositions (custom step ordering, mixing algorithms,
inspecting the live context), use the ``frameflow.pipeline``
subpackage directly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import numpy as np
import numpy.typing as npt

from frameflow.frame.base import Frame
from frameflow.linalg import as_column
from frameflow.pipeline.builders import frame_algorithm_steps
from frameflow.pipeline.context import ReconstructionContext
from frameflow.pipeline.protocols import CoefficientTransform, Step
from frameflow.pipeline.runner import run as _run_pipeline
from frameflow.tracing import strip_tracing_subtype

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "RunResult",
    "frame_algorithm",
    "get_errors",
    "make_context",
    "plot_coefficients",
    "plot_error_trace",
    "plot_recovery_stems",
    "reconstruct",
    "trace_to_dataframe",
]


class RunResult(TypedDict):
    """Structured return from :func:`reconstruct` / :func:`frame_algorithm`.

    A plain ``dict`` so it round-trips cleanly to JSON / MATLAB / disk.
    """

    estimate: npt.NDArray[np.floating[Any]]
    target: npt.NDArray[np.floating[Any]]
    trace: dict[str, list[dict[str, Any]]]
    extras: dict[str, Any]
    mutation_log: list[dict[str, Any]]


def make_context(
    frame: Frame,
    target: npt.NDArray[np.floating[Any]],
    *,
    y0: npt.NDArray[np.floating[Any]] | None = None,
) -> ReconstructionContext:
    """Build a :class:`ReconstructionContext` in column form."""
    t = as_column(target)
    y = as_column(y0) if y0 is not None else np.zeros_like(t)
    return ReconstructionContext(frame=frame, target=t, estimate=y)


def _to_result(ctx: ReconstructionContext) -> RunResult:
    return {
        "estimate": strip_tracing_subtype(np.asarray(ctx.estimate)),
        "target": strip_tracing_subtype(np.asarray(ctx.target)),
        "trace": ctx.trace,
        "extras": dict(ctx.extras),
        "mutation_log": list(ctx.pipeline_mutation_log()),
    }


def reconstruct(
    frame: Frame,
    target: npt.NDArray[np.floating[Any]],
    steps: list[Step],
    *,
    y0: npt.NDArray[np.floating[Any]] | None = None,
) -> RunResult:
    """Run an ordered list of steps and return arrays, trace, and extras.

    Thin wrapper over :func:`frameflow.pipeline.run` plus
    :func:`make_context`.
    """
    ctx = make_context(frame, target, y0=y0)
    _run_pipeline(ctx, steps)
    return _to_result(ctx)


def frame_algorithm(
    frame: Frame,
    target: npt.NDArray[np.floating[Any]],
    num_iters: int,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
) -> RunResult:
    """Run the standard frame algorithm and return a structured result.

    This is exactly equivalent to::

        from frameflow import make_context
        from frameflow.pipeline import frame_algorithm_steps, run

        steps = frame_algorithm_steps(num_iters, activation=activation, alpha=alpha)
        ctx = make_context(frame, target)
        run(ctx, steps)

    Use the explicit form when you want to splice extra steps, change
    ``y0``, re-run on a single context, or inspect ``ctx`` directly.

    The same gradient step is often called the **Landweber iteration**
    in inverse-problems literature.
    """
    steps = frame_algorithm_steps(num_iters, activation=activation, alpha=alpha)
    ctx = make_context(frame, target)
    _run_pipeline(ctx, steps)
    return _to_result(ctx)


def get_errors(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str = "frame_algorithm",
    key: str = "error",
) -> npt.NDArray[np.float64]:
    """Collect ``key`` from each payload dict in ``trace[step_name]``."""
    entries = trace.get(step_name, [])
    return np.asarray([float(e[key]) for e in entries], dtype=np.float64)


def trace_to_dataframe(trace: Mapping[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Flatten ``trace`` into a long-form ``pandas.DataFrame``.

    Columns: ``step``, ``index``, plus payload keys. Small arrays are
    kept inline; larger arrays are summarised as ``"ndarray(shape)"``.
    """
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for step_name, payloads in trace.items():
        for i, payload in enumerate(payloads):
            row: dict[str, Any] = {"step": step_name, "index": i}
            for k, v in payload.items():
                if isinstance(v, np.ndarray) and v.size <= 16:
                    row[k] = v.copy()
                elif isinstance(v, np.ndarray):
                    row[k] = f"ndarray{v.shape}"
                else:
                    row[k] = v
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Visualisation wrappers
#
# These are deliberately thin wrappers over ``frameflow.viz`` primitives.
# Each one returns the rendered backend object (e.g. a Matplotlib
# ``Figure``) so the caller can keep customising before saving / showing.
# For complex-valued frames, the user should convert coefficients to real
# values (``np.abs``, ``np.real``, etc.) before plotting.
# --------------------------------------------------------------------------


def plot_recovery_stems(
    result: Mapping[str, Any],
    path: str | None = None,
    *,
    stem_quantity: Literal["signal", "analysis_coefficients"] = "analysis_coefficients",
    backend: str = "matplotlib",
    animation_seconds: float = 5.0,
    show_rhs_stems: bool = False,
    show_error_panel: bool = True,
    **figure_config: Any,
) -> Any:
    """Render the recovery-stem animation in one call.

    This is exactly equivalent to::

        from frameflow import viz
        spec = viz.build_recovery_stem_figure_spec(
            result,
            viz.RecoveryStemFigureConfig(
                stem_quantity=stem_quantity,
                show_rhs_stems=show_rhs_stems,
                show_error_panel=show_error_panel,
                **figure_config,
            ),
            animation=viz.AnimationTiming(body_animation_seconds=animation_seconds),
        )
        rendered = viz.MatplotlibBackend().render(spec)  # or BokehBackend()
        if path is not None:
            rendered.save(path)

    Parameters
    ----------
    result:
        Output of :func:`frame_algorithm` / :func:`reconstruct`.
    path:
        Optional file path. If given, the rendered figure is saved there
        (format chosen by extension) and the rendered object is still
        returned.
    stem_quantity:
        ``"signal"`` for signal-space stems or
        ``"analysis_coefficients"`` for coefficient-space stems.
    backend:
        ``"matplotlib"`` or ``"bokeh"``.
    animation_seconds:
        Duration of the body of the animation.
    show_rhs_stems:
        Whether to show the static activated-RHS reference stem.
    show_error_panel:
        Whether to include the growing-error panel beside the stem panel.
    figure_config:
        Extra keyword arguments forwarded to
        :class:`~frameflow.viz.RecoveryStemFigureConfig`.

    Notes
    -----
    For complex-valued frames, convert coefficients to real values (e.g.
    ``np.abs``, ``np.real``) before passing to a stem plot — the built-in
    backends draw real-valued stems.
    """
    from frameflow import viz

    config = viz.RecoveryStemFigureConfig(
        stem_quantity=stem_quantity,
        show_rhs_stems=show_rhs_stems,
        show_error_panel=show_error_panel,
        **figure_config,
    )
    spec = viz.build_recovery_stem_figure_spec(
        result,
        config,
        animation=viz.AnimationTiming(body_animation_seconds=animation_seconds),
    )
    rendered = _render(spec, backend)
    if path is not None:
        rendered.save(path)
    return rendered


def plot_error_trace(
    result: Mapping[str, Any],
    path: str | None = None,
    *,
    backend: str = "matplotlib",
    log_y: bool = True,
    step_name: str = "frame_algorithm",
    figsize: tuple[float, float] = (6.0, 4.0),
    dpi: int = 120,
) -> Any:
    """Render a single static error-trace figure ``||x - y_k||`` vs iteration.

    Returns the rendered backend object so the caller can keep
    customising (e.g. setting a title or annotation) before saving.

    The error series is read from ``result['trace'][step_name]`` under
    the ``"error"`` key.
    """
    from frameflow import viz

    errors = get_errors(result["trace"], step_name=step_name)
    x_values = np.arange(errors.size, dtype=np.float64)
    line = viz.LineGlyph(
        data=viz.StaticVectorData(x=x_values, y=errors.astype(np.float64)),
        style=viz.GlyphStyle(color="C2", line_width=1.5, marker_size=4),
    )
    panel = viz.PanelSpec(
        name="error",
        glyphs=(line,),
        title="Reconstruction error",
        x_label="iteration",
        y_label=r"$\|x - y_k\|$",
        legend=None,
        grid=True,
    )
    spec = viz.FigureSpec(
        panels=(panel,),
        grid=viz.GridLayout(rows=1, cols=1),
        figsize=figsize,
        dpi=dpi,
        title=None,
        num_snapshots=1,
        animation=None,
    )
    rendered = _render(spec, backend)
    if log_y and backend == "matplotlib" and hasattr(rendered, "axes_by_name"):
        ax = rendered.axes_by_name.get("error")
        if ax is not None and (errors > 0).all():
            ax.set_yscale("log")
    if path is not None:
        rendered.save(path)
    return rendered


def plot_coefficients(
    result: Mapping[str, Any],
    path: str | None = None,
    *,
    snapshot_index: int = -1,
    backend: str = "matplotlib",
    step_name: str = "frame_algorithm",
    precompute_step_name: str = "precompute_rhs",
    figsize: tuple[float, float] = (8.0, 4.0),
    dpi: int = 120,
) -> Any:
    """Render a static stem of analysis coefficients at one iteration.

    The default ``snapshot_index=-1`` shows the coefficients at the last
    iteration. ``snapshot_index=0`` shows the activated coefficients
    from the precompute step (i.e. before any algorithm iterations).

    The reference stem is ``raw_coefficients`` (``T* target`` before any
    activation), so the figure makes it easy to compare what the
    activation removed against what the algorithm recovered.

    For complex-valued frames, convert coefficients to real values before
    plotting (e.g. ``np.abs``).
    """
    from frameflow import viz

    coeff_snapshots, raw_target = viz.recovery_analysis_coefficient_timeseries(
        result["trace"],
        step_name=step_name,
        precompute_step_name=precompute_step_name,
    )
    n_snap = int(coeff_snapshots.shape[0])
    idx = int(snapshot_index) if snapshot_index >= 0 else n_snap + int(snapshot_index)
    if idx < 0 or idx >= n_snap:
        raise IndexError(
            f"snapshot_index out of range; have {n_snap} snapshots, got {snapshot_index}"
        )
    y_values = coeff_snapshots[idx]
    x_values = np.arange(y_values.size, dtype=np.float64)
    stems = [
        viz.StemGlyph(
            data=viz.StaticVectorData(x=x_values, y=raw_target),
            style=viz.GlyphStyle(label="target (T* x)", color="C0"),
        ),
        viz.StemGlyph(
            data=viz.StaticVectorData(x=x_values, y=y_values),
            style=viz.GlyphStyle(label=f"snapshot {idx}", color="C1"),
        ),
    ]
    panel = viz.make_stem_panel(
        "coefficients",
        stems,
        row=0,
        col=0,
        title=f"Analysis coefficients @ snapshot {idx}",
        title_includes_snapshot=False,
        x_label="coefficient index",
        y_label="value",
        legend=viz.LegendSpec(visible=True, location="outside_right"),
    )
    spec = viz.FigureSpec(
        panels=(panel,),
        grid=viz.GridLayout(rows=1, cols=1),
        figsize=figsize,
        dpi=dpi,
        title=None,
        num_snapshots=1,
        animation=None,
    )
    rendered = _render(spec, backend)
    if path is not None:
        rendered.save(path)
    return rendered


def _render(spec: Any, backend: str) -> Any:
    from frameflow import viz

    if backend == "matplotlib":
        return viz.MatplotlibBackend().render(spec)
    if backend == "bokeh":
        return viz.BokehBackend().render(spec)
    raise ValueError(f"unknown backend {backend!r}; expected 'matplotlib' or 'bokeh'")
