"""Easy facade for running reconstructions and plotting results.

This module is the on-ramp for first-time users. The
:func:`frame_algorithm_on_vector` and :func:`frame_algorithm_on_coefficients`
functions are thin wrappers over the composable pipeline: each picks
the appropriate :class:`~frameflow.pipeline.entrypoints.EntrypointStep`
subclass for its input flavour and runs the standard frame iterations.
:func:`frame_algorithm` dispatches between them based on the length of
the input array.

For advanced compositions (custom step ordering, mixing algorithms,
inspecting the live context), use the ``frameflow.pipeline`` subpackage
directly. The plot wrappers (``plot_recovery_stems`` etc.) live here
too and return live backend objects you can keep customising.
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
from frameflow.pipeline.entrypoints import (
    CoefficientEntrypointStep,
    EntrypointStep,
    VectorAndCoefficientEntrypointStep,
    VectorEntrypointStep,
)
from frameflow.pipeline.protocols import CoefficientTransform, Step
from frameflow.pipeline.runner import run as _run_pipeline
from frameflow.tracing import strip_tracing_subtype

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "RunResult",
    "frame_algorithm",
    "frame_algorithm_on_coefficients",
    "frame_algorithm_on_vector",
    "frame_algorithm_on_vector_and_coefficients",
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
    ``target`` is ``None`` on the coefficient-data path, where only
    frame coefficients are known.
    """

    estimate: npt.NDArray[np.floating[Any]]
    target: npt.NDArray[np.floating[Any]] | None
    trace: dict[str, list[dict[str, Any]]]
    extras: dict[str, Any]
    mutation_log: list[dict[str, Any]]


def make_context(
    frame: Frame,
    *,
    y0: npt.NDArray[np.floating[Any]] | None = None,
) -> ReconstructionContext:
    """Build a fresh :class:`ReconstructionContext` for a pipeline.

    The context starts with ``target=None`` and ``estimate=y0`` (zeros
    of the frame's dtype if ``y0`` is ``None``). The first step of the
    pipeline -- always an
    :class:`~frameflow.pipeline.entrypoints.EntrypointStep` -- is
    responsible for seeding ``target`` (or leaving it ``None``) and
    populating ``extras["rhs"]``.
    """
    if y0 is not None:
        estimate = as_column(np.asarray(y0))
    else:
        estimate = np.zeros((frame.vector_space_dim, 1), dtype=frame.dtype)
    return ReconstructionContext(frame=frame, target=None, estimate=estimate)


def _to_result(ctx: ReconstructionContext) -> RunResult:
    target_out: npt.NDArray[np.floating[Any]] | None
    if ctx.target is None:
        target_out = None
    else:
        target_out = strip_tracing_subtype(np.asarray(ctx.target))
    return {
        "estimate": strip_tracing_subtype(np.asarray(ctx.estimate)),
        "target": target_out,
        "trace": ctx.trace,
        "extras": dict(ctx.extras),
        "mutation_log": list(ctx.pipeline_mutation_log()),
    }


def reconstruct(
    frame: Frame,
    steps: list[Step],
    *,
    y0: npt.NDArray[np.floating[Any]] | None = None,
) -> RunResult:
    """Run an ordered list of steps and return the structured result.

    Thin wrapper over :func:`frameflow.pipeline.run` plus
    :func:`make_context`. ``steps[0]`` must be an
    :class:`~frameflow.pipeline.entrypoints.EntrypointStep` (typically
    :class:`VectorEntrypointStep` or :class:`CoefficientEntrypointStep`);
    the runner enforces this.
    """
    ctx = make_context(frame, y0=y0)
    _run_pipeline(ctx, steps)
    return _to_result(ctx)


def _run_frame_algorithm(
    frame: Frame,
    entrypoint: EntrypointStep,
    num_iters: int,
    *,
    alpha: float | str | None,
    y0: npt.NDArray[np.floating[Any]] | None,
) -> RunResult:
    steps = frame_algorithm_steps(entrypoint, num_iters, alpha=alpha)
    ctx = make_context(frame, y0=y0)
    _run_pipeline(ctx, steps)
    return _to_result(ctx)


def frame_algorithm_on_vector(
    frame: Frame,
    vector: npt.NDArray[np.floating[Any]],
    num_iters: int = 20,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
    y0: npt.NDArray[np.floating[Any]] | None = None,
    entrypoint_name: str = "entrypoint",
) -> RunResult:
    """Run the frame algorithm seeded from a known signal-space vector.

    This is the **known-signal path**: the ground truth ``vector`` is
    analysed to obtain ``c = T* vector``, an optional ``activation``
    ``f`` is applied to model a nonlinear acquisition stage, and the
    synthesised result ``rhs = T f(c)`` becomes the algorithm's fixed
    right-hand side. Per-iteration ``error = ||x - y||`` is recorded.

    This is exactly equivalent to::

        from frameflow.pipeline import (
            VectorEntrypointStep, frame_algorithm_steps, run,
        )
        steps = frame_algorithm_steps(
            VectorEntrypointStep("entrypoint", vector=vector, activation=activation),
            num_iters, alpha=alpha,
        )
        ctx = make_context(frame, y0=y0)
        run(ctx, steps)

    The Richardson iteration on ``S y = rhs`` driven below is known
    as the **Landweber iteration** in the inverse-problems literature
    (applied to the normal equation of the analysis operator).
    """
    entry = VectorEntrypointStep(entrypoint_name, vector=vector, activation=activation)
    return _run_frame_algorithm(frame, entry, num_iters, alpha=alpha, y0=y0)


def frame_algorithm_on_coefficients(
    frame: Frame,
    coefficients: npt.NDArray[np.floating[Any]],
    num_iters: int = 20,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
    y0: npt.NDArray[np.floating[Any]] | None = None,
    entrypoint_name: str = "entrypoint",
) -> RunResult:
    """Run the frame algorithm seeded from pre-measured frame coefficients.

    This is the **coefficient-data path**: only the measured frame
    coefficients are known (e.g. straight from a sensor or a previous
    experiment). ``ctx.target`` stays ``None`` and per-iteration
    ``error`` is ``NaN``; the algorithm-side
    ``residual_norm = ||rhs - S y||`` is the natural convergence
    diagnostic and is recorded on every row.

    This is exactly equivalent to::

        from frameflow.pipeline import (
            CoefficientEntrypointStep, frame_algorithm_steps, run,
        )
        steps = frame_algorithm_steps(
            CoefficientEntrypointStep(
                "entrypoint", coefficients=coefficients, activation=activation,
            ),
            num_iters, alpha=alpha,
        )
        ctx = make_context(frame, y0=y0)
        run(ctx, steps)
    """
    entry = CoefficientEntrypointStep(
        entrypoint_name, coefficients=coefficients, activation=activation
    )
    return _run_frame_algorithm(frame, entry, num_iters, alpha=alpha, y0=y0)


def frame_algorithm_on_vector_and_coefficients(
    frame: Frame,
    vector: npt.NDArray[np.floating[Any]],
    coefficients: npt.NDArray[np.floating[Any]],
    num_iters: int = 20,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
    y0: npt.NDArray[np.floating[Any]] | None = None,
    entrypoint_name: str = "entrypoint",
) -> RunResult:
    """Run the frame algorithm seeded from coefficients while tracking error against a known vector.

    The natural shape of the **synthetic-experiment path**: the
    algorithm iterates on the supplied ``coefficients`` (exactly as in
    :func:`frame_algorithm_on_coefficients`), but ``ctx.target`` is set
    to ``vector`` so per-iteration ``error = ||vector - y||`` stays
    well-defined. ``vector`` is **not** analysed — the coefficients
    are independent of it.

    Typical use cases:

    - Noise studies: ``coefficients = T* vector + noise``.
    - Model-mismatch experiments: synthesise coefficients from a
      different frame and reconstruct against this one.
    - Replay from disk: load measurement coefficients alongside the
      known ground truth.

    This is exactly equivalent to::

        from frameflow.pipeline import (
            VectorAndCoefficientEntrypointStep, frame_algorithm_steps, run,
        )
        steps = frame_algorithm_steps(
            VectorAndCoefficientEntrypointStep(
                "entrypoint", vector=vector, coefficients=coefficients,
                activation=activation,
            ),
            num_iters, alpha=alpha,
        )
        ctx = make_context(frame, y0=y0)
        run(ctx, steps)
    """
    entry = VectorAndCoefficientEntrypointStep(
        entrypoint_name,
        vector=vector,
        coefficients=coefficients,
        activation=activation,
    )
    return _run_frame_algorithm(frame, entry, num_iters, alpha=alpha, y0=y0)


def frame_algorithm(
    frame: Frame,
    input_array: npt.NDArray[np.floating[Any]],
    num_iters: int = 20,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
    y0: npt.NDArray[np.floating[Any]] | None = None,
    entrypoint_name: str = "entrypoint",
) -> RunResult:
    """Run the frame algorithm; dispatches by input shape.

    Convenience wrapper that picks between
    :func:`frame_algorithm_on_vector` and
    :func:`frame_algorithm_on_coefficients` based on the leading
    dimension of ``input_array``:

    - ``input_array.shape[0] == frame.vector_space_dim`` -> vector path.
    - ``input_array.shape[0] == frame.number_of_frame_vectors`` ->
      coefficients path.

    Raises :class:`ValueError` when the length is ambiguous (square
    frames with ``n == m``) or matches neither dimension. Call the
    explicit named function in those cases. To pass **both** a known
    target and pre-measured coefficients (a synthetic-experiment shape),
    call :func:`frame_algorithm_on_vector_and_coefficients` directly.
    """
    arr = np.asarray(input_array)
    if arr.ndim == 0:
        raise ValueError("frame_algorithm input must be a vector, got 0-D")
    length = int(arr.shape[0])
    n = frame.vector_space_dim
    m = frame.number_of_frame_vectors
    if n == m:
        raise ValueError(
            f"frame is square (n == m == {n}); cannot dispatch frame_algorithm "
            "by shape. Use frame_algorithm_on_vector or "
            "frame_algorithm_on_coefficients explicitly."
        )
    if length == n:
        return frame_algorithm_on_vector(
            frame,
            arr,
            num_iters,
            activation=activation,
            alpha=alpha,
            y0=y0,
            entrypoint_name=entrypoint_name,
        )
    if length == m:
        return frame_algorithm_on_coefficients(
            frame,
            arr,
            num_iters,
            activation=activation,
            alpha=alpha,
            y0=y0,
            entrypoint_name=entrypoint_name,
        )
    raise ValueError(
        f"input_array length {length} matches neither frame.vector_space_dim={n} "
        f"nor frame.number_of_frame_vectors={m}; "
        "use frame_algorithm_on_vector or frame_algorithm_on_coefficients explicitly."
    )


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
        Signal-space stems require ``result["target"]`` to be non-None.
    backend:
        ``"matplotlib"`` or ``"bokeh"``.
    animation_seconds:
        Duration of the body of the animation.
    show_rhs_stems:
        Whether to show the static activated-RHS reference stem.
    show_error_panel:
        Whether to include the growing-error panel beside the stem
        panel. When ``result["target"]`` is ``None`` the panel switches
        automatically to the algorithm-side residual norm.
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
    the ``"error"`` key. On the coefficient-data path the series falls
    back to ``"residual_norm"`` (since ``"error"`` is ``NaN`` with no
    ground truth).
    """
    from frameflow import viz

    rows = result.get("trace", {}).get(step_name, [])
    if not rows:
        raise ValueError(f"trace['{step_name}'] is empty; nothing to plot")
    err_key: str
    y_label: str
    title: str
    sample_err = rows[0].get("error", None)
    if sample_err is None or (isinstance(sample_err, float) and np.isnan(sample_err)):
        err_key = "residual_norm"
        y_label = r"$\|\mathrm{rhs} - S y_k\|$"
        title = "Residual norm"
    else:
        err_key = "error"
        y_label = r"$\|x - y_k\|$"
        title = "Reconstruction error"
    errors = get_errors(result["trace"], step_name=step_name, key=err_key)
    x_values = np.arange(errors.size, dtype=np.float64)
    line = viz.LineGlyph(
        data=viz.StaticVectorData(x=x_values, y=errors.astype(np.float64)),
        style=viz.GlyphStyle(color="C2", line_width=1.5, marker_size=4),
    )
    panel = viz.PanelSpec(
        name="error",
        glyphs=(line,),
        title=title,
        x_label="iteration",
        y_label=y_label,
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
    entrypoint_step_name: str = "entrypoint",
    figsize: tuple[float, float] = (8.0, 4.0),
    dpi: int = 120,
) -> Any:
    """Render a static stem of analysis coefficients at one iteration.

    The default ``snapshot_index=-1`` shows the coefficients at the last
    iteration. ``snapshot_index=0`` shows the activated coefficients
    from the entrypoint step (i.e. before any algorithm iterations).

    The reference stem is ``raw_coefficients`` (``T* target`` before any
    activation, or the user-supplied measurement coefficients on the
    coefficient-data path), so the figure makes it easy to compare what
    the activation removed against what the algorithm recovered.

    For complex-valued frames, convert coefficients to real values before
    plotting (e.g. ``np.abs``).
    """
    from frameflow import viz

    coeff_snapshots, raw_target = viz.recovery_analysis_coefficient_timeseries(
        result["trace"],
        step_name=step_name,
        entrypoint_step_name=entrypoint_step_name,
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
