"""
Recovery stem-animation application.

Bridges a :func:`frameflow.reconstruct` result to a backend-agnostic
:class:`~frameflow.viz.spec.FigureSpec` showing a stem plot of a reference
vector (target / raw coefficients) and a moving estimate stem per iteration,
optionally with an extra static ``rhs`` stem and a growing reconstruction-error
trace alongside.

This is the **only** module in ``frameflow.viz`` that knows about
reconstruction-specific keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, assert_never

import numpy as np
import numpy.typing as npt

from frameflow.viz.animation import AnimationTiming
from frameflow.viz.panels import make_growing_trace_panel, make_stem_panel
from frameflow.viz.spec import (
    FigureSpec,
    GlyphStyle,
    GridLayout,
    LegendSpec,
    SnapshotVectorData,
    StaticVectorData,
    StemGlyph,
)
from frameflow.viz.trace_extract import (
    field_from_first_row,
    field_per_step_with_fallback,
    stack_field_from_trace,
)

StemQuantity = Literal["signal", "analysis_coefficients"]


# --- Recovery-named trace extractors (thin wrappers over the generic helpers) ---


def recovery_estimate_timeseries(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str = "frame_algorithm",
    estimate_key: str = "estimate",
    estimate_before_key: str = "estimate_before",
) -> npt.NDArray[np.float64]:
    """
    Signal-space estimate snapshots over algorithm time.

    Thin wrapper for :func:`frameflow.viz.trace_extract.stack_field_from_trace`
    with the conventional recovery key names.
    """
    return stack_field_from_trace(
        trace,
        step_name=step_name,
        key=estimate_key,
        prepend_first_row_key=estimate_before_key,
    )


def recovery_error_timeseries(
    trace: Mapping[str, list[dict[str, Any]]],
    target: npt.NDArray[np.floating[Any]] | None,
    y_steps: npt.NDArray[np.floating[Any]],
    *,
    step_name: str = "frame_algorithm",
    error_key: str = "error",
) -> npt.NDArray[np.float64]:
    """
    ``||target - y||`` aligned with :func:`recovery_estimate_timeseries` output.

    When ``target`` is ``None`` (coefficient-data path, no ground
    truth) the series is filled with NaN at the same length so the
    timeline still aligns with the stem timeline; use the
    ``"residual_norm"`` field on the trace as the convergence
    diagnostic instead.

    When ``y_steps`` has one more row than the trace step (a leading
    ``estimate_before``), the first error sample is computed from
    ``y_steps[0]`` and subsequent samples come from
    ``trace[step_name][j - 1][error_key]`` (falling back to a recomputed
    norm).
    """
    y = np.asarray(y_steps, dtype=np.float64)
    n = int(y.shape[0])
    m = len(trace.get(step_name, []))
    if n == m + 1:
        offset = 1
    elif n == m:
        offset = 0
    else:
        msg = (
            f"y_steps length {n} incompatible with trace[{step_name!r}] length {m} "
            "(expected n = m or n = m + 1)"
        )
        raise ValueError(msg)
    if target is None:
        return np.full(n, np.nan, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)

    def fallback(j: int) -> float:
        return float(np.linalg.norm(tgt - y[j].reshape(-1)))

    return field_per_step_with_fallback(
        trace,
        step_name=step_name,
        key=error_key,
        fallback_for_index=fallback,
        num_values=n,
        offset=offset,
    )


def recovery_residual_norm_timeseries(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str = "frame_algorithm",
    residual_norm_key: str = "residual_norm",
) -> npt.NDArray[np.float64] | None:
    """
    Per-iteration ``||rhs - S y||`` recorded by
    :class:`~frameflow.pipeline.algorithms.FrameAlgorithmStep`.

    Returns ``None`` when the trace doesn't carry the
    ``residual_norm_key`` field (older traces).
    """
    rows = trace.get(step_name, [])
    if not rows or any(residual_norm_key not in row for row in rows):
        return None
    return np.asarray([float(row[residual_norm_key]) for row in rows], dtype=np.float64)


def recovery_analysis_coefficient_timeseries(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str = "frame_algorithm",
    entrypoint_step_name: str = "entrypoint",
    rhs_coeff_key: str = "rhs_coefficients",
    raw_coeff_key: str = "raw_coefficients",
    analysis_key: str = "analysis_coefficients",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Coefficient-space snapshots aligned with the frame-algorithm trace.

    Returns ``(coeff_snapshots, raw_target_coeffs)`` where ``coeff_snapshots[0]``
    is the activated ``rhs_coefficients`` from the entrypoint row and rows
    1..N are ``analysis_coefficients`` (``T*`` applied to the estimate before
    each update). ``raw_target_coeffs`` is ``raw_coefficients`` from the
    entrypoint row (``T* target`` before activation, or the supplied
    measurement coefficients on the coefficient-data path), suitable as
    a reference stem.
    """
    pc_rows = trace.get(entrypoint_step_name)
    sf_rows = trace.get(step_name)
    if not sf_rows:
        msg = f"trace[{step_name!r}] is missing or empty"
        raise ValueError(msg)
    if not pc_rows:
        msg = f"trace[{entrypoint_step_name!r}] is required for analysis_coefficients mode"
        raise ValueError(msg)
    pre0 = pc_rows[0]
    if rhs_coeff_key not in pre0 or raw_coeff_key not in pre0:
        msg = f"entrypoint row 0 must contain {rhs_coeff_key!r} and {raw_coeff_key!r}"
        raise KeyError(msg)
    act0 = np.asarray(pre0[rhs_coeff_key], dtype=np.float64).reshape(-1)
    raw_t = np.asarray(pre0[raw_coeff_key], dtype=np.float64).reshape(-1)
    m = int(act0.size)
    if raw_t.size != m:
        msg = "raw_coefficients length must match rhs_coefficients"
        raise ValueError(msg)
    parts: list[npt.NDArray[np.float64]] = [act0]
    for i, row in enumerate(sf_rows):
        if analysis_key not in row:
            msg = f"trace[{step_name!r}][{i}] has no {analysis_key!r}"
            raise KeyError(msg)
        v = np.asarray(row[analysis_key], dtype=np.float64).reshape(-1)
        if v.size != m:
            msg = f"mismatched coefficient length at index {i}: expected {m}, got {v.size}"
            raise ValueError(msg)
        parts.append(v)
    return np.stack(parts, axis=0).astype(np.float64, copy=False), raw_t


def activation_rhs_vector(
    result: Mapping[str, Any],
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str = "frame_algorithm",
    target_length: int | None = None,
) -> npt.NDArray[np.float64] | None:
    """
    Signal-space ``S(activation(T* target))`` if present in ``result['extras']`` or
    in the first row of ``trace[step_name]``.
    """
    extras = result.get("extras")
    rhs_obj: Any = None
    if isinstance(extras, Mapping):
        rhs_obj = extras.get("rhs")
    if rhs_obj is None:
        rows = trace.get(step_name)
        if rows and isinstance(rows[0], Mapping):
            rhs_obj = rows[0].get("rhs")
    if rhs_obj is None:
        return None
    v = np.asarray(rhs_obj, dtype=np.float64).reshape(-1)
    if target_length is not None and v.size != target_length:
        return None
    return v


def activation_rhs_coefficients(
    result: Mapping[str, Any],
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    entrypoint_step_name: str = "entrypoint",
    coeff_length: int | None = None,
    rhs_coeff_key: str = "rhs_coefficients",
) -> npt.NDArray[np.float64] | None:
    """Activated analysis coefficients, for use as an optional third stem."""
    extras = result.get("extras")
    if isinstance(extras, Mapping):
        cobj = extras.get(rhs_coeff_key)
        if cobj is not None:
            arr = np.asarray(cobj, dtype=np.float64).reshape(-1)
            if coeff_length is not None and arr.size != coeff_length:
                return None
            return arr
    v_first = field_from_first_row(trace, step_name=entrypoint_step_name, key=rhs_coeff_key)
    if v_first is None:
        return None
    if coeff_length is not None and v_first.size != coeff_length:
        return None
    return v_first


def _error_series_for_coeff_stem_snapshots(
    err_signal: npt.NDArray[np.float64],
    num_coeff_snapshots: int,
) -> npt.NDArray[np.float64]:
    """
    Map signal-space error samples onto the longer coefficient timeline.

    The coefficient stem timeline begins with one extra snapshot (the activated
    ``rhs_coefficients`` before any update), so we duplicate the first error
    sample and shift the rest by one.
    """
    es = np.asarray(err_signal, dtype=np.float64).reshape(-1)
    n_e = int(es.size)
    out = np.empty(num_coeff_snapshots, dtype=np.float64)
    out[0] = float(es[0])
    for j in range(1, num_coeff_snapshots):
        out[j] = float(es[min(j - 1, n_e - 1)])
    return out


# --- Application config + builder ---


@dataclass(frozen=True)
class RecoveryStemFigureConfig:
    """All the recovery-specific knobs for :func:`build_recovery_stem_figure_spec`."""

    stem_quantity: StemQuantity = "signal"
    step_name: str = "frame_algorithm"
    entrypoint_step_name: str = "entrypoint"
    target: npt.NDArray[np.floating[Any]] | None = None
    show_rhs_stems: bool = False
    show_error_panel: bool = True
    error_key: str = "error"
    target_label: str = "target"
    estimate_label: str = "estimate"
    rhs_label: str = "rhs (activation applied)"
    title: str | None = None
    figsize: tuple[float, float] = (9.0, 5.0)
    dpi: int = 120
    show_legend: bool = True


def build_recovery_stem_figure_spec(
    result: Mapping[str, Any],
    config: RecoveryStemFigureConfig | None = None,
    *,
    animation: AnimationTiming | None = None,
) -> FigureSpec:
    """
    Assemble a stem-figure spec from a :func:`frameflow.reconstruct`-style result.

    With ``stem_quantity="signal"`` the stems live in signal space: a fixed
    target reference, an optional ``rhs`` stem, and one moving estimate stem
    per iteration. With ``stem_quantity="analysis_coefficients"`` the stems
    live in analysis space: ``raw_coefficients`` as the reference, optionally
    ``rhs_coefficients`` as a static second stem, and the analysis coefficients
    of each iteration's estimate as the moving stem (with snapshot 0 being the
    activated coefficients).

    When ``config.show_error_panel`` is true, a second panel shows the growing
    ``||x - y||`` (signal-space) trace aligned with the stem timeline.
    """
    if config is None:
        config = RecoveryStemFigureConfig()
    trace = result["trace"]
    target_obj: Any = result["target"] if config.target is None else config.target
    tgt: npt.NDArray[np.float64] | None
    if target_obj is None:
        tgt = None
    else:
        tgt = np.asarray(target_obj, dtype=np.float64).reshape(-1)
    y_signal = recovery_estimate_timeseries(trace, step_name=config.step_name)

    y_stem: npt.NDArray[np.float64]
    target_stem: npt.NDArray[np.float64]
    stem_x_label: str
    rhs_stem: npt.NDArray[np.float64] | None
    match config.stem_quantity:
        case "signal":
            if tgt is None:
                raise ValueError(
                    "signal-space recovery stems need a target vector; the "
                    "run was performed in the measurement / coefficients-only "
                    "path so no ground-truth signal is available. Use "
                    "stem_quantity='analysis_coefficients' or pass the "
                    "target explicitly via RecoveryStemFigureConfig(target=...)."
                )
            y_stem = y_signal
            target_stem = tgt
            stem_x_label = "index"
            rhs_stem = (
                activation_rhs_vector(
                    result, trace, step_name=config.step_name, target_length=tgt.size
                )
                if config.show_rhs_stems
                else None
            )
        case "analysis_coefficients":
            y_stem, raw_coeff = recovery_analysis_coefficient_timeseries(
                trace,
                step_name=config.step_name,
                entrypoint_step_name=config.entrypoint_step_name,
            )
            target_stem = raw_coeff
            stem_x_label = "coefficient index"
            rhs_stem = (
                activation_rhs_coefficients(
                    result,
                    trace,
                    entrypoint_step_name=config.entrypoint_step_name,
                    coeff_length=int(y_stem.shape[1]),
                )
                if config.show_rhs_stems
                else None
            )
        case _:
            assert_never(config.stem_quantity)

    n_snap = int(y_stem.shape[0])
    n_pts = int(y_stem.shape[1])
    x_axis = np.arange(n_pts, dtype=np.float64)

    stems: list[StemGlyph] = [
        StemGlyph(
            data=StaticVectorData(x=x_axis, y=target_stem),
            style=GlyphStyle(label=config.target_label, color="C0"),
        )
    ]
    if rhs_stem is not None:
        stems.append(
            StemGlyph(
                data=StaticVectorData(x=x_axis, y=rhs_stem),
                style=GlyphStyle(label=config.rhs_label, color="C3"),
            )
        )
    stems.append(
        StemGlyph(
            data=SnapshotVectorData(x=x_axis, ys=y_stem),
            style=GlyphStyle(label=config.estimate_label, color="C1"),
        )
    )

    legend = LegendSpec(visible=config.show_legend, location="outside_right")
    stem_title = config.title if config.title is not None else "Recovery (stem)"

    stem_panel = make_stem_panel(
        "stem",
        stems,
        row=0,
        col=0,
        title=stem_title,
        title_includes_snapshot=True,
        x_label=stem_x_label,
        y_label="value",
        legend=legend,
    )

    panels = [stem_panel]
    grid = GridLayout(rows=1, cols=1)

    if config.show_error_panel:
        err_panel_title = "Reconstruction error"
        err_panel_ylabel = r"$\|x - y\|$"
        err_color = "C2"
        err_sig: npt.NDArray[np.float64]
        if tgt is None:
            res = recovery_residual_norm_timeseries(trace, step_name=config.step_name)
            n_err = int(y_signal.shape[0])
            if res is None:
                err_sig = np.full(n_err, np.nan, dtype=np.float64)
            else:
                first = float(res[0]) if res.size > 0 else float("nan")
                combined = np.concatenate(
                    [np.array([first], dtype=np.float64), np.asarray(res, dtype=np.float64)]
                )
                err_sig = combined[:n_err]
            err_panel_title = "Residual norm"
            err_panel_ylabel = r"$\|rhs - S y\|$"
        else:
            err_sig = recovery_error_timeseries(
                trace,
                tgt,
                y_signal,
                step_name=config.step_name,
                error_key=config.error_key,
            )
        err_snapshots = (
            _error_series_for_coeff_stem_snapshots(err_sig, n_snap)
            if config.stem_quantity != "signal"
            else err_sig
        )
        snap_x = np.arange(n_snap, dtype=np.float64)
        err_panel = make_growing_trace_panel(
            "error",
            x_values=snap_x,
            y_values=err_snapshots,
            style=GlyphStyle(color=err_color, line_width=1.5, marker_size=4),
            row=0,
            col=1,
            title=err_panel_title,
            x_label="snapshot",
            y_label=err_panel_ylabel,
            x_lim=(-0.5, max(float(n_snap) - 0.5, 0.5)),
        )
        panels.append(err_panel)
        grid = GridLayout(rows=1, cols=2, width_ratios=(1.45, 0.95))

    return FigureSpec(
        panels=tuple(panels),
        grid=grid,
        figsize=config.figsize,
        dpi=config.dpi,
        title=None,
        num_snapshots=n_snap,
        animation=animation,
    )
