"""
Script-style helpers for running reconstruction pipelines without composing dataclasses.

Advanced users can ignore this module and use :mod:`frameflow.reconstruction_pipeline` or
:mod:`frameflow.pipeline` directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import pandas as pd

from frameflow.frame import Frame
from frameflow.reconstruction_pipeline import (
    CoefficientTransform,
    ReconstructionContext,
    Step,
    as_column,
    run_pipeline,
    standard_frame_pipeline,
)
from frameflow.tracing_ndarray import strip_tracing_subtype


class SimpleRunResult(TypedDict):
    """Structured return from :func:`run` / :func:`standard_frame` (plain dict, MATLAB-friendly)."""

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
    """Build a :class:`~frameflow.reconstruction_pipeline.ReconstructionContext` in column form."""
    t = as_column(target)
    y = as_column(y0) if y0 is not None else np.zeros_like(t)
    return ReconstructionContext(frame=frame, target=t, estimate=y)


def _to_result(ctx: ReconstructionContext) -> SimpleRunResult:
    return {
        "estimate": strip_tracing_subtype(np.asarray(ctx.estimate)),
        "target": strip_tracing_subtype(np.asarray(ctx.target)),
        "trace": ctx.trace,
        "extras": dict(ctx.extras),
        "mutation_log": list(ctx.mutation_log),
    }


def run(
    frame: Frame,
    target: npt.NDArray[np.floating[Any]],
    steps: list[Step],
    *,
    y0: npt.NDArray[np.floating[Any]] | None = None,
) -> SimpleRunResult:
    """
    Run an ordered list of steps and return estimates, trace, and extras as a dict.

    This is a thin wrapper around :func:`frameflow.reconstruction_pipeline.run_pipeline`.
    """
    ctx = make_context(frame, target, y0=y0)
    run_pipeline(ctx, steps)
    return _to_result(ctx)


def standard_frame(
    frame: Frame,
    target: npt.NDArray[np.floating[Any]],
    num_iters: int,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
) -> SimpleRunResult:
    """
    Standard frame algorithm in pipeline form: precompute ``rhs`` from the target,
    then ``num_iters`` updates ``y ← y + α (rhs - S T* y)``.

    Same mathematics as :func:`frameflow.reconstruction_pipeline.standard_frame_pipeline`.
    In inverse-problems literature the same gradient step is often called **Landweber**
    iteration; we use “standard frame” here as the primary name.
    """
    ctx = standard_frame_pipeline(
        frame,
        target,
        num_iters,
        activation=activation,
        alpha=alpha,
    )
    return _to_result(ctx)


@dataclass
class FunctionStep:
    """Callable wrapper implementing :class:`~frameflow.reconstruction_pipeline.Step`."""

    name: str
    fn: Callable[[ReconstructionContext], ReconstructionContext]

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        return self.fn(ctx)


def function_step(
    name: str,
    fn: Callable[[ReconstructionContext], ReconstructionContext],
) -> FunctionStep:
    """Build a step from any function ``(ctx) -> ctx`` (record inside ``fn`` as needed)."""
    return FunctionStep(name=name, fn=fn)


def get_errors(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str = "standard_frame",
    key: str = "error",
) -> npt.NDArray[np.float64]:
    """Collect ``key`` from each payload dict in ``trace[step_name]`` into a 1D array."""
    entries = trace.get(step_name, [])
    return np.asarray([float(e[key]) for e in entries], dtype=np.float64)


def trace_to_dataframe(trace: Mapping[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """
    Flatten trace payloads into a long-form table (convenience for analysis / plotting).

    Columns: ``step``, ``index``, plus payload keys (values coerced where possible).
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
