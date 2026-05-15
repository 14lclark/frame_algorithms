"""
Composable frame reconstruction: steps share a mutable context and append
structured snapshots to ``trace`` so every intermediate is retained.

Activation-style behavior is modeled as optional transforms on analysis
coefficients (inner products with frame vectors) and optional maps on the
signal vectors themselves.

**``ReconstructionContext.extras`` conventions**

- ``rhs`` — fixed right-hand side vector in signal space (typically ``S`` applied
  to post-activation analysis coefficients of the target); set by
  :class:`PrecomputeRhsFromTargetStep`.
- ``rhs_coefficients`` — coefficient vector used to form ``rhs``.
- ``last_synthesis`` — optional cache from :class:`SynthesisStep` when
  ``store_extras_key`` is set (default ``"last_synthesis"``).

**Trace payloads (built-in steps)**

- :class:`PrecomputeRhsFromTargetStep` — ``target``, ``rhs``, ``rhs_coefficients``,
  ``raw_coefficients``, ``activation_metadata``.
- :class:`StandardFrameUpdateStep` — ``estimate_before``, ``analysis_coefficients``,
  ``Sy``, ``residual``, ``rhs`` (copy for a self-contained row), ``estimate`` (after),
  ``alpha``, ``error``.
- :class:`AnalysisStep` — ``input_vector``, ``raw_coefficients``, ``coefficients``, …
- :class:`SynthesisStep` — ``coefficients``, ``synthesis``.
- :class:`VectorMapStep` — ``vector_before``, ``vector`` (after), ``transform_metadata``.

Rolling fields on ``ctx`` (``estimate``, ``coefficients``, …) are still overwritten
each step; use ``ctx.trace`` for full history (each entry should store copies).

**Automatic state mutation log**

:class:`ReconstructionContext` can append to ``mutation_log`` when tracked
fields (``estimate``, ``target``, ``coefficients``) are **reassigned** via
``setattr``, and — when ``autotrace_inplace`` is true — when those arrays are
**mutated in place** (``__setitem__``, augmented assignment, ufuncs with ``out=``).
See :mod:`frameflow.tracing_ndarray`. Toggle with ``autotrace_enabled`` /
``autotrace_inplace``. In-place updates on ``ctx.extras[key] = …`` are still not
tracked (dict item assignment does not run ``setattr`` on ``extras``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, NotRequired, Protocol, TypedDict, runtime_checkable

import numpy as np
import numpy.typing as npt

from frameflow.frame import Frame
from frameflow.tracing_ndarray import TracingNDArray, as_tracing_ndarray

# (m,1) coefficient vector from analysis -> possibly modified coeffs + metadata
CoefficientTransform = Callable[
    [npt.NDArray[np.floating[Any]]],
    tuple[npt.NDArray[np.floating[Any]], dict[str, Any]],
]

# (n,1) vector -> new vector + metadata
VectorTransform = Callable[
    [npt.NDArray[np.floating[Any]]],
    tuple[npt.NDArray[np.floating[Any]], dict[str, Any]],
]


def as_column(v: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
    if v.ndim == 1:
        return v.reshape(-1, 1)
    return v


def _snapshot_mutation_value(val: Any) -> Any:
    """Deep-enough copy for autotrace rows (arrays only; None and scalars as-is)."""
    if isinstance(val, np.ndarray):
        return val.copy()
    return val


class MutationLogEntry(TypedDict):
    """One row from :attr:`ReconstructionContext.mutation_log` (setattr autotrace)."""

    field: str
    prev: Any
    value: Any
    kind: NotRequired[Literal["assign", "inplace"]]


@dataclass
class ReconstructionContext:
    """
    Mutable state for one run.

    - ``target``, ``estimate``, ``coefficients`` — **current** rolling state (each
      step may overwrite these). They are *not* a history.
    - ``trace`` — **append-only** log: each ``record()`` pushes a new dict onto
      ``trace[step_name]``. Payload values should be copies (e.g. ``arr.copy()``)
      so later overwrites on ``ctx`` do not mutate past trace entries. Use this
      for debugging, plotting, and reproducibility.
    - ``extras`` — scratch space (e.g. fixed RHS ``rhs`` for iterative schemes);
      keys may be overwritten when a step chooses to refresh them.
    - ``mutation_log`` — **setattr** and (when ``autotrace_inplace``) **in-place**
      array mutation audit for ``estimate`` / ``target`` / ``coefficients``; see
      ``mutation_tracked_fields`` and :mod:`frameflow.tracing_ndarray`.
    """

    mutation_tracked_fields: ClassVar[frozenset[str]] = frozenset(
        {"estimate", "target", "coefficients"}
    )

    frame: Frame
    target: npt.NDArray[np.floating[Any]]
    estimate: npt.NDArray[np.floating[Any]]
    trace: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    coefficients: npt.NDArray[np.floating[Any]] | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    autotrace_enabled: bool = True
    autotrace_inplace: bool = True
    mutation_log: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _ctx_init_complete: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_ctx_init_complete", True)

    def _record_inplace_mutation(
        self, field: str, prev: npt.NDArray[Any], post: npt.NDArray[Any]
    ) -> None:
        """Called from :class:`~frameflow.tracing_ndarray.TracingNDArray` (weakref to ``self``)."""
        if not object.__getattribute__(self, "autotrace_enabled"):
            return
        self.mutation_log.append(
            {
                "field": field,
                "prev": prev,
                "value": post,
                "kind": "inplace",
            }
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in type(self).mutation_tracked_fields
            and isinstance(value, np.ndarray)
            and not isinstance(value, TracingNDArray)
            and getattr(self, "autotrace_inplace", True)
            and getattr(self, "autotrace_enabled", True)
        ):
            value = as_tracing_ndarray(value, self, name)

        if name in type(self).mutation_tracked_fields and getattr(
            self, "_ctx_init_complete", False
        ):
            try:
                if object.__getattribute__(self, "autotrace_enabled"):
                    prev = object.__getattribute__(self, name)
                    row: MutationLogEntry = {
                        "field": name,
                        "prev": _snapshot_mutation_value(prev),
                        "value": _snapshot_mutation_value(value),
                        "kind": "assign",
                    }
                    object.__getattribute__(self, "mutation_log").append(dict(row))
            except AttributeError:
                pass
        object.__setattr__(self, name, value)

    def clear_mutation_log(self) -> None:
        """Remove all autotrace rows (does not affect ``trace``)."""
        self.mutation_log.clear()

    def mutation_values(self, field: str) -> list[Any]:
        """New values for ``field`` in chronological order (each ndarray is a copy)."""
        return [e["value"] for e in self.mutation_log if e["field"] == field]

    def mutation_events_table(self) -> list[dict[str, Any]]:
        """Flat rows suitable for ``pandas.DataFrame.from_records`` (shallow copy)."""
        return [dict(e) for e in self.mutation_log]

    def mutation_events_dataframe(self) -> Any:
        """``pandas.DataFrame`` view of :meth:`mutation_events_table` (lazy-imports pandas)."""
        import pandas as pd

        return pd.DataFrame(self.mutation_events_table())

    def record(self, step_name: str, **payload: Any) -> None:
        self.trace.setdefault(step_name, []).append(dict(payload))


@runtime_checkable
class Step(Protocol):
    """A labeled pipeline stage.

    Implementations should append **copies** of any arrays/tensors they want to
    retain to ``ctx.trace`` via :meth:`ReconstructionContext.record`, because
    ``ctx`` fields are updated in place for the next step.

    For **whole-field** replacements on ``estimate`` / ``target`` / ``coefficients``,
    :class:`ReconstructionContext` can also append to ``mutation_log`` automatically
    when ``autotrace_enabled`` is true (see module docstring).
    """

    name: str

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext: ...


@dataclass
class AnalysisStep:
    """
    Apply the analysis operator T* to a chosen vector field, optionally
    post-process coefficients (activations on inner products).
    """

    name: str
    vector_field: str = "estimate"
    coefficient_transform: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        if self.vector_field not in ("estimate", "target"):
            raise ValueError("vector_field must be 'estimate' or 'target'")
        vec = ctx.estimate if self.vector_field == "estimate" else ctx.target
        input_vector = as_column(vec).copy()
        raw = ctx.frame.analysis(input_vector)
        coeffs: npt.NDArray[np.floating[Any]]
        if self.coefficient_transform is None:
            coeffs = raw
            transform_meta: dict[str, Any] | None = {}
        else:
            coeffs, transform_meta = self.coefficient_transform(raw)
        ctx.coefficients = coeffs
        ctx.record(
            self.name,
            input_vector=input_vector,
            raw_coefficients=raw.copy(),
            coefficients=coeffs.copy(),
            transform_metadata=transform_meta,
            vector_field=self.vector_field,
        )
        return ctx


@dataclass
class SynthesisStep:
    """Map current ``ctx.coefficients`` through the synthesis operator."""

    name: str
    store_extras_key: str | None = "last_synthesis"

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        if ctx.coefficients is None:
            raise ValueError("coefficients unset; run AnalysisStep first")
        out = ctx.frame.synthesis(ctx.coefficients)
        if self.store_extras_key is not None:
            ctx.extras[self.store_extras_key] = out
        ctx.record(
            self.name,
            coefficients=ctx.coefficients.copy(),
            synthesis=out.copy(),
        )
        return ctx


@dataclass
class VectorMapStep:
    """Apply an arbitrary map to ``estimate`` or ``target`` (e.g. denoising)."""

    name: str
    vector_field: str
    transform: VectorTransform

    def __post_init__(self) -> None:
        if self.vector_field not in ("estimate", "target"):
            raise ValueError("vector_field must be 'estimate' or 'target'")

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        arr = ctx.estimate if self.vector_field == "estimate" else ctx.target
        vector_before = as_column(arr).copy()
        new_arr, meta = self.transform(vector_before)
        if self.vector_field == "estimate":
            ctx.estimate = new_arr
        else:
            ctx.target = new_arr
        ctx.record(
            self.name,
            vector_before=vector_before,
            vector=new_arr.copy(),
            transform_metadata=meta,
        )
        return ctx


@dataclass
class PrecomputeRhsFromTargetStep:
    """
    For algorithms using a fixed right-hand side ``Sv`` with possibly
    nonlinear measurements of ``x``: store ``rhs`` and ``rhs_coefficients``.
    """

    name: str
    activation: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        raw = ctx.frame.analysis(as_column(ctx.target))
        coeffs: npt.NDArray[np.floating[Any]]
        if self.activation is None:
            coeffs = raw
            act_meta: dict[str, Any] | None = {}
        else:
            coeffs, act_meta = self.activation(raw)
        rhs = ctx.frame.synthesis(coeffs)
        ctx.extras["rhs_coefficients"] = coeffs
        ctx.extras["rhs"] = rhs
        ctx.record(
            self.name,
            target=ctx.target.copy(),
            rhs=rhs.copy(),
            rhs_coefficients=coeffs.copy(),
            raw_coefficients=raw.copy(),
            activation_metadata=act_meta,
        )
        return ctx


@dataclass
class StandardFrameUpdateStep:
    """One standard-frame iteration update: ``y <- y + alpha * (rhs - S T* y)``."""

    name: str
    alpha: float | str | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        rhs = ctx.extras.get("rhs")
        if rhs is None:
            raise ValueError("extras['rhs'] missing; run PrecomputeRhsFromTargetStep first")
        estimate_before = ctx.estimate.copy()
        analysis_coefficients = ctx.frame.analysis(as_column(ctx.estimate))
        Sy = ctx.frame.synthesis(analysis_coefficients)
        residual = rhs - Sy
        a = self._resolve_alpha(ctx)
        ctx.estimate = estimate_before + a * residual
        err = float(np.linalg.norm(ctx.target - ctx.estimate))
        ctx.record(
            self.name,
            estimate_before=estimate_before,
            analysis_coefficients=analysis_coefficients.copy(),
            Sy=Sy.copy(),
            residual=residual.copy(),
            rhs=rhs.copy(),
            estimate=ctx.estimate.copy(),
            alpha=a,
            error=err,
        )
        return ctx

    def _resolve_alpha(self, ctx: ReconstructionContext) -> float:
        if isinstance(self.alpha, (float, int)):
            return float(self.alpha)
        if self.alpha is None:
            a, b = float(ctx.frame.A), float(ctx.frame.B)
            return 2.0 / (a + b)
        if self.alpha == "B":
            return 1.0 / float(ctx.frame.B)
        if self.alpha == "A":
            return 1.0 / float(ctx.frame.A)
        raise ValueError("alpha must be float, None, 'A', or 'B'")


@dataclass
class RepeatedStep:
    """Run ``inner`` a fixed number of times (each inner step records to trace)."""

    inner: Step
    count: int
    name: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "name",
            f"repeat({getattr(self.inner, 'name', 'anonymous')},{self.count})",
        )

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        for _ in range(self.count):
            ctx = self.inner(ctx)
        return ctx


@dataclass
class Sequential:
    """Run substeps in order."""

    name: str
    steps: tuple[Step, ...]

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        for s in self.steps:
            ctx = s(ctx)
        ctx.record(self.name, completed=True)
        return ctx


def run_pipeline(ctx: ReconstructionContext, steps: list[Step]) -> ReconstructionContext:
    for step in steps:
        ctx = step(ctx)
    return ctx


def standard_frame_pipeline(
    frame: Frame,
    target: npt.NDArray[np.floating[Any]],
    num_iters: int,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
) -> ReconstructionContext:
    """
    Equivalent structure to ``standard_frame_algorithm``: ``y_0 = 0``, then
    standard-frame iterations toward ``rhs = S(activation(T* x))``.
    (The same gradient step is often called **Landweber** iteration in the literature.)
    """
    y0 = np.zeros_like(as_column(target))
    ctx = ReconstructionContext(frame=frame, target=as_column(target), estimate=y0)
    steps: list[Step] = [
        PrecomputeRhsFromTargetStep("precompute_rhs", activation=activation),
        RepeatedStep(
            StandardFrameUpdateStep("standard_frame", alpha=alpha),
            num_iters,
        ),
    ]
    return run_pipeline(ctx, steps)
