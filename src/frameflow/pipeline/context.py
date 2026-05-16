"""Reconstruction context: mutable per-run state with autotrace + pipeline scope."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

from frameflow.frame.base import Frame
from frameflow.tracing import TracingNDArray, as_tracing_ndarray

__all__ = ["MutationLogEntry", "ReconstructionContext"]


def _snapshot_mutation_value(val: Any) -> Any:
    """Deep-enough copy for autotrace rows (arrays only; None and scalars as-is)."""
    if isinstance(val, np.ndarray):
        return val.copy()
    return val


class MutationLogEntry(TypedDict):
    """One row from :attr:`ReconstructionContext.mutation_log`."""

    field: str
    prev: Any
    value: Any
    kind: NotRequired[Literal["assign", "inplace"]]


@dataclass
class ReconstructionContext:
    """Mutable state for one run.

    - ``target`` — the **ground-truth signal** in the R&D / testing path,
      and ``None`` in the real-world path where only measurement
      coefficients are known. When ``None`` the per-iteration ``error``
      diagnostic is recorded as ``NaN``; the algorithm-side
      ``residual_norm`` (``||rhs - S y||``) is always recorded and is
      the natural convergence metric.
    - ``estimate``, ``coefficients`` — current rolling state, overwritten
      by steps. They are *not* a history.
    - ``trace`` — **append-only** log: each ``record()`` call pushes a new
      dict onto ``trace[step_name]``. Payload values should be copies so
      later overwrites on ``ctx`` do not mutate past trace entries.
    - ``extras`` — scratch space; ``rhs`` / ``rhs_coefficients`` are
      populated by the first step of every pipeline (an
      :class:`~frameflow.pipeline.entrypoints.EntrypointStep` instance,
      such as ``VectorEntrypointStep`` or ``CoefficientEntrypointStep``).
    - ``mutation_log`` — autotrace audit for assigns / in-place mutations
      on the tracked fields.
    - ``pipeline_mutation_log_start`` — index into ``mutation_log``
      recorded by :func:`frameflow.pipeline.run` at the top of each run;
      ``pipeline_mutation_log()`` returns the per-run slice.

    The autotrace audit is intentionally permissive: dict-item
    assignments on ``ctx.extras[key] = ...`` are **not** tracked
    (``setattr`` is not invoked on ``extras``).
    """

    mutation_tracked_fields: ClassVar[frozenset[str]] = frozenset(
        {"estimate", "target", "coefficients"}
    )

    frame: Frame
    target: npt.NDArray[np.floating[Any]] | None
    estimate: npt.NDArray[np.floating[Any]]
    trace: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    coefficients: npt.NDArray[np.floating[Any]] | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    autotrace_enabled: bool = True
    autotrace_inplace: bool = True
    mutation_log: list[dict[str, Any]] = field(default_factory=list, repr=False)
    pipeline_mutation_log_start: int | None = field(default=None, repr=False)
    _ctx_init_complete: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_ctx_init_complete", True)

    def _record_inplace_mutation(
        self,
        field: str,
        prev: npt.NDArray[Any],
        post: npt.NDArray[Any],
    ) -> None:
        """Called from :class:`~frameflow.tracing.TracingNDArray`."""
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
        self.pipeline_mutation_log_start = None

    def pipeline_mutation_log(self) -> list[dict[str, Any]]:
        """Mutations recorded **inside** the most recent pipeline run.

        Slices ``mutation_log`` from ``pipeline_mutation_log_start``
        (set by :func:`frameflow.pipeline.run`) to the end. When the
        runner has not been invoked, returns the full log.
        """
        start = self.pipeline_mutation_log_start or 0
        return self.mutation_log[start:]

    def mutation_values(self, field: str) -> list[Any]:
        """New values for ``field`` in chronological order."""
        return [e["value"] for e in self.mutation_log if e["field"] == field]

    def mutation_events_table(self) -> list[dict[str, Any]]:
        """Flat rows suitable for ``pandas.DataFrame.from_records``."""
        return [dict(e) for e in self.mutation_log]

    def mutation_events_dataframe(self) -> Any:
        """Pandas DataFrame view of :meth:`mutation_events_table`."""
        import pandas as pd

        return pd.DataFrame(self.mutation_events_table())

    def record(self, step_name: str, **payload: Any) -> None:
        """Append a labelled snapshot to ``trace[step_name]``."""
        self.trace.setdefault(step_name, []).append(dict(payload))
