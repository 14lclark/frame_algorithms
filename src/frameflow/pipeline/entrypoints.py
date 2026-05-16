"""Entrypoint steps: how a reconstruction pipeline gets its starting data.

Every reconstruction pipeline begins with an :class:`EntrypointStep`. The
entrypoint:

1. Decides what ground-truth, if any, the pipeline gets to know about
   (sets ``ctx.target`` on the known-signal path, or leaves it
   ``None`` on the coefficient-data path).
2. Builds the algorithm's fixed RHS ``rhs = T f(T* x)``
   (``ctx.extras["rhs"]`` and ``ctx.extras["rhs_coefficients"]``).
3. Records the seeding event to ``ctx.trace`` with a uniform schema so
   downstream steps (and visualisation code) can locate the seeding row
   regardless of which subclass was used.

The :func:`frameflow.pipeline.run` runner enforces that the first step
of every pipeline is an :class:`EntrypointStep` instance. Subclass it to
implement custom seeding strategies (e.g. resuming from a saved run,
warm-starting from a different algorithm's output, …).

Two built-in entrypoints cover the common cases:

- :class:`VectorEntrypointStep` — seed from a known signal-space vector
  (the known-signal path). Applies an optional ``activation`` to the
  analysis coefficients to model a nonlinear acquisition stage.
- :class:`CoefficientEntrypointStep` — seed from pre-measured frame
  coefficients (the coefficient-data path). The signal is unknown;
  ``ctx.target`` stays ``None``.

A third built-in, :class:`VectorAndCoefficientEntrypointStep`, covers
the synthetic-experiment path where you supply both a ground-truth
signal *and* independent coefficients (e.g. noisy or perturbed). All
three emit the same trace-row schema so the rest of the pipeline does
not need to care which one was used.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from frameflow.linalg import as_column
from frameflow.pipeline.context import ReconstructionContext
from frameflow.pipeline.protocols import CoefficientTransform

__all__ = [
    "CoefficientEntrypointStep",
    "EntrypointStep",
    "VectorAndCoefficientEntrypointStep",
    "VectorEntrypointStep",
]


class EntrypointStep(ABC):
    """Abstract base class for steps that seed a reconstruction pipeline.

    Every pipeline run by :func:`frameflow.pipeline.run` must start with
    an instance of this class. Subclasses are responsible for:

    1. Populating ``ctx.extras["rhs"]`` and
       ``ctx.extras["rhs_coefficients"]`` so subsequent algorithm steps
       have an RHS to iterate against.
    2. Optionally setting ``ctx.target`` to a ground-truth vector for
       error tracking; leave it ``None`` when no ground truth is known.
    3. Calling ``ctx.record(self.name, **payload)`` once with a row that
       includes (at minimum) ``rhs``, ``rhs_coefficients``,
       ``raw_coefficients``, ``activation_metadata``, and ``target`` (or
       ``None``). The viz layer and trace-reading helpers depend on
       this schema.
    """

    name: str

    @abstractmethod
    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        """Seed ``ctx`` and return it. Must be idempotent on success."""

    def _record(
        self,
        ctx: ReconstructionContext,
        *,
        raw: npt.NDArray[Any],
        coeffs: npt.NDArray[Any],
        rhs: npt.NDArray[Any],
        activation_metadata: dict[str, Any] | None,
    ) -> None:
        """Standard seeding-row layout shared by both built-in entrypoints."""
        ctx.record(
            self.name,
            target=ctx.target.copy() if ctx.target is not None else None,
            rhs=rhs.copy(),
            rhs_coefficients=coeffs.copy(),
            raw_coefficients=raw.copy(),
            activation_metadata=activation_metadata,
        )


def _apply_activation(
    raw: npt.NDArray[Any],
    activation: CoefficientTransform | None,
) -> tuple[npt.NDArray[Any], dict[str, Any] | None]:
    if activation is None:
        return raw, {}
    return activation(raw)


@dataclass
class VectorEntrypointStep(EntrypointStep):
    """Seed a pipeline from a known signal-space vector.

    This is the **known-signal path**: the ground-truth signal
    ``vector`` is known, so the pipeline analyses it to obtain raw
    frame coefficients ``raw = T* vector``, optionally applies
    ``activation`` to model a nonlinear acquisition stage, then
    synthesises to build the fixed RHS ``rhs = T f(T* vector)``. Sets
    ``ctx.target`` so :class:`FrameAlgorithmStep` records
    ``error = ||target - estimate||`` per iteration.

    Parameters
    ----------
    name:
        Trace key (e.g. ``"entrypoint"``) under which the seeding row is
        recorded.
    vector:
        Signal-space vector of shape ``(n,)`` or ``(n, 1)`` where ``n =
        frame.vector_space_dim``.
    activation:
        Optional nonlinear measurement applied to the analysis
        coefficients. See
        :mod:`frameflow.activations` for the built-ins.
    """

    name: str
    vector: npt.NDArray[Any]
    activation: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        target = as_column(np.asarray(self.vector))
        n = ctx.frame.vector_space_dim
        if target.shape[0] != n:
            raise ValueError(
                f"VectorEntrypointStep.vector has length {target.shape[0]}; "
                f"expected frame.vector_space_dim = {n}"
            )
        ctx.target = target
        raw = ctx.frame.analysis(target)
        coeffs, act_meta = _apply_activation(raw, self.activation)
        rhs = ctx.frame.synthesis(coeffs)
        ctx.extras["rhs_coefficients"] = coeffs
        ctx.extras["rhs"] = rhs
        self._record(ctx, raw=raw, coeffs=coeffs, rhs=rhs, activation_metadata=act_meta)
        return ctx


@dataclass
class CoefficientEntrypointStep(EntrypointStep):
    """Seed a pipeline from pre-measured frame coefficients.

    This is the **coefficient-data path**: only the measured frame
    coefficients are available (e.g. straight from a sensor or a
    previous experiment). The pipeline synthesises them into the fixed
    RHS ``rhs = T f(c)`` without ever touching a target vector.
    ``ctx.target`` stays ``None`` and :class:`FrameAlgorithmStep`
    records ``error`` as ``NaN``; the algorithm-side
    ``residual_norm = ||rhs - S y||`` is the natural convergence
    diagnostic in this case.

    Parameters
    ----------
    name:
        Trace key (e.g. ``"entrypoint"``) under which the seeding row is
        recorded.
    coefficients:
        Raw measurement coefficients of shape ``(m,)`` or ``(m, 1)``
        where ``m = frame.number_of_frame_vectors``.
    activation:
        Optional post-processing applied to the raw coefficients before
        they are used as ``rhs_coefficients``. Rare in practice — the
        measurements typically arrive already post-activation — but
        supported for symmetry with :class:`VectorEntrypointStep`.
    """

    name: str
    coefficients: npt.NDArray[Any]
    activation: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        raw = as_column(np.asarray(self.coefficients))
        m = ctx.frame.number_of_frame_vectors
        if raw.shape[0] != m:
            raise ValueError(
                f"CoefficientEntrypointStep.coefficients has length {raw.shape[0]}; "
                f"expected frame.number_of_frame_vectors = {m}"
            )
        coeffs, act_meta = _apply_activation(raw, self.activation)
        rhs = ctx.frame.synthesis(coeffs)
        ctx.extras["rhs_coefficients"] = coeffs
        ctx.extras["rhs"] = rhs
        self._record(ctx, raw=raw, coeffs=coeffs, rhs=rhs, activation_metadata=act_meta)
        return ctx


@dataclass
class VectorAndCoefficientEntrypointStep(EntrypointStep):
    """Seed a pipeline from both a target vector and pre-measured coefficients.

    The natural shape of the **synthetic-experiment path**: you
    generate (possibly noisy, possibly post-processed) coefficients
    yourself but still know the ground-truth ``vector`` they were meant
    to encode, so per-iteration ``error = ||vector - y||`` stays
    well-defined while the algorithm runs on the supplied coefficients
    (not on ``T* vector``).

    Concretely:

    - ``ctx.target`` is set to ``vector`` so
      :class:`~frameflow.pipeline.algorithms.FrameAlgorithmStep` keeps
      tracking ``error``.
    - The fixed RHS is built from ``coefficients`` (after the optional
      ``activation``), exactly as in
      :class:`CoefficientEntrypointStep`. ``vector`` is never analysed.

    Use :class:`VectorEntrypointStep` when you want the entrypoint to
    derive the coefficients from the target (the standard known-signal
    recipe); use this class when the coefficients are independent of
    the target (noise studies, model-mismatch experiments, replay from
    disk, …).

    Parameters
    ----------
    name:
        Trace key under which the seeding row is recorded.
    vector:
        Ground-truth signal of shape ``(n,)`` or ``(n, 1)``. Stored as
        ``ctx.target`` for error tracking; not used to compute ``rhs``.
    coefficients:
        Measurement coefficients of shape ``(m,)`` or ``(m, 1)``.
        Synthesised (after ``activation``) into the fixed RHS.
    activation:
        Optional post-processing applied to the raw coefficients before
        they are used as ``rhs_coefficients``.
    """

    name: str
    vector: npt.NDArray[Any]
    coefficients: npt.NDArray[Any]
    activation: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        target = as_column(np.asarray(self.vector))
        raw = as_column(np.asarray(self.coefficients))
        n = ctx.frame.vector_space_dim
        m = ctx.frame.number_of_frame_vectors
        if target.shape[0] != n:
            raise ValueError(
                f"VectorAndCoefficientEntrypointStep.vector has length {target.shape[0]}; "
                f"expected frame.vector_space_dim = {n}"
            )
        if raw.shape[0] != m:
            raise ValueError(
                f"VectorAndCoefficientEntrypointStep.coefficients has length {raw.shape[0]}; "
                f"expected frame.number_of_frame_vectors = {m}"
            )
        ctx.target = target
        coeffs, act_meta = _apply_activation(raw, self.activation)
        rhs = ctx.frame.synthesis(coeffs)
        ctx.extras["rhs_coefficients"] = coeffs
        ctx.extras["rhs"] = rhs
        self._record(ctx, raw=raw, coeffs=coeffs, rhs=rhs, activation_metadata=act_meta)
        return ctx
