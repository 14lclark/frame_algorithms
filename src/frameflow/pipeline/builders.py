"""Factories that return ready-to-run lists of steps."""

from __future__ import annotations

from frameflow.pipeline.algorithms import FrameAlgorithmStep
from frameflow.pipeline.combinators import RepeatedStep
from frameflow.pipeline.protocols import CoefficientTransform, Step
from frameflow.pipeline.steps import PrecomputeRhsStep

__all__ = ["frame_algorithm_steps"]


def frame_algorithm_steps(
    num_iters: int,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
    precompute_name: str = "precompute_rhs",
    update_name: str = "frame_algorithm",
) -> list[Step]:
    """Steps that implement the standard frame algorithm.

    Equivalent to the precompute-RHS step followed by ``num_iters``
    :class:`FrameAlgorithmStep` updates. The returned list can be
    spliced (e.g. ``steps[1:1] = [my_step]``) before passing to
    :func:`frameflow.pipeline.run`.
    """
    return [
        PrecomputeRhsStep(precompute_name, activation=activation),
        RepeatedStep(FrameAlgorithmStep(update_name, alpha=alpha), num_iters),
    ]
