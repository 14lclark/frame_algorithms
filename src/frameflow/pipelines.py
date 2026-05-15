"""
Factories that return lists of ``Step`` objects for ``run_pipeline`` / ``frameflow.simple.run``.
"""

from __future__ import annotations

from frameflow.reconstruction_pipeline import (
    CoefficientTransform,
    PrecomputeRhsFromTargetStep,
    RepeatedStep,
    StandardFrameUpdateStep,
    Step,
)


def standard_frame_steps(
    num_iters: int,
    *,
    activation: CoefficientTransform | None = None,
    alpha: float | str | None = None,
    precompute_name: str = "precompute_rhs",
    update_name: str = "standard_frame",
) -> list[Step]:
    """
    Steps equivalent to :func:`frameflow.reconstruction_pipeline.standard_frame_pipeline`
    (precompute RHS from target, then ``num_iters`` standard-frame updates).

    The returned list can be spliced, e.g. ``steps[1:1] = [my_step]``, before passing
    to :func:`frameflow.simple.run`.
    """
    return [
        PrecomputeRhsFromTargetStep(precompute_name, activation=activation),
        RepeatedStep(StandardFrameUpdateStep(update_name, alpha=alpha), num_iters),
    ]
