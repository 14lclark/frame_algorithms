"""Factories that return ready-to-run lists of steps."""

from __future__ import annotations

from frameflow.pipeline.algorithms import FrameAlgorithmStep
from frameflow.pipeline.combinators import RepeatedStep
from frameflow.pipeline.entrypoints import EntrypointStep
from frameflow.pipeline.protocols import Step

__all__ = ["frame_algorithm_steps"]


def frame_algorithm_steps(
    entrypoint: EntrypointStep,
    num_iters: int,
    *,
    alpha: float | str | None = None,
    update_name: str = "frame_algorithm",
) -> list[Step]:
    """Build a steps list for the standard frame algorithm.

    Pairs a user-constructed ``entrypoint`` (see
    :class:`frameflow.pipeline.entrypoints.VectorEntrypointStep` and
    :class:`frameflow.pipeline.entrypoints.CoefficientEntrypointStep`)
    with ``num_iters`` repetitions of
    :class:`~frameflow.pipeline.algorithms.FrameAlgorithmStep`. The
    returned list can be spliced (e.g. ``steps[1:1] = [my_step]``)
    before passing to :func:`frameflow.pipeline.run`.

    Examples
    --------
    >>> import numpy as np
    >>> import frameflow as ff
    >>> from frameflow.pipeline import (
    ...     VectorEntrypointStep, frame_algorithm_steps, run,
    ... )
    >>> rng = np.random.default_rng(0)
    >>> frame = ff.RandomFrame(4, 9, rng=rng)
    >>> x = rng.standard_normal((4, 1))
    >>> entry = VectorEntrypointStep("entrypoint", vector=x)
    >>> steps = frame_algorithm_steps(entry, 5)
    >>> isinstance(steps[0], VectorEntrypointStep)
    True
    """
    return [
        entrypoint,
        RepeatedStep(FrameAlgorithmStep(update_name, alpha=alpha), num_iters),
    ]
