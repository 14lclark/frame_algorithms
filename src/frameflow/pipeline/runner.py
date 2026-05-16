"""Pipeline runner.

The runner records the **starting index** of the per-run slice of the
context's ``mutation_log`` so that ``ctx.pipeline_mutation_log()``
returns only the mutations introduced by the current run, not anything
the caller logged beforehand. Re-running on the same context updates
``pipeline_mutation_log_start`` to point at the new run's slice.

The runner also enforces that the first step is an
:class:`~frameflow.pipeline.entrypoints.EntrypointStep` instance: every
pipeline needs a seeding step that decides where the algorithm's RHS
comes from. Custom seeding strategies can subclass ``EntrypointStep``;
the two built-ins are ``VectorEntrypointStep`` (signal-space input)
and ``CoefficientEntrypointStep`` (measurement-space input).
"""

from __future__ import annotations

from frameflow.pipeline.context import ReconstructionContext
from frameflow.pipeline.entrypoints import EntrypointStep
from frameflow.pipeline.protocols import Step

__all__ = ["run"]


def run(ctx: ReconstructionContext, steps: list[Step]) -> ReconstructionContext:
    """Execute ``steps`` in order against ``ctx``.

    Sets ``ctx.pipeline_mutation_log_start`` to the current
    ``len(ctx.mutation_log)`` *before* running any step, so the per-run
    slice returned by ``ctx.pipeline_mutation_log()`` excludes anything
    the caller appended earlier.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    TypeError
        If the first step is not an
        :class:`~frameflow.pipeline.entrypoints.EntrypointStep`. The
        entrypoint is what gives the rest of the pipeline a non-empty
        ``ctx.extras["rhs"]`` to iterate against.
    """
    if not steps:
        raise ValueError("run() requires at least one step (an EntrypointStep)")
    if not isinstance(steps[0], EntrypointStep):
        raise TypeError(
            "the first step of a reconstruction pipeline must be an "
            "EntrypointStep instance (e.g. VectorEntrypointStep or "
            f"CoefficientEntrypointStep); got {type(steps[0]).__name__}"
        )
    ctx.pipeline_mutation_log_start = len(ctx.mutation_log)
    for step in steps:
        ctx = step(ctx)
    return ctx
