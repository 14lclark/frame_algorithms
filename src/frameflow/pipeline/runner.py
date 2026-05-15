"""Pipeline runner.

The runner records the **starting index** of the per-run slice of the
context's ``mutation_log`` so that ``ctx.pipeline_mutation_log()``
returns only the mutations introduced by the current run, not anything
the caller logged beforehand. Re-running on the same context updates
``pipeline_mutation_log_start`` to point at the new run's slice.
"""

from __future__ import annotations

from frameflow.pipeline.context import ReconstructionContext
from frameflow.pipeline.protocols import Step

__all__ = ["run"]


def run(ctx: ReconstructionContext, steps: list[Step]) -> ReconstructionContext:
    """Execute ``steps`` in order against ``ctx``.

    Sets ``ctx.pipeline_mutation_log_start`` to the current
    ``len(ctx.mutation_log)`` *before* running any step, so the per-run
    slice returned by ``ctx.pipeline_mutation_log()`` excludes anything
    the caller appended earlier.
    """
    ctx.pipeline_mutation_log_start = len(ctx.mutation_log)
    for step in steps:
        ctx = step(ctx)
    return ctx
