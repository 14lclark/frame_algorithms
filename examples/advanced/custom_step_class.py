"""Advanced: a parameterized step as a dataclass (full type hints + reuse)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import frameflow as ff
from frameflow.linalg import as_column
from frameflow.pipeline import (
    ReconstructionContext,
    Step,
    VectorEntrypointStep,
    frame_algorithm_steps,
    run,
)


@dataclass
class NormalizeEstimateStep:
    """Rescale the iterate to unit norm (example of a custom ``Step``)."""

    name: str

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        v = as_column(ctx.estimate)
        n = float(np.linalg.norm(v))
        if n > 0:
            ctx.estimate = v / n
        ctx.record(self.name, norm=n)
        return ctx


def main() -> None:
    rng = np.random.default_rng(0)
    dim, m = 5, 14
    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)
    x = ff.random_unit_vector(dim, rng=rng)

    steps: list[Step] = [
        *frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), 4),
        NormalizeEstimateStep("renorm"),
    ]
    ctx = ff.make_context(frame)
    run(ctx, steps)
    print("trace keys:", sorted(ctx.trace.keys()))


if __name__ == "__main__":
    main()
