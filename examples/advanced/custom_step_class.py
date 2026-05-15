"""Advanced: a parameterized step as a dataclass (full type hints + reuse)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from frameflow import RandomFrame
from frameflow.pipelines import standard_frame_steps
from frameflow.reconstruction_pipeline import (
    ReconstructionContext,
    Step,
    as_column,
    run_pipeline,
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
    np.random.seed(0)
    dim, m = 5, 14
    frame = RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True)
    x = np.random.randn(dim, 1)
    x = x / np.linalg.norm(x)

    steps: list[Step] = [*standard_frame_steps(4), NormalizeEstimateStep("renorm")]
    y0 = np.zeros_like(x)
    ctx = ReconstructionContext(frame=frame, target=x, estimate=y0)
    run_pipeline(ctx, steps)
    print("trace keys:", sorted(ctx.trace.keys()))


if __name__ == "__main__":
    main()
