"""Define a custom pipeline step via function_step (no new class required)."""

from __future__ import annotations

import numpy as np

import frameflow as ff
from frameflow.pipeline import (
    ReconstructionContext,
    VectorEntrypointStep,
    frame_algorithm_steps,
    function_step,
)


def dampen(ctx: ReconstructionContext) -> ReconstructionContext:
    ctx.estimate = 0.95 * ctx.estimate
    ctx.record("dampen", scale=0.95)
    return ctx


def main() -> None:
    rng = np.random.default_rng(0)
    dim, m = 6, 16
    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)
    x = ff.random_unit_vector(dim, rng=rng)

    steps = frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), 5)
    steps.insert(1, function_step("dampen", dampen))
    out = ff.reconstruct(frame, steps)
    print("steps in trace:", sorted(out["trace"].keys()))


if __name__ == "__main__":
    main()
