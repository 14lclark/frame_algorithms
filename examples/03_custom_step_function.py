"""Define a custom pipeline step with simple.function_step (no new class required)."""

from __future__ import annotations

import numpy as np

from frameflow import RandomFrame, simple
from frameflow.pipelines import standard_frame_steps
from frameflow.reconstruction_pipeline import ReconstructionContext


def dampen(ctx: ReconstructionContext) -> ReconstructionContext:
    ctx.estimate = 0.95 * ctx.estimate
    ctx.record("dampen", scale=0.95)
    return ctx


def main() -> None:
    np.random.seed(0)
    dim, m = 6, 16
    frame = RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True)
    x = np.random.randn(dim, 1)
    x = x / np.linalg.norm(x)

    steps = standard_frame_steps(5)
    steps.insert(1, simple.function_step("dampen", dampen))
    out = simple.run(frame, x, steps)
    print("steps in trace:", sorted(out["trace"].keys()))


if __name__ == "__main__":
    main()
