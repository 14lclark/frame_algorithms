"""Reconstruction from frame coefficients alone (the coefficient-data path).

In a coefficient-data setting you do not know the underlying signal --
you only have its inner products against the frame vectors (the
analysis coefficients), possibly through a noisy / clipped / activated
acquisition stage.

This example shows the **coefficient-data path**: synthesise some
coefficients yourself (here, from a known ``x`` so we can sanity-check
the result), then hand them to :func:`ff.frame_algorithm_on_coefficients`
(or to the polymorphic :func:`ff.frame_algorithm`, which dispatches by
input length). The algorithm records ``residual_norm = ||rhs - S y||``
per iteration instead of the ``error`` diagnostic, which is what you
would inspect in production where no ground-truth signal exists.

Run from the repo root::

    python examples/06_coefficients_only.py
"""

from __future__ import annotations

import numpy as np

import frameflow as ff


def main() -> None:
    rng = np.random.default_rng(0)
    dim, m, iters = 8, 20, 15
    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)

    # Compute the measurement coefficients ourselves so we can verify the
    # reconstruction afterwards. In a real coefficient-data scenario these
    # come straight from a sensor / a previous experiment / disk.
    x_true = ff.random_unit_vector(dim, rng=rng)
    c = frame.analysis(x_true)

    # Two equivalent ways to seed the algorithm from coefficients:
    #   (a) explicit named function:
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=iters)
    #   (b) polymorphic dispatch (because c has length m = num_frame_vecs):
    same_out = ff.frame_algorithm(frame, c, num_iters=iters)
    assert np.allclose(out["estimate"], same_out["estimate"])

    assert out["target"] is None, "no ground-truth signal was supplied"
    residuals = np.array(
        [row["residual_norm"] for row in out["trace"]["frame_algorithm"]],
        dtype=np.float64,
    )
    print(f"residual_norm: start={residuals[0]:.3e}, end={residuals[-1]:.3e}")
    print(
        "final ||x_true - estimate|| (computed outside): "
        f"{float(np.linalg.norm(x_true - out['estimate'])):.3e}"
    )


if __name__ == "__main__":
    main()
