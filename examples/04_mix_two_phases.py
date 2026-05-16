"""Two-phase reconstruction: short warm-up, then continue with a new step list."""

from __future__ import annotations

import numpy as np

import frameflow as ff
from frameflow.pipeline import VectorEntrypointStep, frame_algorithm_steps


def main() -> None:
    rng = np.random.default_rng(0)
    dim, m = 7, 18
    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)
    x = ff.random_unit_vector(dim, rng=rng)

    entry = VectorEntrypointStep("entrypoint", vector=x)
    warm = ff.reconstruct(frame, frame_algorithm_steps(entry, 3))
    cont = ff.reconstruct(frame, frame_algorithm_steps(entry, 6), y0=warm["estimate"])
    print("error after warm:", float(np.linalg.norm(x - warm["estimate"])))
    print("error after continue:", float(np.linalg.norm(x - cont["estimate"])))


if __name__ == "__main__":
    main()
