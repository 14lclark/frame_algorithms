"""Two-phase reconstruction: short warm-up, then continue with a new step list."""

from __future__ import annotations

import numpy as np

from frameflow import RandomFrame, simple
from frameflow.pipelines import standard_frame_steps


def main() -> None:
    np.random.seed(0)
    dim, m = 7, 18
    frame = RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True)
    x = np.random.randn(dim, 1)
    x = x / np.linalg.norm(x)

    warm = simple.run(frame, x, standard_frame_steps(3))
    cont = simple.run(frame, x, standard_frame_steps(6), y0=warm["estimate"])
    print("error after warm:", float(np.linalg.norm(x - warm["estimate"])))
    print("error after continue:", float(np.linalg.norm(x - cont["estimate"])))


if __name__ == "__main__":
    main()
