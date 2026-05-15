"""Minimal frame-algorithm reconstruction (column vectors, shape (n, 1))."""

from __future__ import annotations

import numpy as np

import frameflow as ff


def main() -> None:
    rng = np.random.default_rng(0)
    dim, m, iters = 8, 20, 15
    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)
    x = ff.random_unit_vector(dim, rng=rng)
    out = ff.frame_algorithm(frame, x, num_iters=iters)
    err = float(np.linalg.norm(x - out["estimate"]))
    print("final error:", err)


if __name__ == "__main__":
    main()
