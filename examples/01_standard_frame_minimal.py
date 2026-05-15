"""Minimal standard-frame reconstruction (column vectors, shape (n, 1))."""

from __future__ import annotations

import numpy as np

from frameflow import RandomFrame, simple


def main() -> None:
    np.random.seed(0)
    dim, m, iters = 8, 20, 15
    frame = RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True)
    x = np.random.randn(dim, 1)
    x = x / np.linalg.norm(x)
    out = simple.standard_frame(frame, x, num_iters=iters)
    err = float(np.linalg.norm(x - out["estimate"]))
    print("final error:", err)


if __name__ == "__main__":
    main()
