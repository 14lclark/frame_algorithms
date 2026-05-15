"""Frame algorithm with a coefficient nonlinearity (activation) via functools.partial."""

from __future__ import annotations

from functools import partial

import numpy as np

import frameflow as ff
from frameflow.activations import saturation


def main() -> None:
    rng = np.random.default_rng(0)
    dim, m, iters = 8, 24, 12
    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)
    x = ff.random_unit_vector(dim, rng=rng)
    act = partial(saturation, 0.25)
    out = ff.frame_algorithm(frame, x, num_iters=iters, activation=act)
    errs = ff.get_errors(out["trace"], step_name="frame_algorithm", key="error")
    print("last error:", float(errs[-1]))


if __name__ == "__main__":
    main()
