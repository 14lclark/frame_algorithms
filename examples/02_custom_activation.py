"""Standard-frame iteration with a coefficient nonlinearity (activation) via functools.partial."""

from __future__ import annotations

from functools import partial

import numpy as np

from frameflow import RandomFrame, simple
from frameflow.activation_functions import saturation


def main() -> None:
    np.random.seed(0)
    dim, m, iters = 8, 24, 12
    frame = RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True)
    x = np.random.randn(dim, 1)
    x = x / np.linalg.norm(x)
    act = partial(saturation, 0.25)
    out = simple.standard_frame(frame, x, num_iters=iters, activation=act)
    errs = simple.get_errors(out["trace"], step_name="standard_frame", key="error")
    print("last error:", float(errs[-1]))


if __name__ == "__main__":
    main()
