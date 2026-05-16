"""
Saturated measurements + frame algorithm.

We simulate a saturating sensor on the coefficient side: raw frame
coefficients ``c = T* x`` are passed through ``saturation(0.85, ·)`` and
the fixed right-hand side becomes ``rhs = T saturation(T* x)``. Every
subsequent step is the usual frame-algorithm update
``y ← y + α (rhs - S y)``, i.e. one Richardson iteration on the
symmetric positive-definite system ``S y = rhs`` with ``S = T T*``. The
entrypoint here is a
:class:`~frameflow.pipeline.VectorEntrypointStep` with
``activation=partial(saturation, 0.85)``; the easy facade
:func:`frameflow.frame_algorithm` builds this for you.

**Using :mod:`frameflow.activations` in a pipeline**

Those helpers expect extra parameters *before* the coefficient vector, e.g.
``saturation(saturation_value, vector)``. A ``CoefficientTransform`` must be
``(vector) -> (modified, dict)``. Wrap with :func:`functools.partial`::

    activation = functools.partial(saturation, 0.85)

Running this script writes two artifacts under ``examples/outputs/``:

- ``05_saturated_measurements_error.png`` — the high-level
  :func:`frameflow.plot_error_trace` figure (semilog y).
- ``05_saturated_measurements_recovery_stems.gif`` — the high-level
  :func:`frameflow.plot_recovery_stems` animation in coefficient space.

Both wrappers return the live backend object (a Matplotlib ``Figure``)
so you can keep customising before saving or showing. The longer
:mod:`frameflow.viz` form is shown commented-out below; see
``docs/visualization.md`` for the full plotting surface.
"""

from __future__ import annotations

import os
import sys
from functools import partial
from pathlib import Path

import matplotlib

if not os.environ.get("MPLBACKEND"):
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import frameflow as ff
from frameflow.activations import saturation


def main() -> None:
    rng = np.random.default_rng(5)
    dim, m, num_iters = 10, 64, 30
    saturation_level = 0.75

    frame = ff.RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True, rng=rng)

    x = rng.standard_normal((dim, 1))
    x = 1.1 * x / np.linalg.norm(x)

    activation = partial(saturation, saturation_level)
    out = ff.frame_algorithm(frame, x, num_iters=num_iters, activation=activation)

    errs = ff.get_errors(out["trace"])
    print("||x||:", float(np.linalg.norm(x)))
    print("saturation level:", saturation_level)
    print("final reconstruction error ||x - y||:", float(errs[-1]))

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    err_png = out_dir / "05_saturated_measurements_error.png"
    err_rendered = ff.plot_error_trace(out, str(err_png), log_y=True)
    err_rendered.figure.suptitle(f"Saturated measurements ({saturation_level}) + frame algorithm")
    err_rendered.save(err_png)
    print("wrote plot:", err_png.resolve())

    stem_gif = out_dir / "05_saturated_measurements_recovery_stems.gif"
    ff.plot_recovery_stems(
        out,
        str(stem_gif),
        stem_quantity="analysis_coefficients",
        show_rhs_stems=True,
        show_legend=False,
        animation_seconds=6.0,
        figsize=(9.0, 5.0),
        dpi=90,
        title="Saturated measurements + frame algorithm (coefficients)",
    )
    print("wrote stem animation:", stem_gif.resolve())

    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        print("no display: skipping plt.show() for the error figure (PNG already saved)")
    else:
        plt.show(block=True)
    plt.close(err_rendered.figure)


if __name__ == "__main__":
    main()
