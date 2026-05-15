"""
Saturated measurements + standard-frame reconstruction.

We simulate **saturated linear measurements** in analysis space: raw coefficients
``T* x`` are passed through ``saturation(0.85, ·)``, then ``rhs = S(saturation(T* x))``
is fixed for the iteration. Every subsequent step is the usual standard-frame
update ``y ← y + α (rhs - S T* y)`` (same as :func:`frameflow.pipelines.standard_frame_steps`).

**Using :mod:`frameflow.activation_functions` in a pipeline**

Those helpers expect extra parameters *before* the coefficient vector, e.g.
``saturation(saturation_value, vector)``. A ``CoefficientTransform`` must be
``(vector) -> (modified, dict)``. Wrap with :func:`functools.partial`::

    activation = functools.partial(saturation, 0.85)

Running this script writes two artifacts under ``examples/outputs/``:

- ``05_saturated_measurements_error.png`` — semilog **y**, reconstruction error
  vs iteration (written with plain matplotlib).
- ``05_saturated_measurements_recovery_stems.gif`` — stem plot of ``T* x`` (raw
  analysis coefficients), ``rhs_coefficients = S(activation(T* x))``, and the
  per-iteration ``T* y`` (analysis coefficients of the current estimate),
  alongside a growing ``||x - y||`` trace.

The animation uses :mod:`frameflow.viz`: build a backend-agnostic
:class:`~frameflow.viz.FigureSpec` with :func:`~frameflow.viz.build_recovery_stem_figure_spec`
(``stem_quantity="analysis_coefficients"``, ``show_rhs_stems=True``) and render it
with :class:`~frameflow.viz.MatplotlibBackend`. The returned
:class:`~frameflow.viz.MatplotlibRenderedFigure` exposes ``.figure`` and
``.axes_by_name`` so the figure stays live after ``.save()`` and can be
further decorated; swap in :class:`~frameflow.viz.BokehBackend` and call
``.save("….html")`` to get an interactive slider version of the same spec. See
``docs/visualization.md`` for the full plotting surface.

The script also calls :func:`matplotlib.pyplot.show` for the error figure when
your matplotlib backend supports it (e.g. local desktop with ``TkAgg`` /
``QtAgg``). On **Linux without** ``DISPLAY`` / ``WAYLAND_DISPLAY`` (typical
dev containers / CI), we set ``Agg`` automatically, **skip** ``plt.show()``,
and still write both files. Set ``MPLBACKEND=TkAgg`` (or ``Qt5Agg``) when you
have a display and want an interactive error-curve window.

Requirements: see "Coefficient activations" in ``docs/pipeline-and-context.md``.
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

from frameflow import RandomFrame, simple, viz
from frameflow.activation_functions import saturation
from frameflow.pipelines import standard_frame_steps


def main() -> None:
    np.random.seed(5)
    dim, m, num_iters = 10, 64, 30
    saturation_level = 0.75

    frame = RandomFrame(dimension=dim, num_frame_vecs=m, is_unit=True)

    # Ground truth inside the closed unit ball (||x|| <= 1)
    x = np.random.randn(dim, 1)
    x = 1.1 * x / np.linalg.norm(x)
    # assert float(np.linalg.norm(x)) <= 1.0 + 1e-12

    activation = partial(saturation, saturation_level)
    steps = standard_frame_steps(num_iters, activation=activation)
    out = simple.run(frame, x, steps)

    errs = simple.get_errors(out["trace"], step_name="standard_frame", key="error")
    print("||x||:", float(np.linalg.norm(x)))
    print("saturation level:", saturation_level)
    print("final reconstruction error ||x - y||:", float(errs[-1]))

    step_numbers = np.arange(1, len(errs) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(step_numbers, errs, "-o", markersize=4)
    ax.set_xlabel("Standard-frame iteration (step)")
    ax.set_ylabel(r"$\|x - y\|$ (reconstruction error)")
    ax.set_title("Saturated measurements (0.85) + standard frame")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "05_saturated_measurements_error.png"
    fig.savefig(out_path, dpi=150)
    print("wrote plot:", out_path.resolve())

    stem_gif = out_dir / "05_saturated_measurements_recovery_stems.gif"
    stem_config = viz.RecoveryStemFigureConfig(
        stem_quantity="analysis_coefficients",
        show_rhs_stems=True,
        show_legend=False,
        figsize=(9.0, 5.0),
        dpi=90,
        title="Saturated measurements + standard frame (coefficients)",
    )
    stem_spec = viz.build_recovery_stem_figure_spec(
        out,
        stem_config,
        animation=viz.AnimationTiming(
            fps=8.0,
            first_snapshot_hold_seconds=1.0,
            body_animation_seconds=6.0,
        ),
    )
    rendered = viz.MatplotlibBackend().render(stem_spec)
    rendered.save(stem_gif)
    print("wrote stem animation:", stem_gif.resolve())

    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        print("no display: skipping plt.show() for the error figure (PNG already saved)")
    else:
        plt.show(block=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
