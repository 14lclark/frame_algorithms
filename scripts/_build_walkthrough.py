"""
Generate ``docs/walkthrough.ipynb`` from a single Python source.

The notebook is a long-form, executable tour of the ``frameflow`` library.
Cells are defined as ``("markdown", text)`` or ``("code", text)`` tuples. The
order in this file is the order in the notebook; markdown / code lengths are
deliberately moderate so myst-nb's cached execution stays under
``nb_execution_timeout``.
"""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        r"""
# Walkthrough

A guided tour of ``frameflow``: from a first standard-frame reconstruction to
custom steps, activations, the mutation log, the visualization library, and
saving / loading. Each section is self-contained and runs end-to-end on a
small problem so the notebook stays under a few seconds total.

```{admonition} Running this notebook
:class: note

This notebook is executed on every docs build via ``myst-nb``. To run it
yourself, install the dev extras (``pip install "frameflow[dev]"`` or
``uv sync --group dev``) and open it in Jupyter or VS Code. Cells are
deliberately small so you can step through them; nothing depends on global
state from a previous run.
```

## What we'll cover

1. **Setup** — imports and a random frame.
2. **First reconstruction** — ``simple.standard_frame`` + the result dict.
3. **Inspecting the trace** — per-iteration payloads.
4. **Visualizing** — ``frameflow.viz`` end-to-end.
5. **Adding an activation** — saturated measurements, side-by-side comparison.
6. **Custom step** — splicing a one-shot warm start.
7. **Mutation log** — automatic field-level audit.
8. **Saving and loading** — ``save_run`` / ``load_run`` round-trip.

```{seealso}
The numbered scripts in the ``examples/`` directory of the repository cover
the same material in script form; this notebook adds narrative.
```
""",
    ),
    (
        "markdown",
        """
## 1 — Setup

We use a small problem (8-D signal, 24 frame vectors) so every step runs
quickly. The standard-frame iteration is small linear algebra; with
``autotrace_*`` enabled it still finishes in well under a second.
""",
    ),
    (
        "code",
        """
import os
os.environ["MPLBACKEND"] = "Agg"   # headless-safe; the docs build is headless

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

import frameflow
from frameflow import RandomFrame, simple, viz, save_run, load_run

np.random.seed(0)
print(f"frameflow version: {getattr(frameflow, '__version__', 'dev')}")
""",
    ),
    (
        "code",
        """
DIM, NUM_VECS, NUM_ITERS = 8, 24, 20

frame = RandomFrame(dimension=DIM, num_frame_vecs=NUM_VECS, is_unit=True)
print(f"frame: {DIM} -> {NUM_VECS} vectors,",
      f"frame bounds A={frame.A:.4f}, B={frame.B:.4f},",
      f"ratio B/A={frame.B/frame.A:.3f}")
print(f"alpha (default 2/(A+B)): {2.0 / (frame.A + frame.B):.4f}")

x = np.random.randn(DIM, 1)
x = x / np.linalg.norm(x)
print(f"target shape: {x.shape}, ||x|| = {float(np.linalg.norm(x)):.4f}")
""",
    ),
    (
        "markdown",
        """
A random frame's bounds concentrate around the identity for large
redundancy: with `m / n = 3`, `B / A` is typically `1.5–2.5` (yours will vary
with the seed). For Parseval frames `B / A = 1` and the standard-frame
algorithm converges in one iteration.
""",
    ),
    (
        "markdown",
        """
## 2 — First reconstruction

``simple.standard_frame`` runs the standard frame iteration end-to-end and
returns a ``SimpleRunResult`` dict. The arrays are plain ``ndarray`` (the
internal ``TracingNDArray`` wrapping is stripped on the way out).
""",
    ),
    (
        "code",
        """
out = simple.standard_frame(frame, x, num_iters=NUM_ITERS)

print("keys in out:", sorted(out))
print(f"final estimate shape: {out['estimate'].shape}")
print(f"final error: {float(np.linalg.norm(x - out['estimate'])):.3e}")
print(f"trace step names: {list(out['trace'].keys())}")
""",
    ),
    (
        "markdown",
        """
## 3 — Inspecting the trace

Each call to ``ctx.record(step_name, **payload)`` inside the iteration
appends a dict to ``out["trace"][step_name]``. For
``StandardFrameUpdateStep`` we get a rich row per iteration:
""",
    ),
    (
        "code",
        """
trace_rows = out["trace"]["standard_frame"]
print(f"{len(trace_rows)} trace rows")
print()
last = trace_rows[-1]
for key, val in last.items():
    if isinstance(val, np.ndarray):
        print(f"  {key:>22}: ndarray shape {val.shape}")
    else:
        print(f"  {key:>22}: {val!r}")
""",
    ),
    (
        "code",
        """
errors = np.array([row["error"] for row in trace_rows])
print(f"error curve:  {errors[0]:.4f}, {errors[1]:.4f}, ..., {errors[-1]:.3e}")
print(f"contraction:  {errors[-1] / errors[0]:.3e} over {len(errors)} iterations")

# Quick visual sanity check (this PNG is embedded in the cached output).
fig, ax = plt.subplots(figsize=(5, 3))
ax.semilogy(errors, marker="o", markersize=3)
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\\|x - y\\|$")
ax.set_title("Standard-frame convergence")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig
""",
    ),
    (
        "markdown",
        """
## 4 — Visualizing the run

``frameflow.viz`` builds a backend-agnostic ``FigureSpec`` and renders it to
your backend of choice. The fastest path is the
``recovery_stem`` *application*, which knows how to stitch a frameflow run
into a ready-made figure.
""",
    ),
    (
        "code",
        """
spec = viz.build_recovery_stem_figure_spec(
    out,
    viz.RecoveryStemFigureConfig(
        stem_quantity="signal",   # try "analysis_coefficients" too
        show_rhs_stems=True,
        show_error_panel=True,
        show_legend=True,
        title="Recovery (stem)",
    ),
    animation=viz.AnimationTiming(
        fps=8.0,
        first_snapshot_hold_seconds=0.4,
        body_animation_seconds=2.5,
    ),
)
print(f"num_snapshots: {spec.num_snapshots},",
      f"panels: {[p.name for p in spec.panels]}")
""",
    ),
    (
        "code",
        """
import tempfile
import pathlib

tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="frameflow_walkthrough_"))
gif_path = tmpdir / "walkthrough_recovery.gif"

rendered = viz.MatplotlibBackend().render(spec)
rendered.save(gif_path)

print(f"saved {gif_path.name}, size = {gif_path.stat().st_size / 1024:.1f} KiB")
display(Image(filename=str(gif_path)))
""",
    ),
    (
        "markdown",
        """
The rendered figure stays **live** after ``save()`` — you can keep
decorating it (titles, axes facecolors, post-hoc annotations) and save
again. ``set_snapshot(k)`` survives subsequent ``savefig`` calls because
the matplotlib backend builds its ``FuncAnimation`` lazily, only when
writing a video / GIF output.
""",
    ),
    (
        "code",
        """
rendered.set_snapshot(0)
rendered.figure.suptitle("Initial state (snapshot 0)")
png0 = tmpdir / "walkthrough_snapshot0.png"
rendered.save(png0)

rendered.set_snapshot(rendered.num_snapshots - 1)
rendered.figure.suptitle("Final state")
pngN = tmpdir / "walkthrough_snapshotN.png"
rendered.save(pngN)

print(f"saved {png0.name} ({png0.stat().st_size // 1024} KiB) and",
      f"{pngN.name} ({pngN.stat().st_size // 1024} KiB)")
""",
    ),
    (
        "markdown",
        """
## 5 — Adding an activation

Now we model a **saturating** sensor: every coefficient with magnitude above
0.45 is clipped. The activation is applied once, inside
``PrecomputeRhsFromTargetStep``, so the iteration itself stays linear in
``estimate``.
""",
    ),
    (
        "code",
        """
from functools import partial
from frameflow.activation_functions import saturation

sat_level = 0.45
activation = partial(saturation, sat_level)

out_sat = simple.standard_frame(frame, x, num_iters=NUM_ITERS, activation=activation)

raw = out_sat["trace"]["precompute_rhs"][0]["raw_coefficients"]
rhs_c = out_sat["extras"]["rhs_coefficients"]
mask = out_sat["trace"]["precompute_rhs"][0]["activation_metadata"]["saturated_indices"]
n_sat = int(np.sum(mask))
print(f"saturation level: ±{sat_level}")
print(f"{n_sat} of {raw.size} coefficients saturated")
print(f"largest |raw| coefficient: {float(np.max(np.abs(raw))):.4f}")
print(f"largest |clipped| coefficient: {float(np.max(np.abs(rhs_c))):.4f}")
""",
    ),
    (
        "code",
        """
fig, ax = plt.subplots(figsize=(5.5, 3))
err_lin = [row["error"] for row in out["trace"]["standard_frame"]]
err_sat = [row["error"] for row in out_sat["trace"]["standard_frame"]]
ax.semilogy(err_lin, "C0o-", markersize=3, label="linear measurements")
ax.semilogy(err_sat, "C3s-", markersize=3, label="saturated at ±0.45")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\\|x - y\\|$")
ax.set_title("Effect of saturation on standard-frame convergence")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig
""",
    ),
    (
        "markdown",
        """
The saturated reconstruction converges to a **biased** estimate (the bias
is the energy the activation took out of the measurements). Switching the
viz application to ``stem_quantity="analysis_coefficients"`` shows the
clipped values explicitly:
""",
    ),
    (
        "code",
        """
spec_an = viz.build_recovery_stem_figure_spec(
    out_sat,
    viz.RecoveryStemFigureConfig(
        stem_quantity="analysis_coefficients",
        show_rhs_stems=True,        # adds rhs_coefficients (post-activation) static stems
        show_error_panel=True,
        title="Saturated measurements (coefficient space)",
    ),
    animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=2.0),
)
gif_sat = tmpdir / "walkthrough_saturated.gif"
viz.MatplotlibBackend().render(spec_an).save(gif_sat)
display(Image(filename=str(gif_sat)))
""",
    ),
    (
        "markdown",
        """
## 6 — Custom step

Any callable with a ``name`` attribute and a ``(ctx) -> ctx`` signature is a
``Step``. Here we splice in a one-shot warm start that initialises the
estimate to ``½ S T* x`` (a crude midpoint) right after the precompute.
""",
    ),
    (
        "code",
        """
from frameflow.pipelines import standard_frame_steps

def warm_start(ctx):
    seed = 0.5 * ctx.frame.synthesis(ctx.extras["rhs_coefficients"])
    ctx.estimate = seed
    ctx.record("warm_start",
               estimate=seed.copy(),
               note="initialised to 0.5 * S(rhs_coefficients)")
    return ctx
warm_start.name = "warm_start"

steps = standard_frame_steps(num_iters=NUM_ITERS, alpha=None)
steps.insert(1, warm_start)
out_warm = simple.run(frame, x, steps)

print("step names in trace:", list(out_warm["trace"].keys()))
print(f"initial error after warm start:",
      f"{out_warm['trace']['standard_frame'][0]['error']:.3f}")
print(f"final error:",
      f"{out_warm['trace']['standard_frame'][-1]['error']:.3e}")
""",
    ),
    (
        "code",
        """
fig, ax = plt.subplots(figsize=(5.5, 3))
err_warm = [r["error"] for r in out_warm["trace"]["standard_frame"]]
ax.semilogy(err_lin, "C0o-", markersize=3, label="cold start (zero)")
ax.semilogy(err_warm, "C1s-", markersize=3, label="warm start (0.5 * rhs)")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\\|x - y\\|$")
ax.set_title("Effect of warm start on standard-frame convergence")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig
""",
    ),
    (
        "markdown",
        """
## 7 — Mutation log

``ReconstructionContext`` keeps an automatic **field-level audit** when
``autotrace_enabled`` (master switch) and ``autotrace_inplace`` (in-place
sub-switch) are on. The result dicts also surface a final ``mutation_log``,
which is just the entries gathered during the run.
""",
    ),
    (
        "code",
        """
ml = out["mutation_log"]
print(f"{len(ml)} mutation events recorded for the linear run")

kinds = [e.get("kind") for e in ml]
from collections import Counter
print("kinds:", dict(Counter(kinds)))

# Field-by-field histograms via the helper:
from frameflow.reconstruction_pipeline import ReconstructionContext

ctx = ReconstructionContext(
    frame=frame, target=out["target"], estimate=out["estimate"].copy(),
)
ctx.mutation_log.clear()
ctx.trace.clear()

# Touch a tracked field in three ways.
ctx.estimate[0, 0] = 1.0           # __setitem__   -> "inplace"
ctx.estimate += 0.01               # +=            -> "inplace"
ctx.estimate = np.zeros_like(ctx.estimate)   # whole-field assign -> "assign"

for row in ctx.mutation_log:
    print(f"  field={row['field']!r:>12s},",
          f"kind={row['kind']!r:>8s},",
          f"value[:3]={row['value'].ravel()[:3]}")
""",
    ),
    (
        "markdown",
        """
For large hot loops you can flip both switches off (or just
``autotrace_inplace=False`` to keep cheap setattr-level rows). See
{doc}`tracing-and-mutation-log` for the full cost model.
""",
    ),
    (
        "markdown",
        """
## 8 — Saving and loading

``save_run`` produces a ``.npz`` (arrays) and a ``.trace.json`` sidecar (the
trace + mutation log + any non-array extras). ``load_run`` rebuilds a
``LoadedRun`` dict with the same keys.
""",
    ),
    (
        "code",
        """
npz, json_path = save_run(str(tmpdir / "run"), out)
print(f"wrote {npz.name} ({npz.stat().st_size // 1024} KiB)")
print(f"wrote {json_path.name} ({json_path.stat().st_size // 1024} KiB)")

loaded = load_run(str(tmpdir / "run"))
print()
print("keys in LoadedRun:", sorted(loaded))
print(f"trace rows preserved: {len(loaded['trace']['standard_frame'])}")

assert np.allclose(loaded["estimate"], out["estimate"])
err_match = (
    loaded["trace"]["standard_frame"][-1]["error"]
    == out["trace"]["standard_frame"][-1]["error"]
)
print(f"errors match between save/load: {err_match}")
""",
    ),
    (
        "markdown",
        """
## Where to go from here

```{list-table}
:header-rows: 1

* - To learn more about...
  - Read...
* - frames, analysis/synthesis, frame bounds, the standard frame algorithm
  - {doc}`frames`
* - writing custom steps, the ``Sequential`` / ``RepeatedStep`` combinators
  - {doc}`pipeline-and-context`
* - all built-in activations and how to write your own
  - {doc}`activation-functions`
* - the precise semantics of ``trace`` and ``mutation_log``
  - {doc}`tracing-and-mutation-log`
* - the on-disk format for runs
  - {doc}`saving-and-loading`
* - the visualization library
  - {doc}`visualization`
```
""",
    ),
]


def main() -> None:
    nb_cells = []
    for idx, (kind, text) in enumerate(CELLS):
        text = text.strip("\n")
        cell_id = f"cell-{idx:02d}"
        if kind == "markdown":
            nb_cells.append(
                {
                    "cell_type": "markdown",
                    "id": cell_id,
                    "metadata": {},
                    "source": text.splitlines(keepends=True),
                }
            )
        elif kind == "code":
            nb_cells.append(
                {
                    "cell_type": "code",
                    "id": cell_id,
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": text.splitlines(keepends=True),
                }
            )
        else:
            raise ValueError(f"unknown cell kind: {kind}")

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path = Path("docs/walkthrough.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
