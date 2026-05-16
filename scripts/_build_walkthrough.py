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

A guided tour of ``frameflow``: from a first frame-algorithm reconstruction
to frame metrics, the canonical dual, custom steps, activations, the
mutation log, visualization, and saving / loading. Each section is
self-contained and runs end-to-end on a small problem so the notebook stays
under a few seconds total.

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
2. **First reconstruction** — ``ff.frame_algorithm`` + the result dict.
3. **Inspecting the trace** — per-iteration payloads.
4. **Coefficients-as-input** — the coefficient-data path.
5. **Frame metrics** — coherence, spark, the Welch bound, and the cache.
6. **The canonical dual** — exact reconstruction + the involution invariant.
7. **Visualizing** — high-level wrappers and `viz` deep dive.
8. **Adding an activation** — saturated measurements, side-by-side comparison.
9. **Facade vs pipeline** — the easy facade *is* a three-line composition.
10. **Custom step** — splicing a one-shot warm start.
11. **Mutation log** — automatic field-level audit, scoped to one run.
12. **Saving and loading** — ``save_run`` / ``load_run`` round-trip.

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
quickly. The frame algorithm is small linear algebra; with ``autotrace_*``
enabled it still finishes in well under a second.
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
import frameflow as ff
from frameflow import viz, save_run, load_run

rng = np.random.default_rng(0)
print(f"frameflow version: {getattr(frameflow, '__version__', 'dev')}")
""",
    ),
    (
        "code",
        """
DIM, NUM_VECS, NUM_ITERS = 8, 24, 20

frame = ff.RandomFrame(dimension=DIM, num_frame_vecs=NUM_VECS, is_unit=True, rng=rng)
print(f"frame: {DIM} -> {NUM_VECS} vectors,",
      f"frame bounds A={frame.A:.4f}, B={frame.B:.4f},",
      f"ratio B/A={frame.B/frame.A:.3f}")
print(f"alpha (default 2/(A+B)): {2.0 / (frame.A + frame.B):.4f}")

x = ff.random_unit_vector(DIM, rng=rng)
print(f"target shape: {x.shape}, ||x|| = {float(np.linalg.norm(x)):.4f}")
""",
    ),
    (
        "markdown",
        """
For a Gaussian random frame the singular values of $T/\\sqrt{n}$
concentrate near the Marchenko–Pastur edges
$1 \\pm \\sqrt{n/m}$ (with appropriate scaling for the unit-norm
rescaling we apply here), so $B/A$ shrinks toward $1$ as the redundancy
$m/n$ grows; the exact ratio for any one draw is seed-dependent.
A Parseval frame has $A = B = 1$ and the frame algorithm with $\\alpha = 1$
converges in a single step.
""",
    ),
    (
        "markdown",
        """
## 2 — First reconstruction

``ff.frame_algorithm`` runs the standard frame algorithm end-to-end and
returns a ``RunResult`` dict. The arrays are plain ``ndarray`` (the
internal ``TracingNDArray`` wrapping is stripped on the way out).
""",
    ),
    (
        "code",
        """
out = ff.frame_algorithm(frame, x, num_iters=NUM_ITERS)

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
appends a dict to ``out["trace"][step_name]``. For ``FrameAlgorithmStep``
we get a rich row per iteration:
""",
    ),
    (
        "code",
        """
trace_rows = out["trace"]["frame_algorithm"]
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
""",
    ),
    (
        "markdown",
        """
## 4 — Coefficients as input (the coefficient-data path)

In a real reconstruction problem the signal $x$ is unknown and only its
measurements (the frame coefficients $c$, possibly after a nonlinear
acquisition stage) are available. The polymorphic
``ff.frame_algorithm`` dispatches on the length of its input array:
length-$n$ input is treated as a signal-space vector and routed
through the known-signal path; length-$m$ input is treated as
coefficients and routed through the coefficient-data path.
``ff.frame_algorithm_on_vector`` and
``ff.frame_algorithm_on_coefficients`` are the explicit named variants
when the dispatch is ambiguous (square frames) or when you simply want
to read the call site at a glance.

Internally each entrypoint becomes the first step of the pipeline
(``VectorEntrypointStep`` or ``CoefficientEntrypointStep``). The
coefficient-data path leaves ``ctx.target`` as ``None`` and ``error``
as ``NaN``; every iteration records
``residual_norm = ||rhs - S y||`` — the algorithm-side convergence
diagnostic, defined whether or not the ground truth is known.
""",
    ),
    (
        "code",
        """
# Compute coefficients ourselves so we can sanity-check the result.
c = frame.analysis(x)
# c has length m, so polymorphic dispatch routes to the coefficient path
# (equivalent to ff.frame_algorithm_on_coefficients(frame, c, num_iters=NUM_ITERS)).
out_meas = ff.frame_algorithm(frame, c, num_iters=NUM_ITERS)

assert out_meas["target"] is None
residuals = np.array(
    [row["residual_norm"] for row in out_meas["trace"]["frame_algorithm"]]
)
print(f"residual_norm: start={residuals[0]:.3e}, end={residuals[-1]:.3e}")
print(f"||x - estimate|| (we compute this outside the algorithm): "
      f"{float(np.linalg.norm(x - out_meas['estimate'])):.3e}")
""",
    ),
    (
        "markdown",
        """
There's a third built-in entrypoint for **synthetic experiments**: pass
both a known target and pre-computed (possibly perturbed) coefficients.
The algorithm iterates on the supplied coefficients but ``ctx.target``
is set, so ``error = ||x - y||`` stays well-defined. Useful for noise
studies and model-mismatch experiments.
""",
    ),
    (
        "code",
        """
c_noisy = c + 0.01 * rng.standard_normal(c.shape)
out_synth = ff.frame_algorithm_on_vector_and_coefficients(
    frame, x, c_noisy, num_iters=NUM_ITERS,
)
errs = [row["error"] for row in out_synth["trace"]["frame_algorithm"]]
print(f"error: start={errs[0]:.3e}, end={errs[-1]:.3e}")
print(f"||x - estimate|| (direct): "
      f"{float(np.linalg.norm(x - out_synth['estimate'])):.3e}")
""",
    ),
    (
        "markdown",
        """
## 5 — Frame metrics

Every frame ships a suite of metrics — both operators
(``frame_operator``, ``gram_matrix``) and scalars (``A``, ``B``,
``welch_bound``, ``coherence``, ``spark``, ``rank``). All are accessible via
dot-notation and cached on the frame after first access.

```{seealso}
The full caching contract — eager vs lazy, ``recompute=True``, custom
metrics — lives in {doc}`frame-metrics`.
```
""",
    ),
    (
        "code",
        """
print(f"frame.frame_operator: {frame.frame_operator.shape} (eagerly cached)")
print(f"frame.A = {frame.A:.4f}")
print(f"frame.B = {frame.B:.4f}")
print(f"frame.welch_bound = {frame.welch_bound:.4f}")
print(f"frame.coherence = {frame.coherence:.4f}")
print(f"frame.rank = {frame.rank}")
# `spark` is potentially expensive, so it's a *method*; this skips a search.
print(f"frame.spark(max_subset_size=2) = {frame.spark(max_subset_size=2)!r}")
""",
    ),
    (
        "markdown",
        """
## 6 — The canonical dual

The canonical dual frame $\\widetilde{F} = \\{S^{-1} f_i\\}$ provides
the closed-form reconstruction
$x = \\sum_i \\langle x, f_i \\rangle\\, \\widetilde{f_i}$, i.e.
$x = \\widetilde{T}\\,(T^* x)$. Because the construction is
involutive, ``frameflow`` caches it bidirectionally:
``canonical_dual(canonical_dual(F)) is F`` returns the *same* Python
object.
""",
    ),
    (
        "code",
        """
G = ff.canonical_dual(frame)
print(f"dual frame: {G.frame_vectors.shape} (same shape as the source)")

x_again = G.synthesis(frame.analysis(x))
print(f"||x - G @ T* x|| = {float(np.linalg.norm(x - x_again)):.3e}")

print(f"canonical_dual(canonical_dual(frame)) is frame? "
      f"{ff.canonical_dual(G) is frame}")
""",
    ),
    (
        "markdown",
        """
## 7 — Visualizing the run

For the common cases — animated stems, an error curve, a single-snapshot
coefficient stem — the facade ships **thin wrappers** that build a
``viz.FigureSpec`` for you and return the live backend handle. The
underlying pipeline is the same backend-agnostic ``viz`` machinery
documented in {doc}`visualization`.
""",
    ),
    (
        "code",
        """
import tempfile
import pathlib

tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="frameflow_walkthrough_"))
gif_path = tmpdir / "walkthrough_recovery.gif"

rendered = ff.plot_recovery_stems(
    out, str(gif_path),
    stem_quantity="signal",
    show_rhs_stems=True,
    animation_seconds=2.5,
)

print(f"saved {gif_path.name}, size = {gif_path.stat().st_size / 1024:.1f} KiB")
print(f"the wrapper returned a {type(rendered).__name__}; figure stays live")
display(Image(filename=str(gif_path)))
""",
    ),
    (
        "code",
        """
# Drop down to the explicit viz pipeline when you need full control:
spec = viz.build_recovery_stem_figure_spec(
    out,
    viz.RecoveryStemFigureConfig(
        stem_quantity="analysis_coefficients",
        show_rhs_stems=True,
        show_error_panel=True,
        title="Recovery (coefficients)",
    ),
    animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=2.0),
)
gif_coeffs = tmpdir / "walkthrough_coefficients.gif"
viz.MatplotlibBackend().render(spec).save(gif_coeffs)
display(Image(filename=str(gif_coeffs)))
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
        "markdown",
        """
## 8 — Adding an activation

Now we model a **saturating** sensor: every coefficient with magnitude above
0.45 is clipped. The activation is applied once, inside the
``VectorEntrypointStep``, so the iteration itself stays affine in
``estimate`` (the same Richardson recursion as before, just with a
different fixed right-hand side).
""",
    ),
    (
        "code",
        """
from functools import partial
from frameflow.activations import saturation

sat_level = 0.45
activation = partial(saturation, sat_level)

out_sat = ff.frame_algorithm(frame, x, num_iters=NUM_ITERS, activation=activation)

raw = out_sat["trace"]["entrypoint"][0]["raw_coefficients"]
rhs_c = out_sat["extras"]["rhs_coefficients"]
mask = out_sat["trace"]["entrypoint"][0]["activation_metadata"]["saturated_indices"]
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
err_lin = [row["error"] for row in out["trace"]["frame_algorithm"]]
err_sat = [row["error"] for row in out_sat["trace"]["frame_algorithm"]]
ax.semilogy(err_lin, "C0o-", markersize=3, label="linear measurements")
ax.semilogy(err_sat, "C3s-", markersize=3, label="saturated at ±0.45")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\\|x - y\\|$")
ax.set_title("Effect of saturation on frame-algorithm convergence")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig
""",
    ),
    (
        "markdown",
        """
## 9 — Facade vs explicit pipeline

``ff.frame_algorithm`` is a three-line composition over the explicit
pipeline. The block below is **equivalent** — running it produces an
identical context, trace, and final estimate.
""",
    ),
    (
        "code",
        """
from frameflow import make_context
from frameflow.pipeline import VectorEntrypointStep, frame_algorithm_steps, run

# Every pipeline starts with an EntrypointStep; the runner enforces this.
entrypoint = VectorEntrypointStep("entrypoint", vector=x)
steps = frame_algorithm_steps(entrypoint, num_iters=NUM_ITERS)
ctx = make_context(frame)
run(ctx, steps)

facade = ff.frame_algorithm(frame, x, num_iters=NUM_ITERS)
print(
    "facade vs explicit pipeline:",
    np.allclose(facade["estimate"], ctx.estimate),
)
""",
    ),
    (
        "markdown",
        """
## 10 — Custom step

Any callable with a ``name`` attribute and a ``(ctx) -> ctx`` signature
is a ``Step``. Here we splice in a one-shot warm start that initialises
the estimate to $\\tfrac{1}{2}\\,\\mathrm{rhs} = \\tfrac{1}{2}\\,T c$
(a crude midpoint between zero and the pseudoinverse solution) right
after the entrypoint.
""",
    ),
    (
        "code",
        """
from frameflow.pipeline import VectorEntrypointStep, frame_algorithm_steps

def warm_start(ctx):
    # 0.5 * T(rhs_coefficients) = 0.5 * rhs, the half-way point between
    # zero and the (un-iterated) synthesis of the activated coefficients.
    seed = 0.5 * ctx.frame.synthesis(ctx.extras["rhs_coefficients"])
    ctx.estimate = seed
    ctx.record("warm_start",
               estimate=seed.copy(),
               note="initialised to 0.5 * T(rhs_coefficients) = 0.5 * rhs")
    return ctx
warm_start.name = "warm_start"

entrypoint = VectorEntrypointStep("entrypoint", vector=x)
steps = frame_algorithm_steps(entrypoint, num_iters=NUM_ITERS, alpha=None)
steps.insert(1, warm_start)
out_warm = ff.reconstruct(frame, steps)

print("step names in trace:", list(out_warm["trace"].keys()))
print(f"initial error after warm start:",
      f"{out_warm['trace']['frame_algorithm'][0]['error']:.3f}")
print(f"final error:",
      f"{out_warm['trace']['frame_algorithm'][-1]['error']:.3e}")
""",
    ),
    (
        "code",
        """
fig, ax = plt.subplots(figsize=(5.5, 3))
err_warm = [r["error"] for r in out_warm["trace"]["frame_algorithm"]]
ax.semilogy(err_lin, "C0o-", markersize=3, label="cold start (zero)")
ax.semilogy(err_warm, "C1s-", markersize=3, label="warm start (0.5 * rhs)")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\\|x - y\\|$")
ax.set_title("Effect of warm start on frame-algorithm convergence")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig
""",
    ),
    (
        "markdown",
        """
## 11 — Mutation log

``ReconstructionContext`` keeps an automatic **field-level audit** when
``autotrace_enabled`` (master switch) and ``autotrace_inplace`` (in-place
sub-switch) are on. The result dicts surface the slice of the log produced
*during the run*; the full log lives on the context.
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

# Field-by-field demo via a fresh context:
from frameflow.pipeline import ReconstructionContext

ctx = ReconstructionContext(
    frame=frame, target=out["target"], estimate=out["estimate"].copy(),
)
ctx.mutation_log.clear()
ctx.trace.clear()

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
{doc}`tracing-and-mutation-log` for the full cost model, including the
per-run ``pipeline_mutation_log()`` scope helper.
""",
    ),
    (
        "markdown",
        """
## 12 — Saving and loading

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
print(f"trace rows preserved: {len(loaded['trace']['frame_algorithm'])}")

assert np.allclose(loaded["estimate"], out["estimate"])
err_match = (
    loaded["trace"]["frame_algorithm"][-1]["error"]
    == out["trace"]["frame_algorithm"][-1]["error"]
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
* - frames, analysis/synthesis, frame bounds, the frame algorithm
  - {doc}`frames`
* - coherence, spark, the Welch bound, and the cache
  - {doc}`frame-metrics`
* - the canonical dual and other derived frames
  - {doc}`dual-frames-and-derived`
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
* - what's coming next
  - {doc}`future-work`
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
