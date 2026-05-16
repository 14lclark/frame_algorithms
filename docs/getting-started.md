# Getting started

This page takes you from a fresh checkout (or `pip install`) to a
working frame-algorithm reconstruction with a saved animation in well
under five minutes. Readers already familiar with finite frames can
skim straight to the [60-second example](#a-60-second-example) and
follow the cross-references for the rest.

```{contents}
:local:
:depth: 2
```

## Install

`frameflow` is a pure-Python package. The only runtime requirement is **NumPy**;
visualization and saving are optional layers on top.

::::{tab-set}

:::{tab-item} pip
```bash
pip install frameflow                  # runtime only (NumPy)
pip install "frameflow[viz]"           # adds Bokeh for the interactive backend
pip install "frameflow[dev]"           # ruff, mypy, pytest, matplotlib, …
pip install "frameflow[dev,viz,docs]"  # everything (including this docs site)
```
:::

:::{tab-item} uv
```bash
uv sync --group dev                          # default contributor stack
uv sync --group dev --extra viz              # + Bokeh
uv sync --group dev --extra viz --extra docs # + this docs site
```
:::

:::{tab-item} editable from a checkout
```bash
git clone <repo>
cd frameflow
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```
:::

::::

Matplotlib comes in via the `dev` extra. If you only `pip install frameflow`,
the `frameflow.viz` backends will refuse to render until you install one of
them:

```python
>>> import frameflow.viz as viz
>>> viz.MatplotlibBackend()    # ImportError if matplotlib is missing
```

## A 60-second example

```{code-block} python
:caption: Reconstruct an 8-dimensional signal from a 24-vector random frame.
:emphasize-lines: 6, 8

import numpy as np
import frameflow as ff

rng = np.random.default_rng(0)

frame = ff.RandomFrame(dimension=8, num_frame_vecs=24, is_unit=True, rng=rng)

x = ff.random_unit_vector(8, rng=rng)

out = ff.frame_algorithm(frame, x, num_iters=20)

err = np.linalg.norm(x - out["estimate"])
print(f"final error: {err:.3e}")
print(f"trace rows : {len(out['trace']['frame_algorithm'])}")
print(f"keys in out: {sorted(out)}")
```

What just happened:

- {class}`~frameflow.frame.RandomFrame` built a frame of 24 unit-norm
  Gaussian vectors in $\mathbb{R}^8$ — a redundant frame, with
  redundancy $m/n = 3$.
- {func}`frameflow.reconstruct.frame_algorithm` is the easy facade for
  the **standard frame algorithm**: precompute the right-hand side
  $\mathrm{rhs} = T (T^* x) = S x$ once, then run 20 Richardson updates
  $y \leftarrow y + \alpha\,(\mathrm{rhs} - S y)$ on the symmetric
  positive-definite system $S y = \mathrm{rhs}$. The same iteration is
  called the **Landweber iteration** in the inverse-problems literature.
- `out` is a {class}`~frameflow.reconstruct.RunResult` `TypedDict`:

  | key | type | meaning |
  |-----|------|---------|
  | `target` | `(8, 1)` ndarray or `None` | the input `x` as a column vector, or `None` in the coefficient-data path |
  | `estimate` | `(8, 1)` ndarray | final iterate |
  | `trace` | `dict[str, list[dict]]` | one list per step name |
  | `extras` | `dict[str, Any]` | `rhs`, `rhs_coefficients`, optional `last_synthesis`, … |
  | `mutation_log` | `list[dict]` | field-level audit; see {doc}`tracing-and-mutation-log` |

## Two input paths: signal vs. coefficients

In a known-signal setting (for example, simulation or testing) you know
the signal $x$ and let the library compute its frame coefficients
$c = T^* x$ for you. In a coefficient-data setting, you provide the
measured coefficients — typically $c = T^* x$ as received from a sensor,
possibly after a nonlinear acquisition stage. Both paths run through the
same Richardson iteration; they differ only in the **entrypoint step**
that builds the fixed right-hand side $\mathrm{rhs} = T c$.

`ff.frame_algorithm` dispatches between them automatically based on the
length of the input array:

```python
out_vec  = ff.frame_algorithm(frame, x, num_iters=20)   # length n -> known-signal path
out_meas = ff.frame_algorithm(frame, c, num_iters=20)   # length m -> coefficient-data path
```

For a square frame ($n = m$, i.e. a Riesz basis) the dispatch is
ambiguous — call the explicit named function instead:

```python
out = ff.frame_algorithm_on_vector(frame, x, num_iters=20)
out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=20)
```

A third built-in covers the **synthetic-experiment** shape, where
you generate (possibly perturbed) coefficients yourself but still know
the ground-truth signal they were meant to encode:

```python
c = frame.analysis(x) + 0.01 * rng.standard_normal((m, 1))   # noisy measurements
out = ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, num_iters=20)
```

The algorithm iterates on the supplied `c` (exactly as in the
coefficient-data path), but `error = ||x - y||` is recorded per iteration
because the entrypoint also stores `x` as `ctx.target`.

Per-iteration metrics live on the trace either way. With a target,
every row carries `error = ||x - y||`; without one, `error` is `NaN`
and the algorithm-side `residual_norm = ||rhs - S y||` is the natural
convergence diagnostic (it does not depend on knowing the true signal):

```python
residuals = [row["residual_norm"] for row in out_meas["trace"]["frame_algorithm"]]
```

## Looking behind the curtain

`frame_algorithm_on_vector` is a thin facade over the explicit pipeline:

```python
from frameflow import make_context
from frameflow.pipeline import (
    VectorEntrypointStep, frame_algorithm_steps, run,
)

entrypoint = VectorEntrypointStep("entrypoint", vector=x)
steps = frame_algorithm_steps(entrypoint, num_iters=20)
ctx = make_context(frame)
run(ctx, steps)

# ctx.estimate, ctx.trace, ctx.extras, ctx.mutation_log all live here.
```

The runner enforces that the first step of every pipeline is an
{class}`~frameflow.pipeline.entrypoints.EntrypointStep`: this is what
populates `ctx.extras["rhs"]` and (optionally) `ctx.target`. Anything
you can do with `frame_algorithm` you can also do this way, with the
added flexibility to splice extra steps in, re-run on a single context,
swap the algorithm step out, or inspect `ctx` mid-run.

## Looking at the trace

Every iteration leaves a row in `out["trace"]["frame_algorithm"]`:

```python
errors = [row["error"] for row in out["trace"]["frame_algorithm"]]
# [0.99, 0.41, 0.18, 0.08, …]

last = out["trace"]["frame_algorithm"][-1]
last["estimate_before"]       # iterate at the start of this step
last["analysis_coefficients"] # T* y for the current y
last["residual"]              # rhs - S y, where S = T T*
last["alpha"]                 # step size (2 / (A+B) by default)
last["error"]                 # ||target - estimate|| after the step (NaN if no target)
last["residual_norm"]         # ||rhs - S y|| after the step (always recorded)
```

The trace is the single source of truth for plotting, debugging, and
serialization. The {doc}`pipeline-and-context` chapter walks every key on
every built-in step.

## Plot it

The easiest path is the high-level wrappers on the `frameflow` facade. Each
wrapper composes a `viz.FigureSpec` and renders it; the returned object is
the live backend handle so you can keep customising before saving:

```python
import frameflow as ff

fig = ff.plot_recovery_stems(
    out, "recovery.gif",
    stem_quantity="signal",         # or "analysis_coefficients"
    show_rhs_stems=True,
    animation_seconds=4.0,
)
ff.plot_error_trace(out, "error.png", log_y=True)
ff.plot_coefficients(out, "coeffs.png", snapshot_index=-1)
```

For full control — multiple panels, custom glyphs, alternative backends — drop
down to the explicit `viz` pipeline:

```python
from frameflow import viz

spec = viz.build_recovery_stem_figure_spec(
    out,
    viz.RecoveryStemFigureConfig(
        stem_quantity="signal",
        show_rhs_stems=True,
        show_error_panel=True,
        title="Recovery (stem)",
    ),
    animation=viz.AnimationTiming(
        fps=8.0,
        first_snapshot_hold_seconds=0.5,
        body_animation_seconds=4.0,
    ),
)
viz.MatplotlibBackend().render(spec).save("recovery.gif")
viz.BokehBackend().render(spec).save("recovery.html")
```

For everything you can put in a `FigureSpec`, see {doc}`visualization`.

## MATLAB ↔ Python cheat sheet

If you're coming from MATLAB, four conventions account for almost all the
boilerplate:

```{list-table}
:header-rows: 1

* - MATLAB
  - Python (NumPy)
  - Notes
* - `zeros(n, 1)`
  - `np.zeros((n, 1))`
  - **column vectors are 2-D** in numpy; frameflow always uses `(n, 1)`
* - `A * x`
  - `A @ x`
  - `*` is elementwise in numpy
* - `A'`
  - `A.conj().T`
  - conjugate transpose (use `.T` for real-only transpose)
* - `norm(x)`
  - `np.linalg.norm(x)`
  - the {mod}`numpy.linalg` module is your friend
* - `a & b` (logical)
  - `(a > 0) & (b > 0)`
  - parentheses required around comparisons before `&`
* - `randn(n, 1)`
  - `rng.standard_normal((n, 1))`
  - construct an `rng = np.random.default_rng(seed)` for reproducibility
```

`frameflow` accepts both `(n,)` and `(n, 1)` shapes for inputs — internally
they're reshaped via {func}`frameflow.linalg.as_column` — but trace payloads
and the returned `estimate` always come back as column vectors.

## Splice your own step

The simplest way is to start from
{func}`frameflow.pipeline.frame_algorithm_steps`, splice in a step that does
something interesting, and pass the list to
{func}`frameflow.reconstruct.reconstruct`:

```python
import frameflow as ff
from frameflow.pipeline import frame_algorithm_steps, function_step

def warm_start(ctx):
    ctx.estimate = ctx.frame.synthesis(ctx.extras["rhs_coefficients"])
    ctx.record("warm_start", estimate=ctx.estimate.copy())
    return ctx

steps = frame_algorithm_steps(num_iters=20)
steps.insert(1, function_step("warm_start", warm_start))
out = ff.reconstruct(frame, x, steps)
```

Any callable with a `name` attribute and a `(ctx) -> ctx` signature is a
{class}`~frameflow.pipeline.protocols.Step`. The {doc}`pipeline-and-context`
chapter has more, including dataclass-based steps with parameters.

## Save and reload

`save_run` writes `.npz` (arrays) + `.trace.json` (trace + mutation log + non-array
extras):

```python
from frameflow import save_run, load_run

npz, json_path = save_run("outputs/run1", out)
# -> Path('outputs/run1.npz'), Path('outputs/run1.trace.json')

reloaded = load_run("outputs/run1")
reloaded["estimate"]    # ndarray
reloaded["trace"]       # dict[str, list[dict]]
reloaded["mutation_log"]  # list of {field, prev, value, kind}
```

Full schema and a MATLAB `.mat` export hint live in {doc}`saving-and-loading`.

## Where to next

```{list-table}
:header-rows: 1

* - If you want…
  - Read…
* - to understand frames, $T^*$, $S$, frame bounds
  - {doc}`frames`
* - to write a custom pipeline step
  - {doc}`pipeline-and-context`
* - to model saturating or thresholding sensors
  - {doc}`activation-functions`
* - to audit every change to `estimate` / `coefficients`
  - {doc}`tracing-and-mutation-log`
* - to build a custom figure or backend
  - {doc}`visualization`
* - a guided notebook tour
  - {doc}`walkthrough`
```

## Troubleshooting

::::{dropdown} `ImportError: No module named 'matplotlib'`
:icon: alert

Install the dev extra (`pip install "frameflow[dev]"`) or matplotlib
directly. `frameflow.viz` does **not** require matplotlib unless you
instantiate {class}`~frameflow.viz.MatplotlibBackend`.
::::

::::{dropdown} `ImportError: bokeh is required for BokehBackend`
:icon: alert

Install the viz extra: `pip install "frameflow[viz]"` (or
`uv sync --extra viz`). Bokeh is fully optional.
::::

::::{dropdown} `ValueError: extras['rhs'] missing`
:icon: alert

A {class}`~frameflow.pipeline.algorithms.FrameAlgorithmStep` ran before
an {class}`~frameflow.pipeline.entrypoints.EntrypointStep` populated
`ctx.extras["rhs"]`. Use
{func}`frameflow.pipeline.frame_algorithm_steps` (which automatically
places the entrypoint first) or order your custom steps so an
`EntrypointStep` runs first.
::::

::::{dropdown} `AttributeError: 'numpy.ndarray' object has no attribute 'mutation_log'`
:icon: alert

You're treating the **result dict** as a context. The
{class}`~frameflow.reconstruct.RunResult` is a `TypedDict` with `estimate`,
`mutation_log`, etc. as top-level keys; the underlying
{class}`~frameflow.pipeline.context.ReconstructionContext` only lives
inside the run.
::::

::::{dropdown} Plots don't show in my dev container
:icon: alert

Headless containers default to the matplotlib `Agg` backend.
`frameflow.viz` saves PNG/GIF/MP4 just fine; for live windows, see
{doc}`devcontainer-plotting`.
::::
