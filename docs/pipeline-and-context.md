# Pipeline and context

The composable reconstruction API lives in
{mod}`frameflow.reconstruction_pipeline` (re-exported one-stop as
{mod}`frameflow.pipeline`). This page is the conceptual home of every
**built-in step** plus the {class}`~frameflow.reconstruction_pipeline.ReconstructionContext` they share.

```{contents}
:local:
:depth: 2
```

## The big picture

```{mermaid}
flowchart LR
    subgraph SetUp[1. set up]
        F[Frame] --> CTX[(ReconstructionContext)]
        T[target x] --> CTX
        E0[estimate = 0] --> CTX
    end

    subgraph Steps[2. run an ordered list of Step objects]
        S1[PrecomputeRhsFromTargetStep]
        S2[StandardFrameUpdateStep xN]
        S3[your custom steps]
        S1 --> S2 --> S3
    end

    CTX --> Steps
    Steps --> CTX

    subgraph Out[3. inspect what happened]
        ROLL[rolling state: estimate, coefficients]
        TR[trace: step_name to list of dict]
        ML[mutation_log: automatic field audit]
    end

    CTX --> Out
```

The contract is small:

1. Build a {class}`~frameflow.reconstruction_pipeline.ReconstructionContext`
   with the frame, target, and an initial estimate.
2. Pass the context plus a list of
   {class}`~frameflow.reconstruction_pipeline.Step` callables to
   {func}`~frameflow.reconstruction_pipeline.run_pipeline`. Each step receives
   the context and returns it (typically the same object after mutation).
3. Read the **rolling state** (`ctx.estimate`, `ctx.coefficients`) for the
   final answer, the **`trace`** for step-level history, and the
   **`mutation_log`** for field-level diff history. The
   {mod}`frameflow.simple` façade does this dance for you.

```{note}
**Standard frame vs Landweber.** The default iteration here is the
**standard frame algorithm** in signal space: precompute a fixed
`rhs = S(f(T* x))`, then iterate `y = y + alpha (rhs - S T* y)`. The same
gradient step is universally called the **Landweber iteration** in inverse
problems. The repo uses the *standard frame* name in API names
(`standard_frame`, `standard_frame_steps`) and trace keys
(`"standard_frame"`), mentioning Landweber only as a synonym.
```

## `ReconstructionContext`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.ReconstructionContext
   :noindex:
   :members: record, mutation_values, mutation_events_table,
             mutation_events_dataframe, clear_mutation_log
```

In practice you only need to know:

```{list-table}
:header-rows: 1

* - Attribute
  - Role
  - Mutated by
* - `frame`
  - {class}`~frameflow.frame.Frame` (analysis `T*`, synthesis `S`).
  - Usually fixed for the lifetime of the run.
* - `target`
  - Column vector $(n, 1)$ — ground truth (for simulation and error reporting).
  - Reassigned only by deliberate steps (e.g. denoising the target).
* - `estimate`
  - Current iterate in signal space.
  - **Overwritten every iteration**; history lives in `trace`.
* - `coefficients`
  - Last analysis output (post-activation), or `None`.
  - Written by `AnalysisStep`; read by `SynthesisStep`.
* - `extras`
  - Free-form scratch dict — `rhs`, `rhs_coefficients`, `last_synthesis`, etc.
  - Steps treat this as "session memory".
* - `trace`
  - `dict[step_name, list[dict]]` — **append-only** history of step payloads.
  - One entry per `ctx.record(name, **payload)` call.
* - `mutation_log`
  - Field-level audit of assigns and (optionally) in-place writes.
  - See {doc}`tracing-and-mutation-log`.
```

```{tip}
**Rolling vs history.** The rolling fields are *meant* to be overwritten so
the next step sees the current state. History belongs in `trace` — via
`ctx.record(...)` — and optionally in `mutation_log`. If you need an
intermediate to outlive the next step, store a `.copy()` somewhere.
```

### Tracked-field semantics

`estimate`, `target`, and `coefficients` are special: they're listed in
`ReconstructionContext.mutation_tracked_fields` (a `ClassVar[frozenset[str]]`).
When `autotrace_enabled` is `True` (default), any **assignment** to one of
them appends a row to `mutation_log`; when `autotrace_inplace` is also `True`
(default), in-place writes (`__setitem__`, `+=`, `out=`) are also captured by
wrapping the array as a {class}`~frameflow.tracing_ndarray.TracingNDArray`.

You can subclass `ReconstructionContext` and extend
`mutation_tracked_fields`, but **only with real dataclass fields on the
subclass** — the mechanism relies on `__setattr__` interception. The full
mechanism is documented in {doc}`tracing-and-mutation-log`.

## The `Step` protocol

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.Step
   :noindex:
   :members:
```

In Python terms:

```python
class MyStep:
    name: str = "my_step"

    def __call__(self, ctx):
        # do something with ctx, then:
        ctx.record(self.name, ...)   # optional but recommended
        return ctx
```

Anything matching this protocol is a step. Equivalents:

- A `@dataclass` with `name: str` and `__call__`.
- A plain function with `fn.name = "..."` assigned afterwards.
- Stateful instances (e.g. a step that adapts `alpha` from iteration to
  iteration) — just keep state on `self`, not on `ctx`.

## Built-in steps

The built-ins in {mod}`frameflow.reconstruction_pipeline` cover the common
patterns. Each is exposed with autodocs on its own page — links below.

### `PrecomputeRhsFromTargetStep`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.PrecomputeRhsFromTargetStep
   :noindex:
   :members: __call__
```

Builds the fixed RHS `rhs = S(f(T* x))` once and stashes it in `ctx.extras`.
This is the only step that observes the activation `f`.

**Trace row keys:** `target`, `rhs`, `rhs_coefficients`, `raw_coefficients`,
`activation_metadata`.

### `StandardFrameUpdateStep`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.StandardFrameUpdateStep
   :noindex:
   :members: __call__
```

One iteration of `y = y + alpha (rhs - S T* y)`. Accepts `alpha` as a float,
the string `"A"` or `"B"` (to use `1/A` or `1/B`), or `None` (default:
`2/(A+B)`).

**Trace row keys:** `estimate_before`, `analysis_coefficients`, `Sy`,
`residual`, `rhs`, `estimate`, `alpha`, `error`.

### `AnalysisStep`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.AnalysisStep
   :noindex:
   :members: __call__
```

Applies $T^*$ to either `ctx.estimate` or `ctx.target`, with an optional
coefficient transform on the result. Writes the result to `ctx.coefficients`.

**Trace row keys:** `input_vector`, `raw_coefficients`, `coefficients`,
`transform_metadata`, `vector_field`.

### `SynthesisStep`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.SynthesisStep
   :noindex:
   :members: __call__
```

Maps `ctx.coefficients` through $S$. Optionally caches the result in
`ctx.extras[store_extras_key]` (default `"last_synthesis"`).

**Trace row keys:** `coefficients`, `synthesis`.

### `VectorMapStep`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.VectorMapStep
   :noindex:
   :members: __call__
```

Applies an arbitrary
{data}`~frameflow.reconstruction_pipeline.VectorTransform` to `estimate` or
`target`. Useful for projection-onto-convex-sets style steps, denoising, or
clipping.

**Trace row keys:** `vector_before`, `vector`, `transform_metadata`.

### `RepeatedStep`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.RepeatedStep
   :noindex:
```

Runs an inner step `count` times. Its `name` is derived from the inner
step's name, e.g. `repeat(standard_frame,20)`. The inner step records once
per repetition, so `trace["standard_frame"]` ends up with `count` rows.

### `Sequential`

```{eval-rst}
.. autoclass:: frameflow.reconstruction_pipeline.Sequential
   :noindex:
```

Groups sub-steps under one outer step. Records a one-row `completed=True`
payload under its own name when finished — handy as a "done marker" in
animations and logs.

## `extras` conventions

`extras` is intentionally untyped — different algorithms park different
things there. The conventions used by the built-ins are documented and
preserved by the saving layer:

```{list-table}
:header-rows: 1

* - Key
  - Set by
  - Meaning
* - `rhs`
  - `PrecomputeRhsFromTargetStep`
  - Fixed RHS in signal space.
* - `rhs_coefficients`
  - same
  - Coefficient vector that produced `rhs`.
* - `last_synthesis`
  - `SynthesisStep` (optional)
  - Cached synthesis output.
```

{func}`frameflow.io.save_run` serialises these three keys directly into the
`.npz`. Custom keys with array values are kept *in memory* but not written
to the `.npz` by default — see {doc}`saving-and-loading`.

## Coefficient activations

Steps that accept an `activation` argument expect a
{data}`~frameflow.reconstruction_pipeline.CoefficientTransform`:

> `(coefficients: (m, 1) ndarray) -> (new_coefficients, metadata_dict)`

```{important}
The metadata return is a `dict` — values can be anything, but the convention
is to use boolean masks (`*_indices`) for which coefficients were affected.
Use `{}` if you have nothing to record.
```

Activations are applied **once**, in `PrecomputeRhsFromTargetStep`, to build
`rhs` from the target. The standard-frame **updates** themselves stay linear.
A full tour of built-ins + how to write your own is in
{doc}`activation-functions`.

## Step factories: `frameflow.pipelines`

`frameflow.pipelines.standard_frame_steps(N, *, activation=..., alpha=...)`
returns a `list[Step]` for the standard recipe. Splice your own steps in:

```python
from frameflow.pipelines import standard_frame_steps
from frameflow.simple import run

steps = standard_frame_steps(num_iters=20, alpha=None)
steps.insert(1, my_warm_start_step)
out = run(frame, x, steps)
```

This is the idiomatic way to mix custom logic with the built-in iteration.

## A minimal end-to-end example

```python
import numpy as np
from frameflow import RandomFrame
from frameflow.pipelines import standard_frame_steps
from frameflow.reconstruction_pipeline import (
    ReconstructionContext, as_column, run_pipeline,
)

np.random.seed(0)
frame = RandomFrame(4, 10, is_unit=True)
target = as_column(np.random.randn(4, 1))

ctx = ReconstructionContext(
    frame=frame, target=target, estimate=np.zeros_like(target)
)
run_pipeline(ctx, standard_frame_steps(5, alpha=None))

assert "standard_frame" in ctx.trace
assert len(ctx.trace["standard_frame"]) == 5
final_err = ctx.trace["standard_frame"][-1]["error"]
```

The same run via the façade:

```python
from frameflow import simple
out = simple.standard_frame(frame, target, num_iters=5)
```

`simple.standard_frame` is a one-liner over the composable API; the
full source is roughly 30 lines.

## When to drop down to the composable API

Use {mod}`frameflow.simple` when you want a result dict and don't care about
seeing the `ReconstructionContext`. Drop to
{mod}`frameflow.reconstruction_pipeline` (or the re-export
{mod}`frameflow.pipeline`) when you need:

- A **custom step** that touches `extras` or wants step-level naming control.
- To **interleave** different step types (`AnalysisStep` ->
  `VectorMapStep` -> `SynthesisStep`) for non-standard algorithms.
- To **disable auto-tracing** (`autotrace_enabled=False`) for max-speed runs.
- To inject **state** that persists across runs (a Frobenius-norm tracker,
  an adaptive `alpha` schedule, ...).

## Visualising a run

Per-iteration trace payloads (`estimate`, `analysis_coefficients`, `error`)
are exactly what {mod}`frameflow.viz` consumes. The fastest path is
{func}`~frameflow.viz.build_recovery_stem_figure_spec`, which builds a
backend-agnostic {class}`~frameflow.viz.FigureSpec` you can render with
{class}`~frameflow.viz.MatplotlibBackend` (PNG / GIF / MP4) or
{class}`~frameflow.viz.BokehBackend` (interactive HTML). The generic trace
helpers in {mod}`frameflow.viz.trace_extract` are useful for any custom
figures you build.

The full visualisation chapter is {doc}`visualization`.

## See also

- {mod}`frameflow.reconstruction_pipeline` — the module reference.
- {mod}`frameflow.pipeline` — convenience re-export.
- {mod}`frameflow.simple` — the friendly façade.
- {doc}`tracing-and-mutation-log` — the field-level audit on top of `trace`.
- {doc}`activation-functions` — coefficient nonlinearities.
- {doc}`saving-and-loading` — how to persist a run.
