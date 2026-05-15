# Pipeline and context

The composable reconstruction API lives in {mod}`frameflow.pipeline`. This
page is the conceptual home of every **built-in step** plus the
{class}`~frameflow.pipeline.context.ReconstructionContext` they share.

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
        S1[PrecomputeRhsStep]
        S2[FrameAlgorithmStep xN]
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

1. Build a {class}`~frameflow.pipeline.context.ReconstructionContext` with
   the frame, target, and an initial estimate (use
   {func}`frameflow.reconstruct.make_context` for the common case).
2. Pass the context plus a list of {class}`~frameflow.pipeline.protocols.Step`
   callables to {func}`frameflow.pipeline.run`. Each step receives the
   context and returns it (typically the same object after mutation).
3. Read the **rolling state** (`ctx.estimate`, `ctx.coefficients`) for the
   final answer, the **`trace`** for step-level history, and the
   **`mutation_log`** for field-level diff history. The
   {mod}`frameflow.reconstruct` façade does this dance for you.

```{note}
**Frame algorithm vs Landweber.** The default iteration here is the
**standard frame algorithm** in signal space: precompute a fixed
`rhs = S(f(T* x))`, then iterate `y = y + alpha (rhs - S T* y)`. The same
gradient step is universally called the **Landweber iteration** in inverse
problems. The repo uses the name **`frame_algorithm`** for the API
({func}`~frameflow.reconstruct.frame_algorithm`,
{func}`~frameflow.pipeline.frame_algorithm_steps`,
{class}`~frameflow.pipeline.algorithms.FrameAlgorithmStep`) and the
trace key, treating "Landweber" as a synonym.
```

## `ReconstructionContext`

```{eval-rst}
.. autoclass:: frameflow.pipeline.context.ReconstructionContext
   :noindex:
   :members: record, mutation_values, mutation_events_table,
             mutation_events_dataframe, clear_mutation_log,
             pipeline_mutation_log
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
* - `pipeline_mutation_log_start`
  - Index into `mutation_log` recorded at the top of each run.
  - Set by {func}`frameflow.pipeline.run`; consumed by
    {meth}`~frameflow.pipeline.context.ReconstructionContext.pipeline_mutation_log`.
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
wrapping the array as a {class}`~frameflow.tracing.TracingNDArray`.

You can subclass `ReconstructionContext` and extend
`mutation_tracked_fields`, but **only with real dataclass fields on the
subclass** — the mechanism relies on `__setattr__` interception. The full
mechanism is documented in {doc}`tracing-and-mutation-log`.

## The `Step` protocol

```{eval-rst}
.. autoclass:: frameflow.pipeline.protocols.Step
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
- A function wrapped with {func}`frameflow.pipeline.function_step`.
- Stateful instances (e.g. a step that adapts `alpha` from iteration to
  iteration) — just keep state on `self`, not on `ctx`.

## Built-in steps

The built-ins in {mod}`frameflow.pipeline` cover the common patterns. Each
is exposed with autodocs on its own page — links below.

### `PrecomputeRhsStep`

```{eval-rst}
.. autoclass:: frameflow.pipeline.steps.PrecomputeRhsStep
   :noindex:
   :members: __call__
```

Builds the fixed RHS `rhs = S(f(T* x))` once and stashes it in `ctx.extras`.
This is the only step that observes the activation `f`.

**Trace row keys:** `target`, `rhs`, `rhs_coefficients`, `raw_coefficients`,
`activation_metadata`.

### `FrameAlgorithmStep`

```{eval-rst}
.. autoclass:: frameflow.pipeline.algorithms.FrameAlgorithmStep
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
.. autoclass:: frameflow.pipeline.steps.AnalysisStep
   :noindex:
   :members: __call__
```

Applies $T^*$ to either `ctx.estimate` or `ctx.target`, with an optional
coefficient transform on the result. Writes the result to `ctx.coefficients`.

**Trace row keys:** `input_vector`, `raw_coefficients`, `coefficients`,
`transform_metadata`, `vector_field`.

### `SynthesisStep`

```{eval-rst}
.. autoclass:: frameflow.pipeline.steps.SynthesisStep
   :noindex:
   :members: __call__
```

Maps `ctx.coefficients` through $S$. Optionally caches the result in
`ctx.extras[store_extras_key]` (default `"last_synthesis"`).

**Trace row keys:** `coefficients`, `synthesis`.

### `VectorMapStep`

```{eval-rst}
.. autoclass:: frameflow.pipeline.steps.VectorMapStep
   :noindex:
   :members: __call__
```

Applies an arbitrary
{data}`~frameflow.pipeline.protocols.VectorTransform` to `estimate` or
`target`. Useful for projection-onto-convex-sets style steps, denoising, or
clipping.

**Trace row keys:** `vector_before`, `vector`, `transform_metadata`.

### `RepeatedStep`

```{eval-rst}
.. autoclass:: frameflow.pipeline.combinators.RepeatedStep
   :noindex:
```

Runs an inner step `count` times. Its `name` is derived from the inner
step's name, e.g. `repeat(frame_algorithm,20)`. The inner step records once
per repetition, so `trace["frame_algorithm"]` ends up with `count` rows.

### `Sequential`

```{eval-rst}
.. autoclass:: frameflow.pipeline.combinators.Sequential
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
  - `PrecomputeRhsStep`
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
{data}`~frameflow.pipeline.protocols.CoefficientTransform`:

> `(coefficients: (m, 1) ndarray) -> (new_coefficients, metadata_dict)`

```{important}
The metadata return is a `dict` — values can be anything, but the convention
is to use boolean masks (`*_indices`) for which coefficients were affected.
Use `{}` if you have nothing to record.
```

Activations are applied **once**, in `PrecomputeRhsStep`, to build `rhs`
from the target. The frame-algorithm **updates** themselves stay linear.
A full tour of built-ins + how to write your own is in
{doc}`activation-functions`.

## Step factories: `frame_algorithm_steps`

{func}`frameflow.pipeline.frame_algorithm_steps` returns a `list[Step]` for
the canonical recipe. Splice your own steps in:

```python
from frameflow.pipeline import frame_algorithm_steps
from frameflow import reconstruct

steps = frame_algorithm_steps(num_iters=20, alpha=None)
steps.insert(1, my_warm_start_step)
out = reconstruct(frame, x, steps)
```

This is the idiomatic way to mix custom logic with the built-in iteration.

## A minimal end-to-end example

```python
import numpy as np
import frameflow as ff
from frameflow.linalg import as_column
from frameflow.pipeline import (
    ReconstructionContext, frame_algorithm_steps, run,
)

rng = np.random.default_rng(0)
frame = ff.RandomFrame(4, 10, is_unit=True, rng=rng)
target = as_column(rng.standard_normal((4, 1)))

ctx = ReconstructionContext(
    frame=frame, target=target, estimate=np.zeros_like(target),
)
run(ctx, frame_algorithm_steps(5, alpha=None))

assert "frame_algorithm" in ctx.trace
assert len(ctx.trace["frame_algorithm"]) == 5
final_err = ctx.trace["frame_algorithm"][-1]["error"]
```

The same run via the façade:

```python
import frameflow as ff
out = ff.frame_algorithm(frame, target, num_iters=5)
```

`frame_algorithm` is a one-liner over the composable API; the full source is
roughly 30 lines.

## When to drop down to the composable API

Use {mod}`frameflow.reconstruct` when you want a result dict and don't care
about seeing the `ReconstructionContext`. Drop to {mod}`frameflow.pipeline`
when you need:

- A **custom step** that touches `extras` or wants step-level naming control.
- To **interleave** different step types (`AnalysisStep` ->
  `VectorMapStep` -> `SynthesisStep`) for non-standard algorithms.
- To **disable auto-tracing** (`autotrace_enabled=False`) for max-speed runs.
- To inject **state** that persists across runs (a Frobenius-norm tracker,
  an adaptive `alpha` schedule, ...).

## Visualising a run

Per-iteration trace payloads (`estimate`, `analysis_coefficients`, `error`)
are exactly what {mod}`frameflow.viz` consumes. The fastest path is the
{func}`~frameflow.reconstruct.plot_recovery_stems` wrapper, which builds a
{class}`~frameflow.viz.FigureSpec` under the hood; for full control,
call {func}`~frameflow.viz.build_recovery_stem_figure_spec` directly.

The full visualisation chapter is {doc}`visualization`.

## See also

- {mod}`frameflow.pipeline` — the package reference.
- {mod}`frameflow.reconstruct` — the friendly façade.
- {doc}`tracing-and-mutation-log` — the field-level audit on top of `trace`.
- {doc}`activation-functions` — coefficient nonlinearities.
- {doc}`saving-and-loading` — how to persist a run.
