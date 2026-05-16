# Tracing and the mutation log

```{contents}
:local:
:depth: 2
```

`frameflow` keeps **two complementary logs** on every
{class}`~frameflow.pipeline.context.ReconstructionContext`. They serve
different purposes and you can use either, both, or neither depending on
what you're after.

```{list-table}
:header-rows: 1

* - Log
  - Shape
  - Cost
  - What it captures
* - **`trace`**
  - `dict[step_name, list[dict]]`
  - One ``ctx.record`` call per step invocation
  - Step-level semantics: errors, intermediate operators, custom payloads
* - **`mutation_log`**
  - `list[dict]`
  - One row per `setattr` (cheap) or per in-place op (2 array copies)
  - Field-level audit: every change to `estimate`, `target`, `coefficients`
```

```{mermaid}
flowchart LR
    subgraph CTX[ReconstructionContext]
        F[fields: estimate, target, coefficients]
        T[(trace)]
        M[(mutation_log)]
    end

    STEP[a Step] -->|ctx.record| T
    STEP -->|ctx.estimate = ...| F
    F -->|"setattr autotrace"| M
    F -->|"in-place via TracingNDArray"| M
```

## Step-level `trace`

`trace` is the canonical place to put per-step diagnostics. Each call to
`ctx.record(step_name, **payload)` appends a fresh dict to
`ctx.trace[step_name]`:

```python
ctx.record("frame_algorithm",
           estimate_before=estimate_before.copy(),
           residual=residual.copy(),
           alpha=alpha,
           error=float(err))
```

Reading it back:

```python
errors = [float(p["error"]) for p in ctx.trace["frame_algorithm"]]
```

Custom steps **must** copy arrays they want to keep, because the rolling
fields on `ctx` are usually overwritten on the next step:

```python
ctx.record("my_step", state_now=ctx.estimate.copy())   # not just `ctx.estimate`
```

`trace` is what {mod}`frameflow.viz` consumes (via the generic
{mod}`~frameflow.viz.trace_extract` helpers) and what
{func}`~frameflow.io.save_run` serialises.

### Trace row keys for the built-in steps

```{list-table}
:header-rows: 1

* - Step
  - Keys (in trace rows)
* - {class}`~frameflow.pipeline.entrypoints.VectorEntrypointStep` /
    {class}`~frameflow.pipeline.entrypoints.CoefficientEntrypointStep`
  - `target` (may be `None` in the coefficient-data path), `rhs`,
    `rhs_coefficients`, `raw_coefficients`, `activation_metadata`
* - {class}`~frameflow.pipeline.algorithms.FrameAlgorithmStep`
  - `estimate_before`, `analysis_coefficients` ($T^* y$),
    `Sy` ($T T^* y = S y$), `residual` ($\mathrm{rhs} - S y$), `rhs`,
    `estimate`, `alpha`, `error = ||target - y||` (`NaN` if no target),
    `residual_norm = ||rhs - S y||`
* - {class}`~frameflow.pipeline.steps.AnalysisStep`
  - `input_vector`, `raw_coefficients`, `coefficients`,
    `transform_metadata`, `vector_field`
* - {class}`~frameflow.pipeline.steps.SynthesisStep`
  - `coefficients`, `synthesis`
* - {class}`~frameflow.pipeline.steps.VectorMapStep`
  - `vector_before`, `vector`, `transform_metadata`
```

## Field-level `mutation_log`

Where `trace` is *opt-in* (you only get what your steps record), the
**`mutation_log`** is **opt-out and automatic** for the tracked fields:
`estimate`, `target`, `coefficients` (see
`ReconstructionContext.mutation_tracked_fields`).

There are **two flavours** of mutation rows:

### Whole-field assigns (`kind: "assign"`)

When you do `ctx.estimate = something`, a row appends:

```python
{
    "field": "estimate",
    "prev":  <copy of the previous estimate>,
    "value": <copy of the new value>,
    "kind":  "assign",
}
```

Both `prev` and `value` are copies, so later mutations don't corrupt past
rows. The cost per assign is two array copies.

### In-place mutations (`kind: "inplace"`)

When `autotrace_inplace` is on (default), the tracked array is stored as a
thin {class}`~frameflow.tracing.TracingNDArray` — a `numpy.ndarray`
subclass that hooks:

- `__setitem__`: `ctx.estimate[0, 0] = 1.0`.
- Augmented assignment: `ctx.estimate += 0.1`.
- Ufuncs with `out=` targeting the array: `np.add(a, b, out=ctx.estimate)`.
  This includes the `@` path used internally for `T* y` writes when the
  caller assigns into a tracked field.

Each in-place event appends:

```python
{
    "field": "estimate",
    "prev":  <full array copy from before the op>,
    "value": <full array copy after the op>,
    "kind":  "inplace",
}
```

```{warning}
**Cost:** two full-array copies per in-place event. If you do thousands of
single-element writes, this adds up fast. Turn off `autotrace_inplace` (or
the whole `autotrace_enabled`) for large hot loops.
```

### The toggles

Set them on the context (they're regular dataclass fields):

```{list-table}
:header-rows: 1

* - Flag
  - Default
  - Effect
* - `autotrace_enabled`
  - `True`
  - Master switch. When `False`, no assign or in-place rows are appended.
* - `autotrace_inplace`
  - `True`
  - When `False`, tracked fields are stored as plain `ndarray` (no
    `TracingNDArray` wrapping). Assign rows still appear if
    `autotrace_enabled` is on; in-place rows are silently dropped.
```

```python
ctx = ReconstructionContext(
    frame=frame, target=x, estimate=np.zeros_like(x),
    autotrace_enabled=True, autotrace_inplace=False,
)
```

### Inspect-helpers on `ReconstructionContext`

```{list-table}
:header-rows: 1

* - Method
  - Returns
* - {meth}`~frameflow.pipeline.context.ReconstructionContext.mutation_values`
  - List of `value` ndarrays for one field, in chronological order.
* - {meth}`~frameflow.pipeline.context.ReconstructionContext.mutation_events_table`
  - Flat `list[dict]` suitable for {func}`pandas.DataFrame.from_records`.
* - {meth}`~frameflow.pipeline.context.ReconstructionContext.mutation_events_dataframe`
  - The same as a `pandas.DataFrame` (lazy import of pandas).
* - {meth}`~frameflow.pipeline.context.ReconstructionContext.pipeline_mutation_log`
  - The slice of `mutation_log` produced by the most recent
    {func}`frameflow.pipeline.run`; falls back to the full log if a runner
    has not set `pipeline_mutation_log_start` yet.
* - {meth}`~frameflow.pipeline.context.ReconstructionContext.clear_mutation_log`
  - Clears the audit; leaves `trace` alone.
```

### Per-run scope: `pipeline_mutation_log_start`

When you call {func}`frameflow.pipeline.run` against a context, it stamps
`ctx.pipeline_mutation_log_start = len(ctx.mutation_log)` *before* any step
fires. The accessor
{meth}`~frameflow.pipeline.context.ReconstructionContext.pipeline_mutation_log`
returns only the rows added since that index, so:

```python
ctx.estimate[0, 0] = 1.5      # logged BEFORE the run
run(ctx, frame_algorithm_steps(3))

ctx.mutation_log              # all rows, including the pre-run write
ctx.pipeline_mutation_log()   # only the rows produced by the run
```

Re-running on the same context overwrites the start index, so each call to
`run()` exposes its own scoped slice. This is the slice
{func}`frameflow.reconstruct.frame_algorithm` and
{func}`~frameflow.reconstruct.reconstruct` put into
{class}`~frameflow.reconstruct.RunResult`’s ``mutation_log`` field.

## End-to-end example

```python
import numpy as np
import frameflow as ff
from frameflow.pipeline import ReconstructionContext

rng = np.random.default_rng(0)
frame = ff.RandomFrame(4, 10, is_unit=True, rng=rng)
x = ff.random_unit_vector(4, rng=rng)

# Quick run via the facade returns a dict including the mutation log:
out = ff.frame_algorithm(frame, x, num_iters=3)
out["mutation_log"][:3]
# [{'field': 'estimate', 'kind': 'assign', 'prev': ..., 'value': ...},
#  {'field': 'estimate', 'kind': 'inplace', ...},
#  ...]

# Want a live context to inspect interactively?
ctx = ReconstructionContext(
    frame=frame, target=out["target"], estimate=out["estimate"].copy(),
)
ctx.mutation_log.clear()
ctx.trace.clear()
ctx.estimate[0, 0] += 0.01
assert ctx.mutation_log[-1]["kind"] == "inplace"
```

{func}`frameflow.reconstruct.frame_algorithm` runs the standard frame
algorithm and converts the tracked arrays in the returned dict back to plain
ndarrays — the {class}`~frameflow.tracing.TracingNDArray` wrapping is an
internal implementation detail and never reaches user code through the
facade.

## Persistence

Both logs round-trip through {func}`~frameflow.io.save_run` and
{func}`~frameflow.io.load_run`:

- `trace` becomes the top-level `"trace"` field in `.trace.json`.
- `mutation_log` becomes the top-level `"mutation_log"` field.

Older sidecars without `mutation_log` load with `mutation_log = []`.

See {doc}`saving-and-loading` for the full schema.

## What is *not* tracked

The mechanism is deliberately narrow to keep cost predictable. The following
are **not** captured:

```{list-table}
:header-rows: 1

* - Not tracked
  - Why
  - Workaround
* - `ctx.extras["key"] = ...`
  - `extras` is a dict; item assignment doesn't trigger `setattr` on `ctx`.
  - If you need an audit, assign through a wrapper or record explicitly in a
    custom step.
* - Methods like `.sort()`, `.fill()` on a tracked array
  - These bypass the hooks {class}`~frameflow.tracing.TracingNDArray`
    installs.
  - Prefer {func}`numpy.sort` etc. and assign the result back, or copy
    first, mutate, then assign.
* - Views and aliases held outside `ctx`
  - If a third array shares memory with `ctx.estimate` and mutates it,
    the context can't see that.
  - Don't keep external views of tracked fields. Reassign through `ctx`.
* - Steps that mutate the **frame** itself
  - `frame` is not a tracked field — it's expected to be immutable for the
    duration of a run.
  - If your algorithm rebuilds the frame, do it between runs.
```

## Cost model

Roughly:

- `autotrace_enabled=False` — no overhead. The mechanism is gated on this
  flag at every entry point.
- `autotrace_inplace=False` — one `prev.copy()` + one `value.copy()` per
  `setattr` to a tracked field. For the standard frame algorithm, that's
  one per step.
- `autotrace_inplace=True` — same assignment cost **plus** two full-array
  copies per in-place op. For algorithms that mostly assign whole arrays
  (the built-in steps), the in-place flag is almost free. For algorithms
  that do many `[i] = …` writes, it adds up.

For the example shapes in this repo ($n \le 10^4$ doubles), even fully
enabled tracing is invisible against the linear algebra cost. For larger
problems, profile and disable in-place tracking first.

## Plotting from the mutation log

The "growing-trace" panel in {mod}`frameflow.viz` is perfect for plotting
field magnitudes across mutation events:

```python
import numpy as np
from frameflow import viz

values = ctx.mutation_values("estimate")           # list of ndarrays
norms = np.array([np.linalg.norm(v) for v in values], dtype=np.float64)

spec = viz.FigureSpec(
    panels=(viz.make_growing_trace_panel(
        "norm",
        x_values=np.arange(norms.size, dtype=np.float64),
        y_values=norms,
        style=viz.GlyphStyle(color="C3", label="||estimate||"),
        title="Estimate norm vs mutation #",
        x_label="event", y_label="norm",
    ),),
    grid=viz.GridLayout(rows=1, cols=1),
    num_snapshots=int(norms.size),
    animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=3.0),
)
viz.MatplotlibBackend().render(spec).save("estimate_norm.gif")
```

The same idea works for any scalar derived from a tracked-field history.

## See also

- {mod}`frameflow.tracing` — the {class}`TracingNDArray` reference.
- {mod}`frameflow.pipeline.context` — the
  {class}`ReconstructionContext` reference.
- {doc}`pipeline-and-context` — what steps and trace payloads look like.
- {doc}`saving-and-loading` — on-disk schema for both logs.
