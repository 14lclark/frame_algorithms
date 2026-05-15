# Cookbook

```{contents}
:local:
:depth: 2
```

Self-contained recipes for tasks that come up over and over. Each one is
runnable as-is (just paste it after `import numpy as np`) and points at the
relevant deeper docs.

## Run an experiment with a single seed sweep

```python
import numpy as np
from frameflow import RandomFrame, simple

errors = []
for seed in range(10):
    np.random.seed(seed)
    frame = RandomFrame(8, 24, is_unit=True)
    x = np.random.randn(8, 1)
    x /= np.linalg.norm(x)
    out = simple.standard_frame(frame, x, num_iters=20)
    errors.append(out["trace"]["standard_frame"][-1]["error"])

print("median final error:", float(np.median(errors)))
```

See {doc}`pipeline-and-context` for how the trace is structured.

## Add a custom step to the standard pipeline

```python
from frameflow import simple
from frameflow.pipelines import standard_frame_steps
from frameflow.reconstruction_pipeline import VectorMapStep

def project_unit(vec):
    """Normalise an estimate back to the unit sphere; return (vec, meta)."""
    n = np.linalg.norm(vec)
    return (vec / n if n > 0 else vec), {"norm_before": float(n)}

steps = standard_frame_steps(20, alpha=None)
# Project after every standard-frame update by interleaving:
projection = VectorMapStep("project_unit", vector_field="estimate", transform=project_unit)
steps = standard_frame_steps(1, alpha=None)[:1] + [
    s for _ in range(20) for s in [
        standard_frame_steps(1, alpha=None)[1].inner,  # the unwrapped update step
        projection,
    ]
]

out = simple.run(frame, x, steps)
```

See {doc}`pipeline-and-context` for `Sequential` and `RepeatedStep` —
they're usually cleaner than the splicing above.

## Inject a one-shot inline step

For quick experiments you don't want to write a class for:

```python
from frameflow import simple
from frameflow.pipelines import standard_frame_steps

def warm_start(ctx):
    ctx.estimate = 0.5 * ctx.frame.synthesis(ctx.extras["rhs_coefficients"])
    ctx.record("warm_start", estimate=ctx.estimate.copy())
    return ctx
warm_start.name = "warm_start"

steps = standard_frame_steps(20, alpha=None)
steps.insert(1, warm_start)         # right after precompute_rhs
out = simple.run(frame, x, steps)
```

Any callable with a `name` attribute and `(ctx) -> ctx` signature is a
{class}`~frameflow.reconstruction_pipeline.Step`.

## Watch a specific coefficient evolve

```python
import numpy as np
from frameflow import simple
from frameflow.viz.trace_extract import stack_field_from_trace

out = simple.standard_frame(frame, x, num_iters=20)
coeffs = stack_field_from_trace(
    out["trace"],
    step_name="standard_frame",
    key="analysis_coefficients",
)
# coeffs.shape == (num_iters, m)

coeff_3_history = coeffs[:, 3]      # value of T*y for the 4th frame vector
```

{func}`~frameflow.viz.trace_extract.stack_field_from_trace` does the boring
"prepend the first-row baseline and pad to a uniform 2-D array" work for you.

## Plot only the error trace

```python
from frameflow import viz

errs = [row["error"] for row in out["trace"]["standard_frame"]]
spec = viz.FigureSpec(
    panels=(
        viz.make_growing_trace_panel(
            "error",
            x_values=np.arange(len(errs), dtype=np.float64),
            y_values=np.array(errs, dtype=np.float64),
            style=viz.GlyphStyle(label="||x - y||", color="C2", line_width=1.5),
            title="Reconstruction error",
            x_label="iter",
            y_label=r"$\|x - y\|$",
        ),
    ),
    grid=viz.GridLayout(rows=1, cols=1),
    num_snapshots=len(errs),
    animation=viz.AnimationTiming(fps=10.0, body_animation_seconds=3.0),
)
viz.MatplotlibBackend().render(spec).save("error.gif")
```

See {doc}`visualization` for the full `FigureSpec` reference.

## Compare two reconstructions side by side

```python
from frameflow import viz

specs_per_run = []
for activation_label, activation in [("linear", None),
                                     ("saturated", partial(saturation, 0.8))]:
    out = simple.standard_frame(frame, x, num_iters=20, activation=activation)
    specs_per_run.append(viz.build_recovery_stem_figure_spec(
        out,
        viz.RecoveryStemFigureConfig(title=activation_label),
        animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=3.0),
    ))

# Render them as separate files for now; a side-by-side grid is on the roadmap.
for label, spec in zip(["linear", "saturated"], specs_per_run):
    viz.MatplotlibBackend().render(spec).save(f"recovery_{label}.gif")
```

## Save and reload a run

```python
from frameflow import save_run, load_run

save_run("outputs/exp1", out)        # writes exp1.npz + exp1.trace.json
loaded = load_run("outputs/exp1")    # LoadedRun TypedDict
np.allclose(loaded["estimate"], out["estimate"])    # True
```

Full schema in {doc}`saving-and-loading`.

## Export a run to MATLAB

```python
from scipy.io import savemat
from frameflow import load_run

run = load_run("outputs/exp1")
savemat("outputs/exp1.mat", {
    "estimate": run["estimate"],
    "target":   run["target"],
    "rhs":      run["extras"].get("rhs"),
    "errors":   np.array([r["error"] for r in run["trace"]["standard_frame"]]),
})
```

## Inspect every in-place mutation of `ctx.estimate`

```python
from frameflow import RandomFrame
from frameflow.reconstruction_pipeline import ReconstructionContext

frame = RandomFrame(4, 10, is_unit=True)
x = np.random.randn(4, 1)
ctx = ReconstructionContext(frame=frame, target=x, estimate=np.zeros_like(x))

ctx.estimate[0, 0] = 1.0              # in-place write
ctx.estimate += 0.1                   # augmented assignment
ctx.estimate = np.zeros_like(x)       # whole-field assignment

for row in ctx.mutation_log:
    print(row["field"], row["kind"], row["value"].ravel())
# estimate inplace [1. 0. 0. 0.]
# estimate inplace [1.1 0.1 0.1 0.1]
# estimate assign  [0. 0. 0. 0.]
```

`ctx.mutation_log` is opt-out via `autotrace_enabled=False`; the in-place
auditing further toggles via `autotrace_inplace=False`. See
{doc}`tracing-and-mutation-log` for the details and the cost model.

## Build a Bokeh page from a matplotlib spec (no code change)

```python
from frameflow import viz

spec = viz.build_recovery_stem_figure_spec(out)
viz.BokehBackend().render(spec).save("recovery.html")
```

The Bokeh backend ignores the `AnimationTiming` (the slider has one step per
snapshot) and pretty much every matplotlib-specific knob; everything else
crosses cleanly. The full backend matrix is in {doc}`visualization`.

## Decorate a rendered figure after saving

```python
rendered = viz.MatplotlibBackend().render(spec)
rendered.save("first_pass.gif")

ax = rendered.axes_by_name["stem"]
ax.set_facecolor("#fafafa")
rendered.figure.suptitle("Saturated measurements (annotated)")
rendered.save("annotated.gif")
```

`save()` never closes the figure; you can keep editing it as long as you like.
For the matplotlib animation lifecycle (the `FuncAnimation` is built lazily
inside `save()` so manual `set_snapshot` calls survive), see
{doc}`visualization`.

## Recover a run from a saved sidecar without the original frame

```python
loaded = load_run("outputs/exp1")
errors = [row["error"] for row in loaded["trace"]["standard_frame"]]
```

The trace is rich enough that you can reproduce most diagnostics without
holding the frame. You only need the frame again if you want to **continue**
the iteration or rebuild `viz` figures that pull `frame`-derived data.

## Cap runtime in tests

```python
from frameflow.reconstruction_pipeline import ReconstructionContext

ctx = ReconstructionContext(
    frame=frame, target=x, estimate=np.zeros_like(x),
    autotrace_enabled=False,    # no setattr or inplace logging
)
```

This skips the field-level audit entirely, at the cost of giving up the
`mutation_log`. Step-level `trace` is unaffected (and still cheap because
each step calls `ctx.record(...)` only once).

## Build the docs locally

```bash
./scripts/build-docs.sh
# Then open file://$(pwd)/docs/_build/html/index.html
```

Add `--serve` to also start a preview HTTP server on `:8765`, or
`--clean` to wipe `docs/_build/` first.

## See also

- {doc}`getting-started` — for newer users.
- {doc}`pipeline-and-context`, {doc}`tracing-and-mutation-log`,
  {doc}`visualization` — the long-form references.
- `examples/` directory — runnable scripts mirrored from these recipes.
