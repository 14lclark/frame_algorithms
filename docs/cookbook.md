# Cookbook

```{contents}
:local:
:depth: 2
```

Self-contained recipes for tasks that come up over and over. Each one
is runnable as-is (paste it after `import numpy as np`) and points at
the relevant deeper docs.

## Reconstruct from frame coefficients alone

The coefficient-data reconstruction path: hand the algorithm the
measured frame coefficients and let it run without a ground-truth
signal. `error` is `NaN` in this case; use the algorithm-side
`residual_norm = ||rhs - S y||` to track convergence.

```python
import numpy as np
import frameflow as ff

rng = np.random.default_rng(0)
frame = ff.RandomFrame(8, 24, is_unit=True, rng=rng)

# Pretend these arrived from a sensor; here we synthesise them.
x_truth = ff.random_unit_vector(8, rng=rng)
c = frame.analysis(x_truth)

out = ff.frame_algorithm(frame, c, num_iters=20)  # dispatches by length(c)
assert out["target"] is None
residuals = [row["residual_norm"] for row in out["trace"]["frame_algorithm"]]
print("final residual:", residuals[-1])
```

Use `ff.frame_algorithm_on_coefficients(frame, c, num_iters=20)` if you
prefer the explicit name (or if your frame is square and the polymorphic
dispatch is ambiguous).

## Synthetic experiment: noisy coefficients with a known ground truth

You compute (or perturb) the frame coefficients yourself but still want
per-iteration `error` tracked against the known signal. Pass both:

```python
import numpy as np
import frameflow as ff

rng = np.random.default_rng(0)
frame = ff.RandomFrame(8, 24, is_unit=True, rng=rng)
x = ff.random_unit_vector(8, rng=rng)
c = frame.analysis(x) + 0.02 * rng.standard_normal((24, 1))   # additive noise

out = ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, num_iters=20)
errors = [row["error"] for row in out["trace"]["frame_algorithm"]]
```

The algorithm iterates on the supplied `c` (rather than on `T* x`), so
additive measurement noise propagates straight into the residual and
shows up as a nonzero final `error` — exactly what you want for a noise
study.

See {doc}`getting-started` for the contrast with the known-signal path.

## Run an experiment with a single seed sweep

```python
import numpy as np
import frameflow as ff

errors = []
for seed in range(10):
    rng = np.random.default_rng(seed)
    frame = ff.RandomFrame(8, 24, is_unit=True, rng=rng)
    x = ff.random_unit_vector(8, rng=rng)
    out = ff.frame_algorithm(frame, x, num_iters=20)
    errors.append(out["trace"]["frame_algorithm"][-1]["error"])

print("median final error:", float(np.median(errors)))
```

See {doc}`pipeline-and-context` for how the trace is structured.

## Add a custom step to the standard pipeline

```python
import frameflow as ff
from frameflow.pipeline import (
    FrameAlgorithmStep, VectorEntrypointStep, VectorMapStep,
)

def project_unit(vec):
    """Normalise an estimate back to the unit sphere; return (vec, meta)."""
    n = np.linalg.norm(vec)
    return (vec / n if n > 0 else vec), {"norm_before": float(n)}

projection = VectorMapStep("project_unit", vector_field="estimate", transform=project_unit)
update = FrameAlgorithmStep("frame_algorithm", alpha=None)
steps = [VectorEntrypointStep("entrypoint", vector=x)]
for _ in range(20):
    steps.extend([update, projection])

out = ff.reconstruct(frame, steps)
```

See {doc}`pipeline-and-context` for `Sequential` and `RepeatedStep` —
they're usually cleaner than the splicing above.

## Inject a one-shot inline step

For quick experiments you don't want to write a class for:

```python
import frameflow as ff
from frameflow.pipeline import VectorEntrypointStep, frame_algorithm_steps

def warm_start(ctx):
    ctx.estimate = 0.5 * ctx.frame.synthesis(ctx.extras["rhs_coefficients"])
    ctx.record("warm_start", estimate=ctx.estimate.copy())
    return ctx
warm_start.name = "warm_start"

entrypoint = VectorEntrypointStep("entrypoint", vector=x)
steps = frame_algorithm_steps(entrypoint, 20, alpha=None)
steps.insert(1, warm_start)         # right after the entrypoint
out = ff.reconstruct(frame, steps)
```

Any callable with a `name` attribute and `(ctx) -> ctx` signature is a
{class}`~frameflow.pipeline.protocols.Step`.

## Watch a specific coefficient evolve

```python
import numpy as np
import frameflow as ff
from frameflow.viz.trace_extract import stack_field_from_trace

out = ff.frame_algorithm(frame, x, num_iters=20)
coeffs = stack_field_from_trace(
    out["trace"],
    step_name="frame_algorithm",
    key="analysis_coefficients",
)
# coeffs.shape == (num_iters, m)

coeff_3_history = coeffs[:, 3]      # <y, phi_4>, the 4th analysis coefficient
```

{func}`~frameflow.viz.trace_extract.stack_field_from_trace` does the boring
"prepend the first-row baseline and pad to a uniform 2-D array" work for you.

## Plot only the error trace

```python
from frameflow import viz

errs = [row["error"] for row in out["trace"]["frame_algorithm"]]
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
    out = ff.frame_algorithm(frame, x, num_iters=20, activation=activation)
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
    "errors":   np.array([r["error"] for r in run["trace"]["frame_algorithm"]]),
})
```

## Inspect every in-place mutation of `ctx.estimate`

```python
import frameflow as ff
from frameflow.pipeline import ReconstructionContext

rng = np.random.default_rng(0)
frame = ff.RandomFrame(4, 10, is_unit=True, rng=rng)
x = ff.random_unit_vector(4, rng=rng)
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
errors = [row["error"] for row in loaded["trace"]["frame_algorithm"]]
```

The trace is rich enough that you can reproduce most diagnostics without
holding the frame. You only need the frame again if you want to **continue**
the iteration or rebuild `viz` figures that pull `frame`-derived data.

## Cap runtime in tests

```python
from frameflow.pipeline import ReconstructionContext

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
