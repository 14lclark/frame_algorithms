# Activation functions

```{contents}
:local:
:depth: 2
```

`frameflow` lets you model a **nonlinear measurement map** on the
coefficient side without changing the reconstruction code: any callable
matching the
{data}`~frameflow.pipeline.protocols.CoefficientTransform` signature is
a valid **activation**, and the built-in
{class}`~frameflow.pipeline.entrypoints.VectorEntrypointStep` /
{class}`~frameflow.pipeline.entrypoints.CoefficientEntrypointStep` (and
the {func}`~frameflow.reconstruct.frame_algorithm` facade) all accept
one. The activation $f$ enters the iteration only through the fixed
right-hand side $\mathrm{rhs} = T\,f(T^* x)$ that is built once, in
the entrypoint, so the inner loop stays affine in the estimate; see
"How activations interact with the iteration" below for the precise
statement.

## The contract

```{eval-rst}
.. data:: CoefficientTransform
   :canonical: frameflow.pipeline.protocols.CoefficientTransform

   ``Callable[[NDArray], tuple[NDArray, dict[str, Any]]]``

   A function that takes a coefficient vector ``c`` of shape ``(m, 1)`` and
   returns ``(new_coefficients, metadata)``. The metadata dict is appended to
   the trace row and can carry whatever you'd like to log — boolean masks of
   saturated indices, per-coefficient gain, statistics, anything.
```

The signature is **single-argument** so steps can store it as a plain
attribute and call it. For the multi-argument helpers in
{mod}`frameflow.activations`, bind the extra parameters with
{func}`functools.partial`:

```python
from functools import partial
from frameflow.activations import saturation

activation = partial(saturation, 0.85)   # saturation_value = 0.85
```

## Built-in catalogue

All live in {mod}`frameflow.activations`. Each takes the coefficient
vector last so `partial(...)` binds the parameters cleanly.

### `saturation(saturation_value, vector)`

Clip each coefficient by absolute value:

$$
f(c)_k = \mathrm{sign}(c_k)\,\min(|c_k|, v).
$$

Models a sensor that maxes out at a known magnitude (e.g. an
analog-to-digital converter, a saturating analog amplifier).

```python
from frameflow.activations import saturation
new, meta = saturation(0.5, np.array([[-1.0], [0.2], [0.7]]))
# new       = [[-0.5], [0.2], [0.5]]
# meta      = {'saturated_indices': array([[ True], [False], [ True]])}
```

### `relu(bias, vector)`

Half-wave rectification with an optional bias:

$$
f(c)_k = \mathrm{max}(0, c_k) - b_k.
$$

`bias` is a NumPy array broadcast against `vector` — it does not need to be
scalar.

```python
from frameflow.activations import relu
new, meta = relu(np.zeros((3, 1)), np.array([[-1.0], [0.2], [0.7]]))
# new       = [[0.0], [0.2], [0.7]]
# meta      = {'unbiased_indices': array of bool}
```

### `gate(threshold, vector)`

Hard threshold: drop anything below `threshold`.

```python
from frameflow.activations import gate
new, meta = gate(0.3, np.array([[-1.0], [0.2], [0.7]]))
# new       = [[-1.0], [0.0], [0.7]]
# meta      = {'gated_indices': array of bool}
```

### `band_removal_clip(lower, upper, vector)`

Erase coefficients in the half-open band $[\text{lower}, \text{upper})$ by
clamping them to `lower`. Models an analog band-removal filter that simply
flattens anything inside the band.

```python
from frameflow.activations import band_removal_clip
new, meta = band_removal_clip(0.2, 0.5, np.array([[-1.0], [0.3], [0.7]]))
# new       = [[-1.0], [0.2], [0.7]]
# meta      = {'in_band_indices': array([[False], [ True], [False]])}
```

### `band_removal_shift(lower, upper, vector)`

Behaves like `band_removal_clip` but also shifts **above-band** coefficients
down by `lower`, so the band gap closes in the output:

$$
f(c)_k = \begin{cases}
c_k & c_k < \text{lower} \\
\text{lower} & \text{lower} \le c_k < \text{upper} \\
c_k - \text{lower} & c_k \ge \text{upper}
\end{cases}
$$

The metadata splits into three boolean masks: `below_band_indices`,
`in_band_indices`, `above_band_indices`.

```{note}
The two `band_removal_*` variants are kept as separate functions on purpose:
the metadata keys they emit are different, so downstream code can branch on
which one was used.
```

## Slotting an activation into a pipeline

Three places accept `activation`:

```{list-table}
:header-rows: 1

* - Surface
  - How it's passed
* - {func}`frameflow.ff.frame_algorithm`
  - ``ff.frame_algorithm(frame, x, num_iters=N, activation=…)``
* - {func}`frameflow.ff.frame_algorithm_on_vector` /
    {func}`frameflow.ff.frame_algorithm_on_coefficients`
  - same kwargs as above; pass `activation=…` to either named variant.
* - {class}`~frameflow.pipeline.entrypoints.VectorEntrypointStep`
  - ``VectorEntrypointStep("entrypoint", vector=x, activation=…)``
* - {class}`~frameflow.pipeline.entrypoints.CoefficientEntrypointStep`
  - ``CoefficientEntrypointStep("entrypoint", coefficients=c, activation=…)``
* - {class}`~frameflow.pipeline.entrypoints.VectorAndCoefficientEntrypointStep`
  - ``VectorAndCoefficientEntrypointStep("entrypoint", vector=x, coefficients=c, activation=…)``
```

End-to-end with saturation:

```python
import numpy as np
from functools import partial
from frameflow import RandomFrame, simple
from frameflow.activations import saturation

np.random.seed(0)
frame = RandomFrame(8, 32, is_unit=True)
x = np.random.randn(8, 1)
x /= np.linalg.norm(x)

out = ff.frame_algorithm(
    frame,
    x,
    num_iters=30,
    activation=partial(saturation, 0.85),
)
```

After the entrypoint step you'll find the **clipped** coefficients in
`out["extras"]["rhs_coefficients"]` and the resulting fixed RHS in
`out["extras"]["rhs"]`. The trace row for the entrypoint step also stores
the metadata:

```python
pre = out["trace"]["entrypoint"][0]
pre["raw_coefficients"]      # T* x, before saturation
pre["rhs_coefficients"]      # f(T* x), after saturation
pre["activation_metadata"]   # {'saturated_indices': bool mask}
pre["rhs"]                   # T applied to the above
```

This makes activations **fully introspectable**: every clipped index is
recoverable later (for plotting, diagnostics, or replay).

## How activations interact with the iteration

The entrypoint step applies the activation **once**, to the raw
coefficients (either from analysing `vector` in
{class}`~frameflow.pipeline.entrypoints.VectorEntrypointStep` or from
the user-supplied `coefficients` in
{class}`~frameflow.pipeline.entrypoints.CoefficientEntrypointStep`).
The {class}`~frameflow.pipeline.algorithms.FrameAlgorithmStep` that
follows is **affine in `estimate`** — it never re-evaluates the
nonlinearity. Concretely the loop is:

```{math}
\mathrm{rhs} &\;=\; T\, f(T^* x)
\quad\text{(once, in the entrypoint step)} \\
y_{k+1} &\;=\; y_k + \alpha\,(\mathrm{rhs} - S y_k)
\quad\text{(Richardson iteration on } S y = \mathrm{rhs}\text{)}.
```

Because the inner loop is affine in $y$, the convergence analysis of the
frame algorithm transfers verbatim: $y_k \to S^{-1}\,\mathrm{rhs}$ at
the optimal rate $(B-A)/(B+A)$ when $\alpha = 2/(A+B)$. Equivalently,
when the modified coefficient vector is $d$, the limit is the unique
least-squares solution of $T^* y \approx d$.

If you want the iteration itself to re-apply a nonlinearity (e.g. for a
genuine projection-onto-convex-sets scheme), write a custom step rather
than smuggling it into the activation:

```python
from functools import partial
from frameflow.activations import saturation
from frameflow.pipeline import (
    AnalysisStep, SynthesisStep, VectorEntrypointStep,
    RepeatedStep, Sequential,
)

steps = [
    VectorEntrypointStep("entrypoint", vector=x, activation=partial(saturation, 0.85)),
    RepeatedStep(
        Sequential("pocs", (
            AnalysisStep("analysis", coefficient_transform=partial(saturation, 0.85)),
            SynthesisStep("synthesis"),
            # update estimate here with whatever rule you like
        )),
        count=N,
    ),
]
```

({class}`~frameflow.pipeline.steps.AnalysisStep` accepts a
`coefficient_transform` of the same shape as activations.)

## Writing your own activation

The signature is small and the metadata dict is free-form. A minimal
implementation:

```python
import numpy as np

def soft_threshold(lam, vector):
    """ℓ¹-soft threshold (`prox` of λ‖·‖₁)."""
    abs_v = np.abs(vector)
    shrunk = np.maximum(abs_v - lam, 0.0)
    new = np.sign(vector) * shrunk
    return new, {
        "shrinkage": float(lam),
        "active_indices": (new != 0),
    }
```

You can pass it to `ff.frame_algorithm` directly:

```python
from functools import partial
out = ff.frame_algorithm(frame, x, num_iters=40, activation=partial(soft_threshold, 0.05))
```

### Conventions worth following

1. **Metadata keys end in `_indices` for boolean masks.** That makes them
   recognisable in trace rows and consistent with the built-ins.
2. **Always return shape `(m, 1)`** for the coefficients (a column vector).
   Reshape inside your function if needed.
3. **Don't mutate the input.** Activation outputs should be fresh arrays so
   the trace's `raw_coefficients` stays intact.
4. **Cheap is fine; pure is better.** Activations may run many times during
   experimentation; the simpler the better.

## Plotting the effect

The {mod}`frameflow.viz` recovery-stem application has a `stem_quantity`
mode that shows the activated coefficients explicitly:

```python
from frameflow import viz
spec = viz.build_recovery_stem_figure_spec(
    out,
    viz.RecoveryStemFigureConfig(
        stem_quantity="analysis_coefficients",   # shows T* y over iterations
        show_rhs_stems=True,                      # plus rhs_coefficients
    ),
    animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=4.0),
)
viz.MatplotlibBackend().render(spec).save("clipped.gif")
```

In `analysis_coefficients` mode, snapshot 0 is the post-activation
coefficients (`rhs_coefficients`), and subsequent snapshots are
`trace["frame_algorithm"][k]["analysis_coefficients"]`. Saturated indices in
the original measurement stay visible as flat values at the clip level.

## See also

- {doc}`frames` — analysis / synthesis operators and the standard frame
  algorithm.
- {doc}`pipeline-and-context` — `Step`, `Sequential`, custom callables.
- {mod}`frameflow.activations` — module reference.
