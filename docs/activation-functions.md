# Activation functions

```{contents}
:local:
:depth: 2
```

`frameflow` lets you model **nonlinear measurements** without changing the
reconstruction code: any callable matching the
{data}`~frameflow.reconstruction_pipeline.CoefficientTransform` signature is a
valid **activation**, and the built-in
{class}`~frameflow.reconstruction_pipeline.PrecomputeRhsFromTargetStep` and
:func:`frameflow.simple.standard_frame` both accept one.

## The contract

```{eval-rst}
.. data:: CoefficientTransform
   :canonical: frameflow.reconstruction_pipeline.CoefficientTransform

   ``Callable[[NDArray], tuple[NDArray, dict[str, Any]]]``

   A function that takes a coefficient vector ``c`` of shape ``(m, 1)`` and
   returns ``(new_coefficients, metadata)``. The metadata dict is appended to
   the trace row and can carry whatever you'd like to log — boolean masks of
   saturated indices, per-coefficient gain, statistics, anything.
```

The signature is **single-argument** so steps can store it as a plain
attribute and call it. For the multi-argument helpers in
{mod}`frameflow.activation_functions`, bind the extra parameters with
{func}`functools.partial`:

```python
from functools import partial
from frameflow.activation_functions import saturation

activation = partial(saturation, 0.85)   # saturation_value = 0.85
```

## Built-in catalogue

All live in {mod}`frameflow.activation_functions`. Each takes the coefficient
vector last so `partial(...)` binds the parameters cleanly.

### `saturation(saturation_value, vector)`

Clip each coefficient by absolute value:

$$
f(c)_k = \mathrm{sign}(c_k)\,\min(|c_k|, v).
$$

Models a sensor that maxes out at a known magnitude (e.g. an
analog-to-digital converter, a saturating analog amplifier).

```python
from frameflow.activation_functions import saturation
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
from frameflow.activation_functions import relu
new, meta = relu(np.zeros((3, 1)), np.array([[-1.0], [0.2], [0.7]]))
# new       = [[0.0], [0.2], [0.7]]
# meta      = {'unbiased_indices': array of bool}
```

### `gate(threshold, vector)`

Hard threshold: drop anything below `threshold`.

```python
from frameflow.activation_functions import gate
new, meta = gate(0.3, np.array([[-1.0], [0.2], [0.7]]))
# new       = [[-1.0], [0.0], [0.7]]
# meta      = {'gated_indices': array of bool}
```

### `band_removal_clip(lower, upper, vector)`

Erase coefficients in the half-open band $[\text{lower}, \text{upper})$ by
clamping them to `lower`. Models an analog band-removal filter that simply
flattens anything inside the band.

```python
from frameflow.activation_functions import band_removal_clip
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
* - {func}`frameflow.simple.standard_frame`
  - ``simple.standard_frame(frame, x, num_iters=N, activation=…)``
* - {func}`frameflow.pipelines.standard_frame_steps`
  - ``standard_frame_steps(N, activation=…)``
* - {class}`~frameflow.reconstruction_pipeline.PrecomputeRhsFromTargetStep`
  - ``PrecomputeRhsFromTargetStep("…", activation=…)``
```

End-to-end with saturation:

```python
import numpy as np
from functools import partial
from frameflow import RandomFrame, simple
from frameflow.activation_functions import saturation

np.random.seed(0)
frame = RandomFrame(8, 32, is_unit=True)
x = np.random.randn(8, 1)
x /= np.linalg.norm(x)

out = simple.standard_frame(
    frame,
    x,
    num_iters=30,
    activation=partial(saturation, 0.85),
)
```

After the precompute step you'll find the **clipped** coefficients in
`out["extras"]["rhs_coefficients"]` and the resulting fixed RHS in
`out["extras"]["rhs"]`. The trace row for the precompute step also stores
the metadata:

```python
pre = out["trace"]["precompute_rhs"][0]
pre["raw_coefficients"]      # T* x, before saturation
pre["rhs_coefficients"]      # f(T* x), after saturation
pre["activation_metadata"]   # {'saturated_indices': bool mask}
pre["rhs"]                   # S of the above
```

This makes activations **fully introspectable**: every clipped index is
recoverable later (for plotting, diagnostics, or replay).

## How activations interact with the iteration

`PrecomputeRhsFromTargetStep` applies the activation **once**, to the target's
analysis coefficients. The {class}`~frameflow.reconstruction_pipeline.StandardFrameUpdateStep`
that follows is **linear in `estimate`** — it never re-evaluates the
nonlinearity. Concretely the loop is:

```{math}
\text{rhs} &= S\, f(T^* x) \quad\text{(once, in the precompute step)} \\
y_{k+1} &= y_k + \alpha\,(\text{rhs} - S T^* y_k) \quad\text{(linear)}.
```

If you want the iteration itself to re-apply a nonlinearity (e.g. for a true
projection-onto-convex-sets scheme), write a custom step rather than smuggling
it into the activation:

```python
from frameflow.reconstruction_pipeline import AnalysisStep, SynthesisStep
from functools import partial
from frameflow.activation_functions import saturation

steps = [
    PrecomputeRhsFromTargetStep("precompute_rhs", activation=partial(saturation, 0.85)),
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

({class}`~frameflow.reconstruction_pipeline.AnalysisStep` accepts a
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

You can pass it to `simple.standard_frame` directly:

```python
from functools import partial
out = simple.standard_frame(frame, x, num_iters=40, activation=partial(soft_threshold, 0.05))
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
`trace["standard_frame"][k]["analysis_coefficients"]`. Saturated indices in
the original measurement stay visible as flat values at the clip level.

## See also

- {doc}`frames` — analysis / synthesis operators and the standard-frame
  iteration.
- {doc}`pipeline-and-context` — `Step`, `Sequential`, custom callables.
- {mod}`frameflow.activation_functions` — module reference.
