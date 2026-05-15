# Frames, analysis, and synthesis

This page is the mathematical motivation behind `frameflow`. If you already
know what a frame is and just want code, skip to {doc}`pipeline-and-context`.

```{contents}
:local:
:depth: 2
```

## What is a frame?

A **frame** in a finite-dimensional real Hilbert space $V = \mathbb{R}^n$ is a
collection of vectors $\{\varphi_k\}_{k=1}^m \subset V$ with **stable analysis**:
there exist constants $0 < A \le B < \infty$ (the **frame bounds**) such that

```{math}
:label: frame-condition
A \,\|x\|^2 \;\le\; \sum_{k=1}^m |\langle x,\varphi_k\rangle|^2 \;\le\; B\,\|x\|^2
\qquad \text{for every } x \in V.
```

The lower bound $A>0$ is what makes a frame more than just a spanning set: it
says the **norm of $x$ is controlled by the magnitudes of its inner products
with the frame vectors**, so we can stably invert the analysis map.

A frame with $m = n$ is just an invertible basis. With $m > n$ the frame is
**overcomplete** and reconstruction enjoys natural redundancy and noise
resilience — that's the regime `frameflow` is built around.

```{mermaid}
flowchart LR
    X((x ∈ ℝⁿ)) -->|"T* (analysis)"| C([coefficients c ∈ ℝᵐ])
    C -->|"S (synthesis)"| Y((Sc ∈ ℝⁿ))
    C -.activation.-> Cnl([nonlinear coefficients])
    Cnl -->|S| YN((y ∈ ℝⁿ))
```

## The four operators

Stack the frame vectors into the **synthesis matrix** $T = [\varphi_1\;\cdots\;\varphi_m]$
of shape $(n, m)$. Then:

```{list-table}
:header-rows: 1

* - Name
  - Symbol
  - Shape
  - Meaning
* - **Synthesis**
  - $T : \mathbb{R}^m \to \mathbb{R}^n$
  - $(n, m)$
  - $T c = \sum_k c_k \varphi_k$. In code: {meth}`Frame.synthesis() <frameflow.frame.Frame.synthesis>`.
* - **Analysis**
  - $T^* : \mathbb{R}^n \to \mathbb{R}^m$
  - $(m, n)$
  - $(T^* x)_k = \langle x, \varphi_k \rangle$. In code: {meth}`Frame.analysis() <frameflow.frame.Frame.analysis>`.
* - **Frame operator**
  - $S = T T^*$
  - $(n, n)$
  - Self-adjoint and positive. Eigenvalues fill the interval $[A, B]$.
    In code: {attr}`Frame.frame_operator <frameflow.frame.Frame.frame_operator>`.
* - **Gram operator**
  - $G = T^* T$
  - $(m, m)$
  - Coefficient-space dual; $A$ and $B$ are again its extreme nonzero
    eigenvalues.
```

`frameflow` exposes $T^*$ and $S$ on every {class}`~frameflow.frame.Frame`:

```python
import numpy as np
from frameflow import RandomFrame

frame = RandomFrame(dimension=4, num_frame_vecs=12, is_unit=True)
x = np.random.randn(4, 1)

c = frame.analysis(x)         # T* x, shape (12, 1)
y = frame.synthesis(c)        # S x = T T* x, shape (4, 1)
assert frame.frame_operator.shape == (4, 4)
```

The class never materializes $T$ as a separate Python attribute — it stores
`_frame_vectors` (shape $(n, m)$) and computes $T^* = T^\top$ on the fly. For
runs that revisit the frame thousands of times, that's a wash; if you want to
cache it explicitly, do it in a {class}`~frameflow.reconstruction_pipeline.Step`.

## Frame bounds and the standard-frame algorithm

The eigenvalues of $S$ give the **frame bounds**:

```{math}
A = \lambda_{\min}(S), \qquad B = \lambda_{\max}(S).
```

A frame with $A = B$ is a **tight frame** (and a tight frame with $A=B=1$ is a
**Parseval frame**, the kind we'd love to land in but rarely do for random
designs). For non-tight frames, the **standard frame algorithm** for
reconstructing $x$ from $S x$ is:

```{math}
:label: standard-frame
y_0 = 0,\qquad y_{k+1} = y_k + \alpha\,(S x - S y_k),
\qquad \alpha = \frac{2}{A + B}.
```

This converges geometrically with rate $\rho = \frac{B - A}{B + A} \in [0, 1)$
and is what {class}`~frameflow.reconstruction_pipeline.StandardFrameUpdateStep`
implements. The literature also calls this **Landweber iteration**, especially
when the measurements pass through a nonlinearity (see below). The names refer
to the same iterative gradient step.

### Picking $\alpha$

`StandardFrameUpdateStep(alpha=…)` accepts:

| value | result |
|-------|--------|
| `None` *(default)* | $\alpha = 2 / (A + B)$ — the standard optimal step |
| `"A"`              | $\alpha = 1 / A$ — overshoots; useful for analysis |
| `"B"`              | $\alpha = 1 / B$ — conservative, always stable |
| `float`            | use it verbatim (you take responsibility for stability) |

You can read $A$ and $B$ off a frame as
{attr}`Frame.A <frameflow.frame.Frame.A>` and
{attr}`Frame.B <frameflow.frame.Frame.B>`. They are computed lazily by
{meth}`~frameflow.frame.Frame.calculate_frame_bounds`, which calls
{func}`numpy.linalg.eigvalsh` on the frame operator.

```python
frame.A, frame.B    # (lower_bound, upper_bound)
2.0 / (frame.A + frame.B)  # what the default alpha resolves to
```

## Activations: making the measurements nonlinear

The standard-frame iteration assumes we measure $S x$ exactly. In practice
sensors **saturate**, **threshold**, or **rectify** their inputs. We model
this by inserting a coefficient-space nonlinearity $f$ before re-synthesizing
the target:

```{math}
\text{rhs} = S \bigl( f(T^* x) \bigr),
```

and then iterating $y_{k+1} = y_k + \alpha (\text{rhs} - S T^* y_k)$ exactly
as before. In `frameflow`, $f$ is a
{data}`~frameflow.reconstruction_pipeline.CoefficientTransform` —
`(coefficients) -> (new_coefficients, metadata_dict)` — and the built-ins
(`saturation`, `relu`, `gate`, `band_removal_clip`,
`band_removal_shift`) live in {mod}`frameflow.activation_functions`. See
{doc}`activation-functions` for the full catalogue and how to write your
own.

```{mermaid}
flowchart LR
    X((x)) -->|T*| C0(raw coefficients)
    C0 -->|f activation| C1(modified coefficients)
    C1 -->|S| RHS([rhs in signal space])
    Y0((y = 0)) --> IT
    RHS --> IT[StandardFrameUpdateStep]
    IT -->|y + α residual| IT
    IT --> EST((estimate y))
```

The two halves are decoupled cleanly: the activation lives in the
**precompute** step
({class}`~frameflow.reconstruction_pipeline.PrecomputeRhsFromTargetStep`) that
fixes `rhs` once; the iterations
({class}`~frameflow.reconstruction_pipeline.StandardFrameUpdateStep`) stay
linear in $y$.

## The frames `frameflow` ships

```{list-table}
:header-rows: 1

* - Class
  - What it is
* - {class}`~frameflow.frame.Frame`
  - Generic frame. You supply the $(n, m)$ matrix of vectors. Frame bounds
    are computed by default (set `compute_frame_bounds=False` for very large
    designs).
* - {class}`~frameflow.frame.RandomFrame`
  - Frame of i.i.d.\ Gaussian columns, optionally normalized to unit length.
    The default in examples; great for sanity-checking algorithms because the
    frame bounds concentrate.
* - {class}`~frameflow.frame.ParsevalFrame`
  - Marker subclass for Parseval frames (when you build one, e.g. by
    projecting an orthonormal basis to a subspace). No extra logic yet — the
    standard-frame iteration with $\alpha = 1$ converges in one step on a
    Parseval frame.
```

Building a custom frame is a one-liner:

```python
import numpy as np
from frameflow import Frame

vectors = np.column_stack([np.cos(thetas), np.sin(thetas)])   # shape (2, m)
frame = Frame(vectors)
frame.A, frame.B   # frame bounds of this equiangular tight frame
```

## A quick sanity check

For a Parseval frame, $S = I$ and one update with $\alpha = 1$ recovers $x$
exactly. We can simulate that:

```python
import numpy as np
from frameflow import Frame
from frameflow.reconstruction_pipeline import (
    PrecomputeRhsFromTargetStep,
    StandardFrameUpdateStep,
    ReconstructionContext,
    run_pipeline,
)

# Stack the first 4 columns of an 8x8 identity — they form a Parseval frame
# for R^4 (projection of an ONB).
T = np.eye(8)[:4, :]            # (4, 8)
frame = Frame(T)

x = np.random.randn(4, 1)
ctx = ReconstructionContext(
    frame=frame, target=x, estimate=np.zeros_like(x)
)
run_pipeline(ctx, [
    PrecomputeRhsFromTargetStep("precompute"),
    StandardFrameUpdateStep("standard_frame", alpha=1.0),
])
np.allclose(ctx.estimate, x)   # True
```

The same code with `alpha=None` and `num_iters=20` recovers $x$ for any
overcomplete frame, modulo numerical precision and any activation you slot
in.

## Further reading

- {doc}`pipeline-and-context` — the `Step` protocol and the rest of the
  reconstruction machinery.
- {doc}`activation-functions` — coefficient nonlinearities, including how to
  write your own.
- {mod}`frameflow.frame` — the module reference; every method and attribute.

For background on frame theory in general, the canonical references are
*Daubechies (1992)* and *Casazza & Kutyniok (2013)*; the standard-frame
algorithm appears in Christensen's introductory textbook on frames.
