# Frames, analysis, and synthesis

This page fixes notation and recalls the small amount of frame theory
that the rest of the documentation assumes. Readers already comfortable
with the Duffin–Schaeffer definition can skip ahead to
{doc}`pipeline-and-context`; readers who want a thorough treatment will
find one in Christensen's *An Introduction to Frames and Riesz Bases* or
in Casazza & Kutyniok (eds.), *Finite Frames: Theory and Applications*.

```{contents}
:local:
:depth: 2
```

## What is a frame?

Let $V$ be a finite-dimensional real or complex Hilbert space (we identify
it with $\mathbb{R}^n$ or $\mathbb{C}^n$ throughout). Following Duffin and
Schaeffer (1952), a finite indexed family $\{\varphi_k\}_{k=1}^m \subset V$
is a **frame** for $V$ when there exist constants
$0 < A \le B < \infty$ — the **frame bounds** — such that

```{math}
:label: frame-condition
A \,\|x\|^2 \;\le\; \sum_{k=1}^m |\langle x,\varphi_k\rangle|^2 \;\le\; B\,\|x\|^2
\qquad \text{for every } x \in V.
```

The lower bound $A > 0$ is the substantive hypothesis: it says the
analysis map $x \mapsto (\langle x,\varphi_k\rangle)_k$ is bounded below,
so the $\varphi_k$ both span $V$ and do so *stably* — small perturbations
of the coefficients translate into small perturbations of the
reconstructed vector. In finite dimensions every spanning set is
automatically a frame; the frame bounds quantify *how well-conditioned*
the spanning set is.

When $m = n$, a frame is a basis — and in fact a Riesz basis with Riesz
bounds $(A, B)$. The interesting regime, both in theory and in
`frameflow`, is the **redundant** case $m > n$ (often called
overcomplete in signal processing): redundancy buys robustness to
erasures, quantisation noise, and adversarial perturbations (see e.g.
Goyal, Kovačević & Kelner, *Quantized frame expansions with erasures*,
ACHA 2001).

```{mermaid}
flowchart LR
    X((x ∈ ℝⁿ)) -->|"T* (analysis)"| C([coefficients c ∈ ℝᵐ])
    C -->|"T (synthesis)"| Y((T c ∈ ℝⁿ))
    C -.activation f.-> Cnl([f c ∈ ℝᵐ])
    Cnl -->|T| YN((T f c ∈ ℝⁿ))
```

## The four operators

Stack the frame vectors as the columns of the **synthesis matrix**
$T = [\varphi_1\;\cdots\;\varphi_m]$, of shape $(n, m)$. Throughout
`frameflow` we work with column vectors of shape $(n, 1)$ in the ambient
space and $(m, 1)$ in coefficient space. The four operators induced by
$T$ are:

```{list-table}
:header-rows: 1

* - Name
  - Symbol
  - Shape
  - Meaning
* - **Synthesis**
  - $T : \mathbb{F}^m \to V$
  - $(n, m)$
  - $T c = \sum_k c_k \varphi_k$. In code: {meth}`Frame.synthesis() <frameflow.frame.Frame.synthesis>`.
* - **Analysis** (adjoint of synthesis)
  - $T^* : V \to \mathbb{F}^m$
  - $(m, n)$
  - $(T^* x)_k = \langle x, \varphi_k \rangle$. In code: {meth}`Frame.analysis() <frameflow.frame.Frame.analysis>`.
* - **Frame operator**
  - $S = T T^*$
  - $(n, n)$
  - Self-adjoint and positive definite; spectrum lies in $[A, B]$.
    In code: {attr}`Frame.frame_operator <frameflow.frame.Frame.frame_operator>`.
* - **Gramian**
  - $G = T^* T$
  - $(m, m)$
  - Coefficient-space companion of $S$; shares the nonzero eigenvalues
    of $S$ (and hence $A$ and $B$ as its extreme nonzero eigenvalues).
```

Here $\mathbb{F}$ is $\mathbb{R}$ or $\mathbb{C}$ as appropriate.
`frameflow` exposes $T^*$ and $S$ on every
{class}`~frameflow.frame.Frame`:

```python
import numpy as np
import frameflow as ff

rng = np.random.default_rng(0)
frame = ff.RandomFrame(dimension=4, num_frame_vecs=12, is_unit=True, rng=rng)
x = rng.standard_normal((4, 1))

c = frame.analysis(x)         # T* x, shape (12, 1)
y = frame.synthesis(c)        # T (T* x) = S x, shape (4, 1)
assert frame.frame_operator.shape == (4, 4)
```

The class stores `_frame_vectors` (shape $(n, m)$, read-only) and forms
$T^*$ on the fly via `T.conj().T`, so the same code path is correct for
real and complex frames.

## Frame bounds and the frame algorithm

The frame bounds are the squared extreme singular values of $T$:

```{math}
A = \sigma_{\min}(T)^2, \qquad B = \sigma_{\max}(T)^2.
```

(Computing them via the SVD of $T$ rather than via the eigenvalues of
$S = T T^*$ avoids squaring the condition number.) A frame with $A = B$
is a **tight frame**; a tight frame with $A = B = 1$ is a **Parseval
frame**, equivalently a frame whose frame operator is the identity.

Reconstruction is by inverting the frame operator. Given a frame
$\{\varphi_k\}$ for $V$ and the coefficient vector $c = T^* x$, the
reconstruction problem reduces to the symmetric positive-definite linear
system

```{math}
:label: normal-equation
S y = \mathrm{rhs}, \qquad \mathrm{rhs} = T c \;=\; \sum_k c_k \varphi_k,
```

whose unique solution is $y = x$. The **standard frame algorithm** is
the Richardson iteration for this system: with $y_0 = 0$,

```{math}
:label: frame-algorithm
y_{k+1} \;=\; y_k + \alpha\,\bigl(\mathrm{rhs} - S y_k\bigr),
\qquad 0 < \alpha < \tfrac{2}{B}.
```

Equivalently, it is the (constant-step-size) gradient descent for the
quadratic functional $J(y) = \tfrac{1}{2}\langle Sy, y\rangle - \langle
\mathrm{rhs}, y\rangle$, whose gradient is $\nabla J(y) = Sy - \mathrm{rhs}$.
The error contracts geometrically as

```{math}
\|y_{k+1} - x\|_S \;\le\; \rho(\alpha)\,\|y_k - x\|_S,
\qquad \rho(\alpha) \;=\; \max\!\bigl(|1 - \alpha A|,\,|1 - \alpha B|\bigr),
```

and $\rho(\alpha)$ is minimised at $\alpha = 2/(A + B)$, giving the
optimal asymptotic contraction factor $(B - A)/(B + A)$ — the standard
result for symmetric Richardson iteration; see e.g. Saad,
*Iterative Methods for Sparse Linear Systems*. Daubechies records this
choice as the standard frame algorithm in *Ten Lectures on Wavelets*
(Theorem 3.2.3); a textbook treatment is in Christensen.

In the inverse-problems literature the same recursion, applied to the
normal equation for the analysis operator $T^*$, is known as the
**Landweber iteration** (Engl, Hanke & Neubauer, *Regularization of
Inverse Problems*). The two names describe the same algorithm;
`frameflow` uses `frame_algorithm` for the in-code identifier, threaded
through the API
({func}`~frameflow.reconstruct.frame_algorithm`,
{func}`~frameflow.pipeline.frame_algorithm_steps`,
{class}`~frameflow.pipeline.algorithms.FrameAlgorithmStep`), and points
at "Landweber" in prose so users from either community recognise it.

### Picking $\alpha$

`FrameAlgorithmStep(alpha=…)` accepts:

| value | result |
|-------|--------|
| `None` *(default)* | $\alpha = 2/(A + B)$ — minimises the asymptotic contraction factor |
| `"B"`              | $\alpha = 1/B$ — conservative under-relaxation; always converges |
| `"A"`              | $\alpha = 1/A$ — only convergent when $B/A < 2$; offered for completeness and symmetry |
| `float`            | take the supplied value verbatim (caller is responsible for $0 < \alpha < 2/B$) |

You can read $A$ and $B$ off a frame as
{attr}`Frame.A <frameflow.frame.Frame.A>` and
{attr}`Frame.B <frameflow.frame.Frame.B>`. Both are part of the
**eagerly populated** metric cache: `frame_bounds` is computed in
`Frame.__init__` via SVD, alongside `frame_operator`, `gram_matrix`, and
`welch_bound`.

```python
frame.A, frame.B    # (lower_bound, upper_bound)
2.0 / (frame.A + frame.B)  # what the default alpha resolves to
```

For the full metric suite — `coherence`, `spark`, `rank`, `welch_bound` —
see {doc}`frame-metrics`.

## Activations: making the measurements nonlinear

In the linear setting the right-hand side is $\mathrm{rhs} = T c =
T (T^* x) = S x$. Real sensors **saturate**, **threshold**, or
**rectify** their input; we model this by composing a coefficient-space
nonlinearity $f$ with analysis and replacing $\mathrm{rhs}$ by

```{math}
\mathrm{rhs} \;=\; T\,f(T^* x).
```

The iteration {eq}`frame-algorithm` is then run unchanged against this
fixed right-hand side: applying the nonlinearity *once*, in the
entrypoint, keeps the inner loop affine in $y$ (so the convergence
analysis above transfers verbatim, with $x$ replaced by the unique
least-squares fit $S^{-1}\,\mathrm{rhs}$ to the modified coefficients).
In `frameflow`, $f$ is a
{data}`~frameflow.pipeline.protocols.CoefficientTransform` —
`(coefficients) -> (new_coefficients, metadata_dict)` — and the built-ins
(`saturation`, `relu`, `gate`, `band_removal_clip`,
`band_removal_shift`) live in {mod}`frameflow.activations`. See
{doc}`activation-functions` for the full catalogue and for how to write
your own.

```{mermaid}
flowchart LR
    X((x)) -->|T*| C0(raw coefficients c)
    C0 -->|f activation| C1(modified coefficients f c)
    C1 -->|T| RHS([rhs = T f c in signal space])
    Y0((y_0 = 0)) --> IT
    RHS --> IT[FrameAlgorithmStep]
    IT -->|y + α rhs - S y| IT
    IT --> EST((estimate y))
```

The two halves are decoupled cleanly: the activation lives in the
**entrypoint** step
({class}`~frameflow.pipeline.entrypoints.VectorEntrypointStep` or
{class}`~frameflow.pipeline.entrypoints.CoefficientEntrypointStep`),
which fixes `rhs` once; the iteration
({class}`~frameflow.pipeline.algorithms.FrameAlgorithmStep`) stays
affine in $y$.

```{note}
The built-in activations are **real-only**. They raise `TypeError` on
complex coefficients because their sign / inequality semantics don't
extend naturally. Complex frames can still be used everywhere else; see
{doc}`future-work` for the planned complex-aware activation library.
```

## The frames `frameflow` ships

```{list-table}
:header-rows: 1

* - Class
  - What it is
* - {class}`~frameflow.frame.Frame`
  - A generic frame, constructed from any $(n, m)$ matrix of column
    vectors. Frame bounds, frame operator, and Gramian are populated
    eagerly; pass `compute_eager_metrics=False` to defer them on very
    large designs.
* - {class}`~frameflow.frame.RandomFrame`
  - A matrix of independent Gaussian columns (normalised to unit norm by
    default). Pass `dtype=np.complex128` for a complex frame and `rng=`
    for reproducibility. Used throughout the examples, as random
    matrices in the redundant regime are well-conditioned with high
    probability (the singular values concentrate around the
    Marchenko–Pastur edges before column normalisation).
* - {class}`~frameflow.frame.ParsevalFrame`
  - Placeholder for Parseval-frame constructors (e.g. truncating an
    orthonormal basis of a larger space, or applying $S^{-1/2}$ to a
    given frame). Currently raises `NotImplementedError`; see
    {doc}`future-work`. Recall that for a Parseval frame $S = I$, so
    the frame algorithm with $\alpha = 1$ recovers $x$ in a single
    step.
```

### Complex frames

`Frame.__init__` accepts both real (`np.floating`) and complex
(`np.complexfloating`) dtypes. Construct a complex random frame with
`RandomFrame(n, m, dtype=np.complex128, rng=rng)`, and use
`frame.is_complex` to branch in user code. All frame metrics and the
canonical dual are written in terms of `T.conj().T` and are therefore
correct for both cases. The built-in activations and `viz` backends are
currently real-only — see {doc}`future-work` for the planned
complex-aware extensions.

Building a custom frame is a one-liner — for example, the harmonic
frame of $m$ unit vectors at angles equispaced in $[0, \pi)$ (a tight
frame for $\mathbb{R}^2$, and an equiangular tight frame at $m = 3$):

```python
import numpy as np
from frameflow import Frame

thetas = np.linspace(0, np.pi, m, endpoint=False)
vectors = np.column_stack([np.cos(thetas), np.sin(thetas)]).T   # shape (2, m)
frame = Frame(vectors)
frame.A, frame.B   # = (m/2, m/2): tight, with redundancy m/n = m/2
```

## A quick sanity check

If $S = I$ — i.e. the frame is Parseval — then one Richardson update
with $\alpha = 1$ already gives $y_1 = \mathrm{rhs} = S x = x$. Any
$(n,m)$ synthesis matrix with orthonormal rows has columns forming a
Parseval frame for $\mathbb{F}^n$; the four standard basis vectors of
$\mathbb{R}^4$, padded with four zero columns, are about the simplest
example:

```python
import numpy as np
from frameflow import Frame, make_context
from frameflow.pipeline import (
    FrameAlgorithmStep,
    VectorEntrypointStep,
    run,
)

# Any (n, m) matrix with orthonormal rows is the synthesis matrix of a
# Parseval frame for R^n. Here we take the first 4 rows of the 8x8
# identity, giving columns {e_1, e_2, e_3, e_4, 0, 0, 0, 0}.
T = np.eye(8)[:4, :]            # (4, 8); rows are orthonormal so S = I_4
frame = Frame(T)

rng = np.random.default_rng(0)
x = rng.standard_normal((4, 1))
ctx = make_context(frame)
run(ctx, [
    VectorEntrypointStep("entrypoint", vector=x),
    FrameAlgorithmStep("frame_algorithm", alpha=1.0),
])
np.allclose(ctx.estimate, x)   # True
```

For a non-tight frame, the same code with `alpha=None` and a moderate
`num_iters` recovers $x$ to numerical precision; the convergence rate
$(B - A)/(B + A)$ is the only knob.

## Further reading

- {doc}`pipeline-and-context` — the `Step` protocol and the rest of the
  reconstruction machinery.
- {doc}`activation-functions` — coefficient nonlinearities, including
  how to write your own.
- {mod}`frameflow.frame` — the module reference; every method and
  attribute.

The canonical references for frame theory in finite dimensions are
Christensen, *An Introduction to Frames and Riesz Bases* (Birkhäuser),
and Casazza & Kutyniok (eds.), *Finite Frames: Theory and Applications*
(Birkhäuser). The standard frame algorithm goes back to Duffin and
Schaeffer's foundational paper, *A class of nonharmonic Fourier series*
(Trans. AMS, 1952); the textbook presentation in
Daubechies, *Ten Lectures on Wavelets* (SIAM, 1992, §3.2), is the one
most often cited.
