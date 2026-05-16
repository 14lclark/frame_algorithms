---
sd_hide_title: false
---

# frameflow

```{epigraph}
Composable frame reconstruction in Python — small enough to read in an afternoon,
flexible enough to splice in your own step.
```

**frameflow** is a Python library for **frame-based signal
reconstruction** in finite-dimensional real or complex Hilbert spaces.
It gives you:

- A {class}`~frameflow.frame.Frame` abstraction (analysis $T^*$ and
  synthesis $T$ operators, the frame operator $S = T T^*$, frame bounds
  computed via SVD, eagerly and lazily cached metrics, several
  constructors). Real and complex frames are first-class.
- A **composable pipeline** of {class}`~frameflow.pipeline.protocols.Step`
  objects sharing one mutable
  {class}`~frameflow.pipeline.context.ReconstructionContext`.
- An **append-only `trace`** plus a per-run **field-level mutation log**, so
  every intermediate is retained for inspection, plotting, and serialization.
- An **easy facade** (
  {mod}`frameflow.reconstruct`: {func}`~frameflow.reconstruct.frame_algorithm`,
  {func}`~frameflow.reconstruct.reconstruct`, {func}`~frameflow.reconstruct.plot_recovery_stems`, …
  ) for quick experiments.
- A **backend-agnostic plotting library** ({mod}`frameflow.viz`) that renders
  the same plot description to matplotlib (PNG / GIF / MP4) or bokeh
  (interactive HTML with a snapshot slider).
- Hooks for **activations on coefficients** — model saturating sensors, ReLU
  measurements, band-removal nonlinearities, or anything else that fits
  `(coefficients) -> (new_coefficients, metadata_dict)`.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {octicon}`rocket;1em` Get going in 60 seconds
:link: getting-started
:link-type: doc

Install with `pip`, run your first reconstruction, peek at the trace.
:::

:::{grid-item-card} {octicon}`mortar-board;1em` Read the concepts
:link: frames
:link-type: doc

Frames in finite dimensions, the analysis and synthesis operators,
frame bounds, and the frame algorithm as Richardson iteration on
$S y = \mathrm{rhs}$.
:::

:::{grid-item-card} {octicon}`gear;1em` Build a custom pipeline
:link: pipeline-and-context
:link-type: doc

`Step`, `ReconstructionContext`, `trace`, `extras`, and every built-in step
explained.
:::

:::{grid-item-card} {octicon}`graph;1em` Visualize a run
:link: visualization
:link-type: doc

`FigureSpec`, glyphs, panel composers, and the matplotlib / bokeh backends.
:::

:::{grid-item-card} {octicon}`pulse;1em` Frame metrics
:link: frame-metrics
:link-type: doc

`coherence`, `spark`, `rank`, `welch_bound`, `frame_bounds` — with dot-notation
access and universal caching.
:::

:::{grid-item-card} {octicon}`mirror;1em` Dual frames & derived
:link: dual-frames-and-derived
:link-type: doc

`canonical_dual`, the involution invariant, bidirectional caching, planned
constructors.
:::

:::{grid-item-card} {octicon}`code;1em` Walkthrough notebook
:link: walkthrough
:link-type: doc

End-to-end tour: setup, custom step, activation, mutation log, viz, I/O.
:::

:::{grid-item-card} {octicon}`book;1em` API reference
:link: api/index
:link-type: doc

Every public function and class, generated from the source docstrings.
:::

::::

## The 30-second tour

```python
import numpy as np
import frameflow as ff

rng = np.random.default_rng(0)
frame = ff.RandomFrame(dimension=8, num_frame_vecs=24, is_unit=True, rng=rng)
x = ff.random_unit_vector(8, rng=rng)

out = ff.frame_algorithm(frame, x, num_iters=20)

print(f"final ||x - y|| = {np.linalg.norm(x - out['estimate']):.3e}")
print(f"trace rows for 'frame_algorithm' = {len(out['trace']['frame_algorithm'])}")

ff.plot_recovery_stems(out, "recovery.gif", stem_quantity="signal")
```

That's the whole shape: build a frame, hand it a target, get back a result
dict with arrays + a structured trace, and (optionally) render the trace as a
ready-made animated figure.

## How the pieces fit

```{mermaid}
flowchart LR
    A[Frame] -->|analysis T*| B(coefficients)
    B -->|activation f| C(activated coefficients)
    C -->|synthesis T| D[rhs = T f(T* x)]
    D --> E{FrameAlgorithmStep}
    E -->|y += α rhs - S y| E
    E --> F[estimate]

    subgraph ctx[ReconstructionContext]
        D
        E
        F
        B
    end

    F -.->|trace| T[trace rows]
    F -.->|mutation_log| M[mutation_log rows]
```

The easy facade lives in {mod}`frameflow.reconstruct`; the composable surface
is {mod}`frameflow.pipeline`; the frame layer (operator + metrics + derived)
lives in {mod}`frameflow.frame`; serialization is {mod}`frameflow.io`;
visualization is {mod}`frameflow.viz`.

## Where to go next

```{toctree}
:caption: Tutorials
:maxdepth: 2

getting-started
walkthrough
```

```{toctree}
:caption: Concepts
:maxdepth: 2

frames
frame-metrics
dual-frames-and-derived
pipeline-and-context
activation-functions
tracing-and-mutation-log
saving-and-loading
visualization
```

```{toctree}
:caption: Recipes
:maxdepth: 1

cookbook
devcontainer-plotting
```

```{toctree}
:caption: Reference
:maxdepth: 2

API reference <api/index>
future-work
changelog
```

```{toctree}
:hidden:
:caption: External

GitHub repository <https://github.com/>
```

## Project layout

```text
src/frameflow/         importable package
  ├── __init__.py        re-exports for the friendly API
  ├── reconstruct.py     easy facade + viz wrappers
  ├── frame/             Frame, RandomFrame, ParsevalFrame, metrics, derived
  │   ├── base.py          Frame (frozen, picklable, dot-notation)
  │   ├── construction.py  RandomFrame, ParsevalFrame, random_unit_vector
  │   ├── metrics.py       coherence, spark, frame_bounds, welch_bound, …
  │   └── derived.py       canonical_dual, parseval_complement (stub)
  ├── pipeline/          composable step pipeline
  │   ├── context.py       ReconstructionContext
  │   ├── protocols.py     Step, CoefficientTransform, VectorTransform
  │   ├── steps.py         AnalysisStep, SynthesisStep, …
  │   ├── algorithms.py    FrameAlgorithmStep, CG / Chebyshev stubs
  │   ├── combinators.py   Sequential, RepeatedStep, function_step
  │   ├── builders.py      frame_algorithm_steps
  │   └── runner.py        run()
  ├── activations.py     coefficient activations (real-only)
  ├── linalg.py          as_column, project_onto_subspace, random_unit_vector
  ├── tracing.py         TracingNDArray (per-run mutation auditing)
  ├── io.py              save_run / load_run (.npz + .trace.json)
  └── viz/               backend-agnostic plotting package
       ├── spec.py         FigureSpec, glyphs, panels, layout
       ├── animation.py    AnimationTiming
       ├── panels.py       panel composers
       ├── trace_extract.py
       ├── backends/       matplotlib + bokeh implementations
       └── applications/   recovery_stem.py (domain glue)

docs/                   this site
examples/               numbered scripts + tutorial.ipynb
tests/                  mirror of the source layout
scripts/verify.sh       ruff + mypy + pytest
scripts/build-docs.sh   this docs build
```

## Index

- {ref}`genindex` — every documented name
- {ref}`modindex` — module list
- {ref}`search` — full-text search across the docs and API reference
