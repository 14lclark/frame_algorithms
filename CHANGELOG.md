# Changelog

All notable changes to **frameflow** are documented here. Versions follow
[Semantic Versioning](https://semver.org).

## [Unreleased]

### Highlights

- **Pipeline seeding is now an explicit `EntrypointStep`.** Every
  reconstruction pipeline must start with an instance of
  {class}`frameflow.pipeline.entrypoints.EntrypointStep`; the runner
  rejects pipelines that don't. Three built-in subclasses cover the
  common cases:
  - {class}`VectorEntrypointStep` — seed from a known signal-space
    vector (the known-signal path; sets `ctx.target`, records
    `error = ||x - y||` per iteration).
  - {class}`CoefficientEntrypointStep` — seed from pre-measured frame
    coefficients (the coefficient-data path; leaves
    `ctx.target = None`, records `residual_norm = ||rhs - S y||` as the
    convergence diagnostic).
  - {class}`VectorAndCoefficientEntrypointStep` — seed from both a
    target *and* coefficients (the synthetic-experiment path; the
    algorithm iterates on the supplied coefficients, and `error` stays
    well-defined because the target is recorded). Useful for noise
    studies, model-mismatch experiments, and replay from disk.
  All three subclasses emit the same trace-row schema, so downstream
  steps and visualisation code stay agnostic to the chosen path.
- **Three named entrypoints in the facade.**
  `ff.frame_algorithm_on_vector(frame, x, …)`,
  `ff.frame_algorithm_on_coefficients(frame, c, …)`, and
  `ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, …)`. The
  existing `ff.frame_algorithm(frame, input, …)` dispatches between the
  first two based on the leading dimension of `input` (raises
  `ValueError` for ambiguous square frames or mismatched shapes — use
  the named variants in those cases). The
  `frame_algorithm_on_vector_and_coefficients` shape is only reachable
  through its named function (since both inputs are required).
- **`PrecomputeRhsStep` is gone.** Its job — building the RHS — is now
  always done by an `EntrypointStep`. `frame_algorithm_steps` takes a
  pre-built entrypoint as its first argument:
  ```python
  frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), 20)
  ```
- **`make_context` is minimal.** It just builds a context with
  `target=None` and `estimate=y0` (or zeros). All input data flows
  through the entrypoint step.
- **Trace step name.** The first row in the trace is now
  `trace["entrypoint"][0]` (was `trace["precompute_rhs"][0]`). The viz
  config knob is renamed to `entrypoint_step_name`.

### Migration from earlier 0.2.x

```text
# Old facade -> new facade (polymorphic dispatch)
ff.frame_algorithm(frame, x, num_iters=20)             # unchanged for vector input
ff.frame_algorithm(frame, coefficients=c, ...)         # -> ff.frame_algorithm(frame, c, ...)
                                                       # (or ff.frame_algorithm_on_coefficients)

# Old pipeline -> new pipeline
PrecomputeRhsStep("…", activation=…)
   -> VectorEntrypointStep("entrypoint", vector=x, activation=…)
      or CoefficientEntrypointStep("entrypoint", coefficients=c, activation=…)
frame_algorithm_steps(num_iters=20)
   -> frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), num_iters=20)

# Old trace key -> new trace key
out["trace"]["precompute_rhs"][0]   ->   out["trace"]["entrypoint"][0]

# Old viz config knob -> new viz config knob
RecoveryStemFigureConfig(precompute_step_name="precompute_rhs")
   -> RecoveryStemFigureConfig(entrypoint_step_name="entrypoint")
```

## [0.2.0] — 2026-05-15

This release is a **major architectural refactor**. The library is now split
into focused subpackages, the top-level `Frame` class is frozen and
cache-aware, **complex frames are first-class**, and a small `ff.*` facade
sits above a transparent composable pipeline. The viz package is unchanged
in spirit and remains backend-agnostic.

### Highlights

- **Frame class is now frozen and cache-aware.** Cheap-and-always-used
  metrics (`frame_operator`, `gram_matrix`, `frame_bounds`, `welch_bound`)
  are computed eagerly in `__init__` and stashed in `_metric_cache`.
  Expensive ones (`coherence`, `spark`, `rank`) compute lazily on first
  access. All cached values survive pickle round-trips.
- **Dot-notation metric access.** `frame.coherence`, `frame.A`,
  `frame.welch_bound`, `frame.frame_operator`, … alongside the
  function-form `coherence(frame)` for users who prefer it.
- **Canonical dual with bidirectional caching.** `canonical_dual(F)` is
  cached on `F`, and the resulting dual is pre-seeded with `F` as *its*
  canonical dual — so `canonical_dual(canonical_dual(F)) is F`.
- **First-class real and complex frames.** `RandomFrame(..., dtype=np.complex128)`
  draws a properly-scaled standard complex Gaussian; every linear-algebra
  routine uses `T.conj().T` for the adjoint.
- **Two-tier API.** `frameflow.reconstruct` is the easy facade
  (`ff.frame_algorithm`, `ff.reconstruct`, plus `plot_*` wrappers).
  `frameflow.pipeline` is the composable pipeline you can splice into.
  The facade is a thin shim — same trace, same context, same steps.
- **Scoped mutation logs.** `ReconstructionContext.pipeline_mutation_log()`
  returns only the events from the most recent `run()` call. The
  unscoped, history-of-everything `mutation_log` is still there.
- **Production polish.** Numerical stability via SVD (`frame_bounds`) and
  QR (`project_onto_subspace`); input validation rejects NaN/inf and
  non-floating dtypes; pickle round-trip restores write-protection and
  the metric cache; `__all__` is declared on every public module; the
  `RandomFrame` and `random_unit_vector` constructors accept
  `rng: np.random.Generator` and **never touch the global RNG**.

### Migration cheat sheet

```text
# Module rename
frameflow.simple                  →  frameflow.reconstruct   (or `import frameflow as ff`)
frameflow.activation_functions    →  frameflow.activations
frameflow.tracing_ndarray         →  frameflow.tracing
frameflow.reconstruction_pipeline →  frameflow.pipeline
frameflow.pipelines               →  frameflow.pipeline.builders
frameflow.frame                   →  frameflow.frame  (now a subpackage)
                                     submodules: base, construction, metrics, derived

# Function / class rename
simple.standard_frame             →  ff.frame_algorithm
simple.run                        →  ff.reconstruct
simple.get_errors                 →  ff.get_errors
simple.function_step              →  pipeline.function_step (also re-exported as ff.function_step)
standard_frame_steps              →  frame_algorithm_steps
StandardFrameUpdateStep           →  FrameAlgorithmStep
PrecomputeRhsFromTargetStep       →  PrecomputeRhsStep (removed in next release; see Unreleased)
run_pipeline                      →  pipeline.run (also re-exported as ff.run)

# Trace key rename
out["trace"]["standard_frame"]    →  out["trace"]["frame_algorithm"]

# RNG hygiene
np.random.seed(0); np.random.randn(...)   →  rng = np.random.default_rng(0); rng.standard_normal(...)
RandomFrame(..., rng=rng)                 # new kwarg; no global state
random_unit_vector(n, rng=rng)            # new helper, lives in `frameflow.linalg` and `frameflow.frame`
```

### Why `frame_algorithm`?

The standard frame algorithm
(`y_{k+1} = y_k + alpha (rhs - S y_k)`, the Richardson iteration on the
symmetric positive-definite system `S y = rhs`) is the same recursion
known in the inverse-problems literature as the **Landweber iteration**
(applied to the normal equation of `T`). Both names are in active use
across communities. We picked **`frame_algorithm`** as the canonical
in-code name because:

1. It avoids overloading the word "Landweber" with a specific frame-theory
   reading.
2. It reads correctly in trace keys (`out["trace"]["frame_algorithm"]`)
   regardless of the user's home community.
3. Docs and prose still mention "Landweber iteration" so the rename does
   not orphan papers and textbooks that use that name.

### Caching philosophy

Every deterministic function of a `Frame` is cached on the frame instance
on first call (or eagerly in `__init__` for the cheap ones). The cache is
keyed by the function name for zero-argument metrics and by
`(name, *frozen_args)` for parameterised ones. Pass `recompute=True` to
any metric function to force a refresh.

For mathematically idempotent constructions like `canonical_dual`, the
cache is **bidirectional**: computing the dual seeds the dual's cache with
the source frame, so `canonical_dual(canonical_dual(F)) is F`.

### New documentation

- `docs/frame-metrics.md` — the metric catalogue + caching policy + how to
  add a custom metric.
- `docs/dual-frames-and-derived.md` — `canonical_dual` deep-dive and the
  derived-frame caching contract.
- `docs/future-work.md` — deliberately deferred items (ETF constructors,
  GPU backends, complex-aware activations, RTD hosting, …).

### Breaking changes (no shims)

- All renames above are hard cutovers. There is **no** compatibility shim
  module. The intent is to keep `frameflow` searchable and free of
  multiple-names-for-one-thing footguns.
- The old `frame.py` single-file module is gone — `frameflow.frame` is now
  a subpackage. `from frameflow import Frame, RandomFrame` continues to
  work via the top-level re-exports.
- Built-in activation functions now raise `TypeError` on complex-valued
  coefficient arrays. The complex-aware activation library is on the
  roadmap (see `docs/future-work.md`).

## [0.1.0] — 2026-04

Initial release. Single-file `frame.py`, `simple.py` facade,
`reconstruction_pipeline.py` and `pipelines.py` for the composable side.
Real-valued frames only. Backend-agnostic `frameflow.viz` with
matplotlib + bokeh.
