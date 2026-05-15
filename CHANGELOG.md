# Changelog

All notable changes to **frameflow** are documented here. Versions follow
[Semantic Versioning](https://semver.org).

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
PrecomputeRhsFromTargetStep       →  PrecomputeRhsStep
run_pipeline                      →  pipeline.run (also re-exported as ff.run)

# Trace key rename
out["trace"]["standard_frame"]    →  out["trace"]["frame_algorithm"]

# RNG hygiene
np.random.seed(0); np.random.randn(...)   →  rng = np.random.default_rng(0); rng.standard_normal(...)
RandomFrame(..., rng=rng)                 # new kwarg; no global state
random_unit_vector(n, rng=rng)            # new helper, lives in `frameflow.linalg` and `frameflow.frame`
```

### Why `frame_algorithm`?

The standard-frame algorithm (`x_{k+1} = x_k + alpha S^{-1} (rhs - S x_k)`
on the analysis side) is mathematically identical to **Landweber
iteration** in the inverse-problems literature. Both names are in active
use across communities. We picked **`frame_algorithm`** as the canonical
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
