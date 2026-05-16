# Frame metrics

Every {class}`~frameflow.frame.Frame` exposes a small suite of derived
quantities — both operators (`frame_operator`, `gram_matrix`) and
scalars (`A`, `B`, `welch_bound`, `coherence`, `spark`, `rank`). All
are computed under a single **caching policy** keyed on the frame
instance, so repeated accesses are free and no two callers ever
recompute the same metric.

```{contents}
:local:
:depth: 2
```

## API at a glance

```{list-table}
:header-rows: 1

* - Quantity
  - Access
  - Computed when?
  - Returns
* - Frame operator $S = T T^*$
  - `frame.frame_operator`
  - eager (`Frame.__init__`)
  - `(n, n)` ndarray
* - Gramian $G = T^* T$
  - `frame.gram_matrix`
  - eager
  - `(m, m)` ndarray
* - Frame bounds $(A, B)$
  - `frame.frame_bounds` / `frame.A` / `frame.B`
  - eager (via SVD)
  - tuple of floats
* - Welch bound for coherence (Welch, IEEE TIT 1974)
  - `frame.welch_bound`
  - eager
  - float or `None` (for $m \le n$, the bound is vacuous)
* - Coherence
  - `frame.coherence`
  - lazy (on first access)
  - float
* - Rank
  - `frame.rank`
  - eager for `RandomFrame` ($m \ge n$); lazy otherwise
  - int
* - Rank of a column subset
  - `frame.rank_of_subset([cols])`
  - lazy, per-subset
  - int
* - Spark (decision form is NP-hard)
  - `frame.spark(max_subset_size=...)`
  - lazy
  - int or `None` (if bounded search found nothing)
```

The free-function form in {mod}`frameflow.frame.metrics` is equivalent —
`frame.coherence` calls `frameflow.frame.metrics.coherence(frame)` and
shares the same cache. Methods (e.g. `frame.spark(...)`) are used wherever
a metric takes arguments, so accessing the bare attribute won't accidentally
trigger expensive work.

## Universal caching policy

Every metric in {mod}`frameflow.frame.metrics` follows the same recipe:

1. Look up a key on `frame._metric_cache` — the function name for
   zero-argument metrics, or `(name, frozen_args)` for parameterised ones.
2. Return the cached value if present.
3. Otherwise compute, store, and return.

```python
import frameflow as ff

frame = ff.RandomFrame(5, 12, rng=rng)

# Eager: zero work; just a dict lookup.
S = frame.frame_operator                # cached at __init__

# Lazy: first call computes, subsequent calls are O(1).
c1 = frame.coherence
c2 = frame.coherence                    # same value, same cache slot
assert c1 == c2

# Force a fresh computation:
from frameflow.frame.metrics import coherence
c3 = coherence(frame, recompute=True)   # overwrites the cached entry
```

The cache lives on the frame instance, so different frames have independent
caches. The `Frame` itself is **frozen** — its underlying buffer is
read-only and its structural fields can't be reassigned — but
`_metric_cache` is intentionally mutable so lazy metrics can populate it.

## Custom metrics

Want to add `your_metric(frame)` to the suite? The pattern is three lines:

```python
def kurtosis_of_squared_coherences(frame, *, recompute=False):
    key = "kurtosis_of_squared_coherences"
    cache = frame.metric_cache()
    if not recompute and key in cache:
        return cache[key]
    G = frame.gram_matrix
    m = frame.number_of_frame_vectors
    off = G[~np.eye(m, dtype=bool)]
    val = float(np.mean(np.abs(off) ** 4))
    cache[key] = val
    return val
```

You don't need to touch the `Frame` class. If you want dot-notation access
(`frame.kurtosis_of_squared_coherences`), subclass `Frame` and add a
`@property`. The cache key is the only contract.

## Numerical notes

- **`frame_bounds` uses the SVD of `T`** (`numpy.linalg.svdvals`) rather
  than the eigendecomposition of $T T^*$. Going through the SVD avoids
  squaring the condition number and yields the correct extreme
  eigenvalues of $S$ even when $T$ is badly scaled.
- **`coherence`** normalises Gram off-diagonals by
  $\sqrt{G_{ii}\, G_{jj}}$ (so no extra dot products are needed). For
  unit-norm columns this reduces to the bare off-diagonal magnitude
  $|G_{ij}|$.
- **`spark`** is the smallest $k$ such that some $k$ columns of $T$
  are linearly dependent. By pigeonhole any $\mathrm{rank}(T) + 1$
  columns are dependent, so $\mathrm{spark}(T) \le \mathrm{rank}(T) +
  1$; equality (the maximal possible spark, sometimes phrased as $T$
  having *full Kruskal rank*) holds iff every $\mathrm{rank}(T)$
  columns of $T$ are linearly independent and is generic for random
  frames. Deciding $\mathrm{spark}(T) \le k$ for given $k$ is NP-hard
  in general, so the implementation simply enumerates column subsets in
  size order; pass `max_subset_size` to early-exit once a useful lower
  bound is in hand.

## Complex frames

All metrics in this module are dtype-correct for both real and complex
frames. The analysis adjoint uses `T.conj().T` everywhere, so:

- `frame_operator(F)` is Hermitian whether `F` is real or complex.
- `gram_matrix(F)` is Hermitian.
- `frame_bounds(F)` returns real positive floats (singular values are real).
- `coherence(F)` takes magnitudes (`|G_{ij}|`), so it returns a real float.
- `welch_bound(F)` is dtype-independent (the formula uses only $n$ and $m$).

Construct a complex frame by passing `dtype=np.complex128` (or
`np.complex64`) to {class}`~frameflow.frame.RandomFrame`; the same accessors
work as for real frames. See {doc}`frames` for the conceptual side.

## See also

- {doc}`frames` — conceptual primer on $T$, $T^*$, $S$, frame bounds.
- {doc}`dual-frames-and-derived` — `canonical_dual` and friends.
- {mod}`frameflow.frame.metrics` — the module reference (autogenerated).
