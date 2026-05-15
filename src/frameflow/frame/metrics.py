"""Scalar and operator metrics on a :class:`~frameflow.frame.Frame`.

Every metric in this module obeys the **universal caching policy**: once
computed for a given frame, the value is stored in ``frame._metric_cache``
keyed by the function name (or by ``(name, *frozen_args)`` for
parameterised metrics) and reused on every subsequent call. Pass
``recompute=True`` to force a refresh.

A frame's ``__init__`` may eagerly populate the cheap-and-always-used
entries (``frame_operator``, ``gram_matrix``, ``frame_bounds``,
``welch_bound``) so the first access is a dictionary lookup. The
expensive ones (``coherence``, ``spark``, generic ``rank``) compute on
first call and are cached afterwards.

All linear-algebra formulae use ``T.conj().T`` for the analysis adjoint
so they are correct for both real and complex frames.
"""

from __future__ import annotations

import itertools
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from frameflow.frame.base import Frame

__all__ = [
    "coherence",
    "frame_bounds",
    "frame_operator",
    "gram_matrix",
    "rank",
    "rank_of_subset",
    "spark",
    "welch_bound",
]

_logger = logging.getLogger("frameflow")


def frame_operator(frame: Frame, *, recompute: bool = False) -> npt.NDArray[Any]:
    """Frame operator ``S = T T*``.

    Eagerly cached when the frame is constructed with the default
    ``compute_eager_metrics=True``. Otherwise computed and cached on first
    call.

    Examples
    --------
    >>> import numpy as np
    >>> from frameflow.frame import Frame
    >>> T = np.eye(3)
    >>> S = frame_operator(Frame(T))
    >>> np.allclose(S, np.eye(3))
    True
    """
    cache = frame.metric_cache()
    if not recompute and "frame_operator" in cache:
        return cast(npt.NDArray[Any], cache["frame_operator"])
    T = frame.frame_vectors
    S = cast(npt.NDArray[Any], T @ T.conj().T)
    cache["frame_operator"] = S
    return S


def gram_matrix(frame: Frame, *, recompute: bool = False) -> npt.NDArray[Any]:
    """Gramian ``G = T* T`` (``m x m``).

    Examples
    --------
    >>> import numpy as np
    >>> from frameflow.frame import Frame
    >>> T = np.eye(3)
    >>> np.allclose(gram_matrix(Frame(T)), np.eye(3))
    True
    """
    cache = frame.metric_cache()
    if not recompute and "gram_matrix" in cache:
        return cast(npt.NDArray[Any], cache["gram_matrix"])
    T = frame.frame_vectors
    G = cast(npt.NDArray[Any], T.conj().T @ T)
    cache["gram_matrix"] = G
    return G


def frame_bounds(frame: Frame, *, recompute: bool = False) -> tuple[float, float]:
    """Tight frame bounds ``(A, B)``.

    Computed via the singular values of ``T``: ``A = sigma_min^2``,
    ``B = sigma_max^2``. Going through the SVD of ``T`` (instead of the
    eigenvalues of ``T T*``) avoids squaring the condition number.

    Examples
    --------
    >>> import numpy as np
    >>> from frameflow.frame import Frame
    >>> Frame(np.eye(3)).frame_bounds
    (1.0, 1.0)
    """
    cache = frame.metric_cache()
    if not recompute and "frame_bounds" in cache:
        return cast(tuple[float, float], cache["frame_bounds"])
    T = frame.frame_vectors
    sigma = np.linalg.svdvals(T)
    if sigma.size == 0:
        bounds = (0.0, 0.0)
    else:
        bounds = (float(sigma.min() ** 2), float(sigma.max() ** 2))
    cache["frame_bounds"] = bounds
    return bounds


def welch_bound(frame: Frame, *, recompute: bool = False) -> float | None:
    """Welch lower bound on coherence.

    For ``m > n`` returns ``sqrt((m - n) / (n * (m - 1)))``. For ``m <= n``
    returns ``None`` (the bound is vacuous: an orthonormal basis has
    coherence zero, no nontrivial lower bound).

    The bound holds for both real and complex frames of unit-norm columns,
    and is achieved with equality by equiangular tight frames.

    Examples
    --------
    >>> import numpy as np
    >>> from frameflow.frame import Frame
    >>> wb = welch_bound(Frame(np.eye(3) / np.sqrt(3) * 2))  # m == n
    >>> wb is None
    True
    """
    cache = frame.metric_cache()
    if not recompute and "welch_bound" in cache:
        return cast("float | None", cache["welch_bound"])
    n = frame.vector_space_dim
    m = frame.number_of_frame_vectors
    bound = float(np.sqrt((m - n) / (n * (m - 1)))) if m > n else None
    cache["welch_bound"] = bound
    return bound


def coherence(frame: Frame, *, recompute: bool = False) -> float:
    """Maximum normalised inner-product magnitude over distinct columns.

    Returns ``max_{i != j} |<f_i, f_j>| / (||f_i|| ||f_j||)``. Uses the
    cached Gram matrix when available. The computation is O(m^2).

    For ``m == 1`` returns ``0.0`` (no off-diagonals).
    """
    cache = frame.metric_cache()
    if not recompute and "coherence" in cache:
        return cast(float, cache["coherence"])
    m = frame.number_of_frame_vectors
    if m < 2:
        cache["coherence"] = 0.0
        return 0.0
    G = gram_matrix(frame)
    diag = np.real(np.diag(G))
    norms = np.sqrt(np.maximum(diag, 0.0))
    safe_norms = np.where(norms == 0, 1.0, norms)
    normalised = np.abs(G) / np.outer(safe_norms, safe_norms)
    mask = ~np.eye(m, dtype=bool)
    value = float(normalised[mask].max())
    cache["coherence"] = value
    return value


def rank(frame: Frame, *, recompute: bool = False) -> int:
    """Rank of the frame matrix.

    ``RandomFrame`` constructors that know full rank w.p. 1 seed this
    eagerly; for generic frames it is computed via
    :func:`numpy.linalg.matrix_rank` on first access.
    """
    cache = frame.metric_cache()
    if not recompute and "rank" in cache:
        return int(cache["rank"])
    r = int(np.linalg.matrix_rank(frame.frame_vectors))
    cache["rank"] = r
    return r


def rank_of_subset(frame: Frame, columns: Any, *, recompute: bool = False) -> int:
    """Rank of the sub-matrix indexed by ``columns``. Cached per subset.

    ``columns`` is an iterable of integer indices into ``[0, m)``. The
    cache key is ``("rank_of_subset", tuple(sorted(columns)))``.
    """
    cols = tuple(sorted(int(c) for c in columns))
    cache = frame.metric_cache()
    key = ("rank_of_subset", cols)
    if not recompute and key in cache:
        return int(cache[key])
    if not cols:
        cache[key] = 0
        return 0
    sub = frame.frame_vectors[:, list(cols)]
    r = int(np.linalg.matrix_rank(sub))
    cache[key] = r
    return r


def spark(
    frame: Frame,
    *,
    max_subset_size: int | None = None,
    recompute: bool = False,
) -> int | None:
    """Spark: the smallest number of linearly dependent columns.

    Enumerates column subsets in size order and returns the size of the
    first dependent one. Complexity is combinatorial in ``m`` choose
    ``k``; NP-hard in general. Pass ``max_subset_size`` to bound the
    search; if no dependent subset is found within the bound this returns
    ``None``.

    The unbounded result is cached under ``"spark"``; a bounded search is
    cached under ``("spark", "lim", k)``.
    """
    cache = frame.metric_cache()
    key: Any = "spark" if max_subset_size is None else ("spark", "lim", int(max_subset_size))
    if not recompute and key in cache:
        return cast("int | None", cache[key])
    n = frame.vector_space_dim
    m = frame.number_of_frame_vectors
    upper = m + 1 if max_subset_size is None else min(int(max_subset_size), m) + 1
    upper = min(upper, n + 2)
    if upper >= n + 2:
        _logger.debug(
            "spark: full enumeration up to k=%d on a (n=%d, m=%d) frame may be slow",
            upper - 1,
            n,
            m,
        )
    T = frame.frame_vectors
    for k in range(1, upper):
        for combo in itertools.combinations(range(m), k):
            sub = T[:, list(combo)]
            if np.linalg.matrix_rank(sub) < k:
                cache[key] = k
                return k
    if max_subset_size is None:
        cache[key] = None
        return None
    cache[key] = None
    return None
