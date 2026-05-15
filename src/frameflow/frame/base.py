"""Base :class:`Frame` class.

A :class:`Frame` is conceptually immutable: once constructed, neither its
underlying ``frame_vectors`` array nor its computed metrics may change. The
underlying NumPy buffer is set read-only via ``setflags(write=False)`` and
``__setattr__`` rejects reassignment of structural fields after ``__init__``.

The class supports both real (``np.floating``) and complex
(``np.complexfloating``) frames. All linear-algebraic operations use
``T.conj().T`` for the analysis adjoint so the same formulae hold in both
cases.

Construction eagerly computes the cheap-and-always-used metrics
(``frame_operator``, ``gram_matrix``, ``frame_bounds``, ``welch_bound``); the
expensive ones (``coherence``, ``spark``, ``canonical_dual``) are computed
lazily on first access. Pass ``compute_eager_metrics=False`` for the
bare-bones constructor on very large frames.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, cast

import numpy as np
import numpy.typing as npt

__all__ = ["Frame"]

_logger = logging.getLogger("frameflow")


class Frame:
    """A finite frame stored as a ``(n, m)`` matrix of column vectors.

    Parameters
    ----------
    frame_vectors:
        Shape ``(n, m)`` array of column vectors. ``n`` is the ambient
        vector-space dimension; ``m`` is the number of frame vectors. The
        dtype must be a real or complex floating type. The buffer is set
        read-only.
    compute_eager_metrics:
        If true (the default) compute ``frame_operator``, ``gram_matrix``,
        ``frame_bounds``, and ``welch_bound`` in ``__init__`` and stash them
        in ``_metric_cache``. Set to ``False`` to skip the eager pass on
        very large frames — the metrics will compute lazily on first access.

    Notes
    -----
    A :class:`Frame` is conceptually frozen. In-place writes
    (``frame.frame_vectors[i, j] = ...``) raise ``ValueError`` from NumPy
    because the buffer is read-only. Reassigning structural fields
    (``frame.frame_vectors = ...``) raises ``AttributeError``. The cache
    ``_metric_cache`` remains mutable so lazy metrics can populate it.

    ``frame.frame_vectors`` returns a read-only view of the same buffer (no
    copy). ``frame.is_complex`` tells you whether the dtype is complex.
    """

    _structural_fields: ClassVar[frozenset[str]] = frozenset(
        {"_frame_vectors", "vector_space_dim", "number_of_frame_vectors", "_init_complete"}
    )

    vector_space_dim: int
    number_of_frame_vectors: int
    _frame_vectors: npt.NDArray[Any]
    _metric_cache: dict[Any, Any]
    _init_complete: bool

    def __init__(
        self,
        frame_vectors: npt.NDArray[Any],
        *,
        compute_eager_metrics: bool = True,
    ) -> None:
        self._validate(frame_vectors)
        object.__setattr__(self, "_init_complete", False)
        object.__setattr__(self, "_metric_cache", {})
        object.__setattr__(self, "vector_space_dim", int(frame_vectors.shape[0]))
        object.__setattr__(self, "number_of_frame_vectors", int(frame_vectors.shape[1]))
        arr = np.ascontiguousarray(frame_vectors)
        arr.setflags(write=False)
        object.__setattr__(self, "_frame_vectors", arr)
        if compute_eager_metrics:
            self._populate_eager_metrics()
        object.__setattr__(self, "_init_complete", True)

    @staticmethod
    def _validate(frame_vectors: npt.NDArray[Any]) -> None:
        if not isinstance(frame_vectors, np.ndarray):
            raise ValueError(
                f"frame_vectors must be a numpy.ndarray; got {type(frame_vectors).__name__}"
            )
        if frame_vectors.ndim != 2:
            raise ValueError(
                f"frame_vectors must be 2-D with shape (n, m); got ndim={frame_vectors.ndim}"
            )
        if frame_vectors.size == 0:
            raise ValueError("frame_vectors must be non-empty")
        is_real = np.issubdtype(frame_vectors.dtype, np.floating)
        is_complex = np.issubdtype(frame_vectors.dtype, np.complexfloating)
        if not (is_real or is_complex):
            raise ValueError(
                f"frame_vectors dtype must be real- or complex-floating; got {frame_vectors.dtype}"
            )
        if not np.isfinite(frame_vectors).all():
            raise ValueError("frame_vectors must be finite (no NaN / inf)")

    def _populate_eager_metrics(self) -> None:
        """Compute and cache the always-used metrics.

        Implemented as inline computations here (rather than calling out to
        ``frame.metrics``) to avoid a circular import. The metric functions
        in ``frame/metrics.py`` reuse the same cache keys.
        """
        T = self._frame_vectors
        T_adj = T.conj().T
        S = T @ T_adj
        G = T_adj @ T
        sigma = np.linalg.svdvals(T)
        A = float(sigma.min() ** 2) if sigma.size else 0.0
        B = float(sigma.max() ** 2) if sigma.size else 0.0
        n = self.vector_space_dim
        m = self.number_of_frame_vectors
        if m > n:
            wb: float | None = float(np.sqrt((m - n) / (n * (m - 1))))
        else:
            wb = None
        cache = self._metric_cache
        cache["frame_operator"] = S
        cache["gram_matrix"] = G
        cache["frame_bounds"] = (A, B)
        cache["welch_bound"] = wb

    def __setattr__(self, name: str, value: Any) -> None:
        if name in type(self)._structural_fields and object.__getattribute__(
            self, "_init_complete"
        ):
            raise AttributeError(f"Frame is frozen: cannot reassign {name!r} after __init__")
        object.__setattr__(self, name, value)

    @property
    def frame_vectors(self) -> npt.NDArray[Any]:
        """Read-only view of the underlying ``(n, m)`` matrix.

        The returned array shares memory with the frame's internal buffer
        and has ``writeable=False``. Use ``np.array(frame.frame_vectors)``
        or ``.copy()`` to obtain a writeable copy.
        """
        return self._frame_vectors.view()

    @property
    def is_complex(self) -> bool:
        """True if the frame's dtype is complex-floating."""
        return bool(np.issubdtype(self._frame_vectors.dtype, np.complexfloating))

    @property
    def dtype(self) -> np.dtype[Any]:
        """The dtype of the underlying frame-vectors array."""
        return self._frame_vectors.dtype

    def metric_cache(self) -> dict[Any, Any]:
        """Return the mutable metric cache dict.

        Intended for advanced uses: implementing custom user metrics, or
        manually clearing a cached value.
        """
        return self._metric_cache

    @property
    def frame_operator(self) -> npt.NDArray[Any]:
        """Frame operator ``S = T T*`` (an ``n x n`` matrix). Cached."""
        from frameflow.frame.metrics import frame_operator

        return frame_operator(self)

    @property
    def gram_matrix(self) -> npt.NDArray[Any]:
        """Gramian ``G = T* T`` (an ``m x m`` matrix). Cached."""
        from frameflow.frame.metrics import gram_matrix

        return gram_matrix(self)

    @property
    def frame_bounds(self) -> tuple[float, float]:
        """Frame bounds ``(A, B)``. Cached."""
        from frameflow.frame.metrics import frame_bounds

        return frame_bounds(self)

    @property
    def A(self) -> float:
        """Lower frame bound."""
        return self.frame_bounds[0]

    @property
    def B(self) -> float:
        """Upper frame bound."""
        return self.frame_bounds[1]

    @property
    def welch_bound(self) -> float | None:
        """Welch lower bound on coherence for ``m > n``, else ``None``."""
        from frameflow.frame.metrics import welch_bound

        return welch_bound(self)

    @property
    def coherence(self) -> float:
        """Maximum normalised inner product magnitude. Cached (lazy)."""
        from frameflow.frame.metrics import coherence

        return coherence(self)

    @property
    def rank(self) -> int:
        """Rank of the frame matrix. Cached (lazy by default)."""
        from frameflow.frame.metrics import rank

        return rank(self)

    def spark(self, *, max_subset_size: int | None = None) -> int | None:
        """Spark: minimum number of linearly dependent columns.

        NP-hard in general. Returns ``None`` if ``max_subset_size`` is set
        and no dependent subset is found within that bound. See
        :func:`frameflow.frame.metrics.spark`.
        """
        from frameflow.frame.metrics import spark

        return spark(self, max_subset_size=max_subset_size)

    def rank_of_subset(self, columns: Any) -> int:
        """Rank of the sub-matrix indexed by ``columns``. Cached per subset."""
        from frameflow.frame.metrics import rank_of_subset

        return rank_of_subset(self, columns)

    def analysis(self, vector: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Analysis operator ``T* v``.

        ``vector`` has shape ``(n,)`` or ``(n, 1)``; returns shape ``(m,)``
        or ``(m, 1)`` accordingly.
        """
        return cast(npt.NDArray[Any], self._frame_vectors.conj().T @ vector)

    def synthesis(self, coefficients: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Synthesis operator ``T c``.

        ``coefficients`` has shape ``(m,)`` or ``(m, 1)``; returns shape
        ``(n,)`` or ``(n, 1)`` accordingly.
        """
        return cast(npt.NDArray[Any], self._frame_vectors @ coefficients)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_frame_vectors": np.array(self._frame_vectors, copy=True),
            "vector_space_dim": self.vector_space_dim,
            "number_of_frame_vectors": self.number_of_frame_vectors,
            "_metric_cache": dict(self._metric_cache),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "_init_complete", False)
        arr = state["_frame_vectors"]
        arr.setflags(write=False)
        object.__setattr__(self, "_frame_vectors", arr)
        object.__setattr__(self, "vector_space_dim", state["vector_space_dim"])
        object.__setattr__(self, "number_of_frame_vectors", state["number_of_frame_vectors"])
        object.__setattr__(self, "_metric_cache", dict(state["_metric_cache"]))
        object.__setattr__(self, "_init_complete", True)

    def __repr__(self) -> str:
        kind = "complex" if self.is_complex else "real"
        return (
            f"Frame(n={self.vector_space_dim}, m={self.number_of_frame_vectors}, "
            f"dtype={self._frame_vectors.dtype}, {kind})"
        )
