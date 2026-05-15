"""Frame constructors and small construction helpers.

All randomised constructors accept an optional ``rng`` (a
:class:`numpy.random.Generator`). No global RNG state is used. Pass
``dtype=np.complex128`` for a complex frame; the default is ``np.float64``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from frameflow.frame.base import Frame

__all__ = ["ParsevalFrame", "RandomFrame", "random_unit_vector"]


def _resolve_rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _draw_gaussian(
    shape: tuple[int, ...],
    *,
    dtype: np.dtype[Any] | type[np.number[Any]],
    rng: np.random.Generator,
) -> npt.NDArray[Any]:
    """Draw an array of i.i.d. standard normal entries with the requested dtype.

    For complex dtypes the result is ``(re + 1j * im) / sqrt(2)`` so that
    each entry has unit variance over the complex plane (the standard
    complex Gaussian convention).
    """
    np_dtype = np.dtype(dtype)
    if np.issubdtype(np_dtype, np.complexfloating):
        real_dtype = np.dtype(np_dtype.char.lower().replace("c", "f"))
        re = rng.standard_normal(size=shape).astype(real_dtype, copy=False)
        im = rng.standard_normal(size=shape).astype(real_dtype, copy=False)
        out: npt.NDArray[Any] = (re + 1j * im) / np.sqrt(2.0)
        return out.astype(np_dtype, copy=False)
    if np.issubdtype(np_dtype, np.floating):
        real_out: npt.NDArray[Any] = rng.standard_normal(size=shape)
        return real_out.astype(np_dtype, copy=False)
    raise ValueError(f"dtype must be real- or complex-floating; got {np_dtype}")


class RandomFrame(Frame):
    """A frame whose vectors are drawn i.i.d. (real or complex) Gaussian.

    Parameters
    ----------
    dimension:
        Ambient vector-space dimension ``n``.
    num_frame_vecs:
        Number of frame vectors ``m``.
    dtype:
        Element dtype. Either a real floating dtype (``np.float32``,
        ``np.float64``) or a complex floating dtype (``np.complex64``,
        ``np.complex128``). Defaults to ``np.float64``.
    is_unit:
        If ``True`` (default), normalise each column to unit (Euclidean
        for real frames, Hermitian for complex) length.
    rng:
        Optional :class:`numpy.random.Generator` for reproducibility. If
        ``None``, :func:`numpy.random.default_rng` is used (no global
        state).
    compute_eager_metrics:
        Forwarded to :class:`Frame`.

    Notes
    -----
    For ``m > n`` the random frame is full-rank with probability one, so
    ``rank`` is seeded eagerly to ``dimension`` (no SVD performed). If you
    pass ``m < n`` the seeded rank value would be wrong, so we fall back
    to letting ``rank`` compute lazily in that case.
    """

    def __init__(
        self,
        dimension: int,
        num_frame_vecs: int,
        *,
        dtype: np.dtype[Any] | type[np.number[Any]] = np.float64,
        is_unit: bool = True,
        rng: np.random.Generator | None = None,
        compute_eager_metrics: bool = True,
    ) -> None:
        generator = _resolve_rng(rng)
        arr = _draw_gaussian((int(dimension), int(num_frame_vecs)), dtype=dtype, rng=generator)
        if is_unit:
            norms = np.linalg.norm(arr, axis=0)
            norms = np.where(norms == 0, 1.0, norms)
            arr = arr / norms
        super().__init__(arr, compute_eager_metrics=compute_eager_metrics)
        if num_frame_vecs >= dimension:
            self._metric_cache["rank"] = int(dimension)


class ParsevalFrame(Frame):
    """Placeholder for Parseval-frame constructors.

    A Parseval frame has frame operator equal to the identity. One easy
    construction is to take the rows of an orthonormal basis for a larger
    ambient space and project them onto a smaller subspace; another is to
    use a tight frame and normalise. Implementations of these constructors
    live in this class in a future release; see ``docs/future-work.md``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "ParsevalFrame constructors are not implemented yet. "
            "See docs/future-work.md for the planned ETF / Parseval-frame library."
        )


# projection of an ONB onto a smaller-dimension subspace is a Parseval frame


def random_unit_vector(
    dimension: int,
    *,
    dtype: np.dtype[Any] | type[np.number[Any]] = np.float64,
    rng: np.random.Generator | None = None,
) -> npt.NDArray[Any]:
    """Draw a random unit vector (column shape ``(n, 1)``).

    Parameters
    ----------
    dimension:
        Length ``n`` of the vector.
    dtype:
        Real or complex floating dtype.
    rng:
        Optional :class:`numpy.random.Generator`. If ``None``, the default
        generator is used.
    """
    generator = _resolve_rng(rng)
    vec = _draw_gaussian((int(dimension), 1), dtype=dtype, rng=generator)
    denom = float(np.linalg.norm(vec))
    if denom == 0.0:
        raise RuntimeError("drew a zero vector; try again with a different rng state")
    return vec / denom
