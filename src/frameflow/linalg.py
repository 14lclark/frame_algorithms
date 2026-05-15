"""Small linear-algebra utilities used by frames, pipelines, and reconstruction.

These helpers are deliberately decoupled from :class:`~frameflow.frame.Frame`
so they can be used on bare arrays.

* :func:`as_column` reshapes a 1-D vector into a column.
* :func:`project_onto_subspace` projects a vector onto the span of a
  collection of basis vectors via a QR decomposition (numerically stable
  for both real and complex inputs).
* :func:`random_unit_vector` is re-exported from
  :mod:`frameflow.frame.construction` so users have one canonical entry
  point for sampling.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from frameflow.frame.construction import random_unit_vector

__all__ = ["as_column", "project_onto_subspace", "random_unit_vector"]


def as_column(vector: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return ``vector`` reshaped to a column ``(n, 1)`` if it is 1-D.

    A 2-D input is returned unchanged. Higher-rank inputs raise
    ``ValueError``.
    """
    if vector.ndim == 1:
        return vector.reshape(-1, 1)
    if vector.ndim == 2:
        return vector
    raise ValueError(f"expected a 1-D or 2-D array; got ndim={vector.ndim}")


def project_onto_subspace(
    vector: npt.NDArray[Any],
    basis_vectors: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Project ``vector`` onto the span of ``basis_vectors``'s columns.

    Uses a QR decomposition: the projector onto ``span(basis_vectors)``
    is ``Q Q*`` where ``Q`` is an orthonormal basis from
    ``np.linalg.qr(basis_vectors)``. This avoids forming
    ``(B* B)^{-1}``, which doubles the condition number.

    Works for both real and complex inputs thanks to ``Q.conj().T``.
    """
    if basis_vectors.ndim != 2:
        raise ValueError(f"basis_vectors must be 2-D ``(n, k)``; got ndim={basis_vectors.ndim}")
    Q, _ = np.linalg.qr(basis_vectors)
    v = as_column(vector)
    coords = Q.conj().T @ v
    return cast(npt.NDArray[Any], Q @ coords)
