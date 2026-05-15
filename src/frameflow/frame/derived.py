"""Frames derived from another frame.

The canonical example is :func:`canonical_dual`. Derived frames obey the
universal caching policy: the result is stored on the source frame's
``_metric_cache``. For mathematically idempotent constructions like
``canonical_dual``, caching is **bidirectional**: computing the dual also
seeds the dual's cache with the source frame, so
``canonical_dual(canonical_dual(F)) is F``.
"""

from __future__ import annotations

import logging
import warnings
from typing import cast

import numpy as np

from frameflow.frame.base import Frame
from frameflow.frame.metrics import frame_operator

__all__ = ["canonical_dual", "parseval_complement"]

_logger = logging.getLogger("frameflow")


def canonical_dual(frame: Frame, *, recompute: bool = False) -> Frame:
    """Canonical dual frame ``{S^{-1} f_i}``.

    Built by solving ``S X = T`` where ``S`` is the frame operator and
    ``T`` is the frame matrix. Issues a :class:`RuntimeWarning` if the
    frame operator is poorly conditioned.

    The result is cached on the source frame under
    ``_metric_cache["canonical_dual"]``. Because the canonical-dual
    operation is an involution
    (``canonical_dual(canonical_dual(F)) = F``), the new dual frame's
    cache is pre-seeded with the source frame, so a second call on the
    dual returns the *exact same* Python object as the original frame.

    Parameters
    ----------
    frame:
        Source frame.
    recompute:
        If true, ignore any cached value and recompute. The fresh result
        replaces the cached entry (and reseeds the dual's back-edge).

    Returns
    -------
    Frame
        A new frame whose columns are the canonical-dual vectors.

    Examples
    --------
    >>> import numpy as np
    >>> from frameflow.frame import Frame
    >>> from frameflow.frame.derived import canonical_dual
    >>> rng = np.random.default_rng(0)
    >>> T = rng.standard_normal((4, 9))
    >>> F = Frame(T)
    >>> D = canonical_dual(F)
    >>> # bidirectional caching: dual-of-dual is the same Python object as F.
    >>> canonical_dual(D) is F
    True
    >>> # reconstruction identity: sum_i <x, f_i> g_i ≈ x
    >>> x = rng.standard_normal((4, 1))
    >>> reconstructed = D.synthesis(F.analysis(x))
    >>> np.allclose(reconstructed, x)
    True
    """
    cache = frame.metric_cache()
    if not recompute and "canonical_dual" in cache:
        return cast(Frame, cache["canonical_dual"])
    S = frame_operator(frame)
    cond = float(np.linalg.cond(S))
    if not np.isfinite(cond) or cond > 1.0 / np.sqrt(np.finfo(S.dtype).eps):
        warnings.warn(
            f"frame operator is poorly conditioned (cond={cond:.3e}); "
            "canonical dual may be inaccurate",
            RuntimeWarning,
            stacklevel=2,
        )
    X = np.linalg.solve(S, frame.frame_vectors)
    dual = Frame(X)
    cache["canonical_dual"] = dual
    dual.metric_cache()["canonical_dual"] = frame
    return dual


def parseval_complement(_frame: Frame) -> Frame:
    """Not implemented yet. See ``docs/future-work.md``."""
    raise NotImplementedError("parseval_complement is not implemented yet; see docs/future-work.md")
