"""Tests for derived frames: canonical_dual identity, bidirectional cache, warnings."""

from __future__ import annotations

import numpy as np
import pytest

import frameflow as ff
from frameflow.frame import Frame, canonical_dual


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_canonical_dual_reconstruction_identity() -> None:
    rng = _rng(0)
    F = ff.RandomFrame(5, 12, rng=rng)
    D = canonical_dual(F)
    x = rng.standard_normal((5, 1))
    recovered = D.synthesis(F.analysis(x))
    np.testing.assert_allclose(recovered, x, atol=1e-10)


def test_canonical_dual_cached_on_source() -> None:
    F = ff.RandomFrame(4, 9, rng=_rng(0))
    D1 = canonical_dual(F)
    D2 = canonical_dual(F)
    assert D1 is D2


def test_canonical_dual_bidirectional_cache_yields_identity() -> None:
    F = ff.RandomFrame(4, 9, rng=_rng(0))
    D = canonical_dual(F)
    assert canonical_dual(D) is F


def test_canonical_dual_does_not_mutate_source() -> None:
    F = ff.RandomFrame(4, 9, rng=_rng(0))
    snapshot = F.frame_vectors.copy()
    _ = canonical_dual(F)
    np.testing.assert_array_equal(F.frame_vectors, snapshot)


def test_canonical_dual_warning_for_ill_conditioned() -> None:
    arr = np.array([[1.0, 1.0 + 1e-16, 0.0], [0.0, 0.0, 1e-12]])
    F = Frame(arr)
    with pytest.warns(RuntimeWarning):
        canonical_dual(F)


def test_canonical_dual_recompute_kwarg_busts_cache() -> None:
    F = ff.RandomFrame(4, 9, rng=_rng(0))
    D = canonical_dual(F)
    D2 = canonical_dual(F, recompute=True)
    np.testing.assert_allclose(D2.frame_vectors, D.frame_vectors, atol=1e-12)
    # the new dual is a different Frame instance (cache is replaced).
    assert canonical_dual(F) is D2


def test_canonical_dual_complex() -> None:
    rng = _rng(0)
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=rng)
    D = canonical_dual(F)
    x = rng.standard_normal((4, 1)) + 1j * rng.standard_normal((4, 1))
    recovered = D.synthesis(F.analysis(x))
    np.testing.assert_allclose(recovered, x, atol=1e-10)
    assert canonical_dual(D) is F
