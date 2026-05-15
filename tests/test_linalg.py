"""Tests for the small linalg utilities."""

from __future__ import annotations

import numpy as np

from frameflow.linalg import as_column, project_onto_subspace, random_unit_vector


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_as_column_reshapes_1d() -> None:
    v = np.array([1.0, 2.0, 3.0])
    col = as_column(v)
    assert col.shape == (3, 1)


def test_as_column_passes_2d_through() -> None:
    v = np.zeros((4, 1))
    assert as_column(v) is v


def test_projection_onto_orthonormal_basis() -> None:
    basis = np.eye(4)[:, :2]
    v = np.array([1.0, 2.0, 3.0, 4.0])
    p = project_onto_subspace(v, basis)
    np.testing.assert_allclose(p.flatten(), [1.0, 2.0, 0.0, 0.0])


def test_projection_is_idempotent() -> None:
    rng = _rng(0)
    basis = rng.standard_normal((6, 3))
    v = rng.standard_normal((6, 1))
    p1 = project_onto_subspace(v, basis)
    p2 = project_onto_subspace(p1, basis)
    np.testing.assert_allclose(p1, p2, atol=1e-10)


def test_projection_complex() -> None:
    rng = _rng(1)
    basis = rng.standard_normal((5, 2)) + 1j * rng.standard_normal((5, 2))
    v = rng.standard_normal((5, 1)) + 1j * rng.standard_normal((5, 1))
    p1 = project_onto_subspace(v, basis)
    p2 = project_onto_subspace(p1, basis)
    np.testing.assert_allclose(p1, p2, atol=1e-10)


def test_random_unit_vector_is_unit() -> None:
    v = random_unit_vector(5, rng=_rng(0))
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_random_unit_vector_reproducible() -> None:
    a = random_unit_vector(5, rng=_rng(42))
    b = random_unit_vector(5, rng=_rng(42))
    np.testing.assert_array_equal(a, b)


def test_random_unit_vector_complex() -> None:
    v = random_unit_vector(5, dtype=np.complex128, rng=_rng(0))
    assert v.dtype == np.complex128
    assert np.isclose(np.linalg.norm(v), 1.0)
