"""Tests for first-class complex-frame support."""

from __future__ import annotations

import numpy as np
import pytest

import frameflow as ff
from frameflow import activations
from frameflow.frame import Frame, canonical_dual


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_complex_random_frame_dtype_and_shape() -> None:
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=_rng(0))
    assert F.is_complex
    assert F.frame_vectors.shape == (4, 9)
    assert F.dtype == np.complex128


def test_complex_unit_norm() -> None:
    F = ff.RandomFrame(4, 9, dtype=np.complex128, is_unit=True, rng=_rng(0))
    norms = np.linalg.norm(F.frame_vectors, axis=0)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_complex_frame_operator_is_hermitian() -> None:
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=_rng(0))
    S = F.frame_operator
    np.testing.assert_allclose(S, S.conj().T, atol=1e-12)


def test_complex_gram_is_hermitian() -> None:
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=_rng(0))
    G = F.gram_matrix
    np.testing.assert_allclose(G, G.conj().T, atol=1e-12)


def test_complex_frame_bounds_real_positive() -> None:
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=_rng(0))
    a, b = F.frame_bounds
    assert isinstance(a, float)
    assert isinstance(b, float)
    assert a > 0
    assert b >= a


def test_complex_canonical_dual_reconstructs() -> None:
    rng = _rng(0)
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=rng)
    D = canonical_dual(F)
    x = rng.standard_normal((4, 1)) + 1j * rng.standard_normal((4, 1))
    recovered = D.synthesis(F.analysis(x))
    np.testing.assert_allclose(recovered, x, atol=1e-10)


def test_activations_reject_complex_coefficients() -> None:
    coeffs = np.array([1.0 + 1j, 2.0 - 0.5j])
    with pytest.raises(TypeError):
        activations.saturation(0.5, coeffs)
    with pytest.raises(TypeError):
        activations.relu(np.zeros_like(coeffs), coeffs)
    with pytest.raises(TypeError):
        activations.gate(0.0, coeffs)
    with pytest.raises(TypeError):
        activations.band_removal_clip(0.0, 1.0, coeffs)
    with pytest.raises(TypeError):
        activations.band_removal_shift(0.0, 1.0, coeffs)


def test_complex_dtype_is_validated() -> None:
    # complex64 is also accepted.
    arr = (np.eye(3) + 1j * np.eye(3)).astype(np.complex64)
    F = Frame(arr)
    assert F.is_complex
