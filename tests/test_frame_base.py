"""Tests for the Frame base class: frozenness, validation, pickle, properties."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import frameflow as ff
from frameflow.frame import Frame


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_frame_vectors_is_read_only() -> None:
    F = ff.RandomFrame(3, 7, rng=_rng(0))
    with pytest.raises(ValueError):
        F.frame_vectors[0, 0] = 1.0


def test_frame_vectors_property_returns_view_not_copy() -> None:
    F = ff.RandomFrame(3, 7, rng=_rng(0))
    view = F.frame_vectors
    assert view.base is F._frame_vectors  # noqa: SLF001 — test of internal sharing
    assert not view.flags.writeable


def test_frozen_structural_field_assignment_raises() -> None:
    F = ff.RandomFrame(3, 7, rng=_rng(0))
    with pytest.raises(AttributeError):
        F._frame_vectors = np.zeros((3, 7))  # noqa: SLF001
    with pytest.raises(AttributeError):
        F.vector_space_dim = 99


def test_metric_cache_is_independently_mutable() -> None:
    F = ff.RandomFrame(3, 7, rng=_rng(0))
    cache = F.metric_cache()
    cache["my_metric"] = 42
    assert F.metric_cache()["my_metric"] == 42


def test_validation_rejects_non_2d() -> None:
    with pytest.raises(ValueError):
        Frame(np.zeros((3,)))


def test_validation_rejects_empty() -> None:
    with pytest.raises(ValueError):
        Frame(np.zeros((3, 0)))


def test_validation_rejects_nan() -> None:
    arr = np.zeros((3, 5))
    arr[0, 0] = np.nan
    with pytest.raises(ValueError):
        Frame(arr)


def test_validation_rejects_integer_dtype() -> None:
    with pytest.raises(ValueError):
        Frame(np.zeros((3, 5), dtype=np.int64))


def test_random_frame_is_reproducible_given_rng() -> None:
    a = ff.RandomFrame(4, 9, rng=_rng(42))
    b = ff.RandomFrame(4, 9, rng=_rng(42))
    np.testing.assert_array_equal(a.frame_vectors, b.frame_vectors)


def test_pickle_roundtrip_real() -> None:
    F = ff.RandomFrame(4, 9, rng=_rng(0))
    _ = F.coherence
    F2: Frame = pickle.loads(pickle.dumps(F))
    np.testing.assert_array_equal(F.frame_vectors, F2.frame_vectors)
    assert not F2.frame_vectors.flags.writeable
    assert "coherence" in F2.metric_cache()


def test_pickle_roundtrip_complex() -> None:
    F = ff.RandomFrame(4, 9, dtype=np.complex128, rng=_rng(1))
    F2: Frame = pickle.loads(pickle.dumps(F))
    np.testing.assert_array_equal(F.frame_vectors, F2.frame_vectors)
    assert F2.is_complex


def test_is_complex_property() -> None:
    F_real = ff.RandomFrame(3, 5, rng=_rng(0))
    F_complex = ff.RandomFrame(3, 5, dtype=np.complex128, rng=_rng(0))
    assert not F_real.is_complex
    assert F_complex.is_complex


def test_repr_does_not_compute_metrics() -> None:
    arr = np.eye(3)
    F = Frame(arr, compute_eager_metrics=False)
    text = repr(F)
    assert "Frame" in text
    cache = F.metric_cache()
    assert "coherence" not in cache
    assert "spark" not in cache


def test_compute_eager_metrics_false_skips_population() -> None:
    F = Frame(np.eye(3), compute_eager_metrics=False)
    assert "frame_operator" not in F.metric_cache()
    assert "frame_bounds" not in F.metric_cache()
    assert F.frame_operator.shape == (3, 3)
    assert "frame_operator" in F.metric_cache()


def test_analysis_and_synthesis_shapes() -> None:
    F = ff.RandomFrame(4, 9, rng=_rng(0))
    v = np.ones((4, 1))
    coeffs = F.analysis(v)
    assert coeffs.shape == (9, 1)
    back = F.synthesis(coeffs)
    assert back.shape == (4, 1)
