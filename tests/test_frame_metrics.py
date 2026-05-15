"""Tests for frame metrics: every metric + caching + dot-notation."""

from __future__ import annotations

import numpy as np

import frameflow as ff
from frameflow.frame import (
    Frame,
    coherence,
    frame_bounds,
    frame_operator,
    gram_matrix,
    rank,
    rank_of_subset,
    spark,
    welch_bound,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_frame_operator_eagerly_cached() -> None:
    F = ff.RandomFrame(3, 8, rng=_rng(0))
    assert "frame_operator" in F.metric_cache()
    S = frame_operator(F)
    assert S is F.metric_cache()["frame_operator"]


def test_frame_operator_correctness() -> None:
    arr = np.array([[1.0, 0.0], [0.0, 1.0]])
    F = Frame(arr)
    np.testing.assert_allclose(frame_operator(F), np.eye(2))


def test_gram_matrix_correctness() -> None:
    arr = np.eye(3)
    F = Frame(arr)
    np.testing.assert_allclose(gram_matrix(F), np.eye(3))


def test_frame_bounds_orthonormal_basis() -> None:
    F = Frame(np.eye(4))
    assert F.frame_bounds == (1.0, 1.0)
    assert F.A == 1.0
    assert F.B == 1.0


def test_welch_bound_returns_none_when_m_le_n() -> None:
    F = Frame(np.eye(4))
    assert F.welch_bound is None


def test_welch_bound_value_formula() -> None:
    F = ff.RandomFrame(3, 8, rng=_rng(0))
    n, m = 3, 8
    expected = float(np.sqrt((m - n) / (n * (m - 1))))
    assert F.welch_bound == expected


def test_coherence_in_zero_to_one_for_unit_frame() -> None:
    F = ff.RandomFrame(4, 12, is_unit=True, rng=_rng(0))
    c = F.coherence
    assert 0.0 <= c <= 1.0
    assert "coherence" in F.metric_cache()


def test_coherence_cached_after_first_call() -> None:
    F = ff.RandomFrame(4, 12, rng=_rng(0))
    c1 = coherence(F)
    c2 = coherence(F)
    assert c1 == c2


def test_rank_eager_for_random_frame_when_m_ge_n() -> None:
    F = ff.RandomFrame(4, 12, rng=_rng(0))
    assert F.metric_cache().get("rank") == 4


def test_rank_lazy_for_generic_frame() -> None:
    F = Frame(np.eye(3))
    assert "rank" not in F.metric_cache()
    assert rank(F) == 3
    assert F.metric_cache()["rank"] == 3


def test_rank_of_subset_caches_per_subset() -> None:
    F = ff.RandomFrame(3, 8, rng=_rng(0))
    r = rank_of_subset(F, [0, 1, 2])
    assert r == 3
    assert ("rank_of_subset", (0, 1, 2)) in F.metric_cache()


def test_spark_small_dependent_columns() -> None:
    # two identical columns => spark = 2.
    arr = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    F = Frame(arr)
    assert spark(F) == 2


def test_spark_max_subset_size_early_exit() -> None:
    F = ff.RandomFrame(3, 8, rng=_rng(0))
    s = spark(F, max_subset_size=2)
    # generic random columns are pairwise independent; spark > 2.
    assert s is None


def test_dot_notation_matches_free_functions() -> None:
    F = ff.RandomFrame(3, 8, rng=_rng(0))
    np.testing.assert_array_equal(F.frame_operator, frame_operator(F))
    np.testing.assert_array_equal(F.gram_matrix, gram_matrix(F))
    assert F.frame_bounds == frame_bounds(F)
    assert F.welch_bound == welch_bound(F)
    assert F.coherence == coherence(F)
    assert F.rank == rank(F)


def test_spark_attribute_is_a_method_not_a_property() -> None:
    F = ff.RandomFrame(3, 4, rng=_rng(0))
    method = F.spark
    assert callable(method)
    assert "spark" not in F.metric_cache()
    F.spark()
    assert "spark" in F.metric_cache()
