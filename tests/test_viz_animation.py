"""Tests for `frameflow.viz.animation`."""

from __future__ import annotations

import numpy as np
import pytest

from frameflow.viz import animation as anim


def test_repeat_counts_for_animation_basic() -> None:
    rc = anim.repeat_counts_for_animation(
        3,
        first_snapshot_hold_seconds=0.0,
        body_animation_seconds=1.0,
        fps=10,
    )
    np.testing.assert_array_equal(rc, [1, 5, 5])


def test_repeat_counts_for_animation_floor() -> None:
    rc = anim.repeat_counts_for_animation(
        31,
        first_snapshot_hold_seconds=0.0,
        body_animation_seconds=10.0,
        fps=8,
    )
    assert int(rc[0]) == 1
    assert int(rc[1]) == 2
    assert np.all(rc[1:] == 2)


def test_repeat_counts_for_animation_holds_first() -> None:
    rc = anim.repeat_counts_for_animation(
        3,
        first_snapshot_hold_seconds=2.0,
        body_animation_seconds=1.0,
        fps=10,
    )
    assert int(rc[0]) == 20
    assert int(rc[1]) == 5
    assert int(rc[2]) == 5


def test_frame_index_for_each_movie_frame() -> None:
    rc = np.array([2, 1, 3], dtype=np.int64)
    fi = anim.frame_index_for_each_movie_frame(rc)
    np.testing.assert_array_equal(fi, [0, 0, 1, 2, 2, 2])


def test_animation_timing_methods_match_helpers() -> None:
    t = anim.AnimationTiming(fps=10, first_snapshot_hold_seconds=0.0, body_animation_seconds=1.0)
    np.testing.assert_array_equal(t.repeat_counts(3), [1, 5, 5])
    np.testing.assert_array_equal(t.frame_to_snapshot(3), [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    assert t.interval_ms() == 100


def test_repeat_counts_bad_fps() -> None:
    with pytest.raises(ValueError, match="fps"):
        anim.repeat_counts_for_animation(
            3,
            first_snapshot_hold_seconds=0.0,
            body_animation_seconds=1.0,
            fps=0.0,
        )


def test_repeat_counts_bad_body_length() -> None:
    with pytest.raises(ValueError, match="body_animation_seconds"):
        anim.repeat_counts_for_animation(
            3,
            first_snapshot_hold_seconds=0.0,
            body_animation_seconds=0.0,
            fps=10.0,
        )


def test_repeat_counts_bad_num_snapshots() -> None:
    with pytest.raises(ValueError, match="num_snapshots"):
        anim.repeat_counts_for_animation(
            0,
            first_snapshot_hold_seconds=0.0,
            body_animation_seconds=1.0,
            fps=10.0,
        )
