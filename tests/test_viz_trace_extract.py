"""Tests for `frameflow.viz.trace_extract`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from frameflow.viz import trace_extract as te


def _two_step_trace() -> dict[str, list[dict[str, Any]]]:
    return {
        "frame_algorithm": [
            {
                "estimate_before": np.array([0.0, 0.0]),
                "estimate": np.array([1.0, 0.0]),
                "error": 2.0,
            },
            {
                "estimate_before": np.array([1.0, 0.0]),
                "estimate": np.array([1.0, 2.0]),
                "error": 0.5,
            },
        ]
    }


def test_stack_field_from_trace_without_prepend() -> None:
    trace = _two_step_trace()
    y = te.stack_field_from_trace(trace, step_name="frame_algorithm", key="estimate")
    assert y.shape == (2, 2)
    np.testing.assert_allclose(y[0], [1.0, 0.0])
    np.testing.assert_allclose(y[1], [1.0, 2.0])


def test_stack_field_from_trace_with_prepend() -> None:
    trace = _two_step_trace()
    y = te.stack_field_from_trace(
        trace,
        step_name="frame_algorithm",
        key="estimate",
        prepend_first_row_key="estimate_before",
    )
    assert y.shape == (3, 2)
    np.testing.assert_allclose(y[0], [0.0, 0.0])
    np.testing.assert_allclose(y[1], [1.0, 0.0])
    np.testing.assert_allclose(y[2], [1.0, 2.0])


def test_stack_field_from_trace_missing_step_raises() -> None:
    with pytest.raises(ValueError, match="missing or empty"):
        te.stack_field_from_trace({}, step_name="frame_algorithm", key="estimate")


def test_stack_field_from_trace_missing_key_raises() -> None:
    trace: dict[str, list[dict[str, Any]]] = {"frame_algorithm": [{"foo": np.array([1.0])}]}
    with pytest.raises(KeyError, match="estimate"):
        te.stack_field_from_trace(trace, step_name="frame_algorithm", key="estimate")


def test_field_from_first_row_present() -> None:
    trace = _two_step_trace()
    v = te.field_from_first_row(trace, step_name="frame_algorithm", key="estimate")
    assert v is not None
    np.testing.assert_allclose(v, [1.0, 0.0])


def test_field_from_first_row_absent() -> None:
    assert te.field_from_first_row({}, step_name="frame_algorithm", key="estimate") is None


def test_field_per_step_with_fallback_offset_zero() -> None:
    trace = _two_step_trace()
    out = te.field_per_step_with_fallback(
        trace,
        step_name="frame_algorithm",
        key="error",
        fallback_for_index=lambda j: 99.0,
        num_values=2,
        offset=0,
    )
    np.testing.assert_allclose(out, [2.0, 0.5])


def test_field_per_step_with_fallback_offset_one() -> None:
    trace = _two_step_trace()
    out = te.field_per_step_with_fallback(
        trace,
        step_name="frame_algorithm",
        key="error",
        fallback_for_index=lambda j: 1.25 if j == 0 else 0.0,
        num_values=3,
        offset=1,
    )
    np.testing.assert_allclose(out, [1.25, 2.0, 0.5])


def test_field_per_step_with_fallback_missing_key_uses_fallback() -> None:
    trace: dict[str, list[dict[str, Any]]] = {"step": [{}, {"error": 0.5}]}
    out = te.field_per_step_with_fallback(
        trace,
        step_name="step",
        key="error",
        fallback_for_index=lambda j: float(j) + 7.0,
        num_values=2,
        offset=0,
    )
    np.testing.assert_allclose(out, [7.0, 0.5])


def test_auto_ylim_from_arrays_basic() -> None:
    lo, hi = te.auto_ylim_from_arrays(
        np.array([0.0, 1.0]),
        np.array([-2.0, 0.5]),
        margin=0.0,
    )
    assert lo == pytest.approx(-2.0)
    assert hi == pytest.approx(1.0)


def test_auto_ylim_from_arrays_margin_and_none() -> None:
    lo, hi = te.auto_ylim_from_arrays(None, np.array([0.0, 1.0]), margin=0.1)
    assert lo == pytest.approx(-0.1)
    assert hi == pytest.approx(1.1)


def test_auto_ylim_from_arrays_empty() -> None:
    lo, hi = te.auto_ylim_from_arrays()
    assert (lo, hi) == (-1.0, 1.0)


def test_auto_ylim_from_arrays_degenerate() -> None:
    lo, hi = te.auto_ylim_from_arrays(np.array([3.0, 3.0]), margin=0.0)
    assert lo == pytest.approx(2.0)
    assert hi == pytest.approx(4.0)
