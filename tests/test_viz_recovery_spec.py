"""
Tests for `frameflow.viz.applications.recovery_stem`.

Spec-building only: never touches matplotlib or bokeh, so it runs even on
installs without those packages.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from frameflow.viz import (
    PrefixVectorData,
    RecoveryStemFigureConfig,
    SnapshotVectorData,
    StaticVectorData,
    StemGlyph,
    activation_rhs_vector,
    build_recovery_stem_figure_spec,
    recovery_analysis_coefficient_timeseries,
    recovery_error_timeseries,
    recovery_estimate_timeseries,
)


def _signal_result(num_iters: int = 3) -> dict[str, Any]:
    target = np.array([1.0, 2.0], dtype=np.float64)
    rows = []
    y: np.ndarray[Any, Any] = np.zeros(2, dtype=np.float64)
    for i in range(num_iters):
        prev = y.copy()
        y = (prev + (target - prev) * 0.5).astype(np.float64)
        rows.append(
            {
                "estimate_before": prev,
                "estimate": y.copy(),
                "error": float(np.linalg.norm(target - y)),
                "rhs": target.copy(),
                "analysis_coefficients": np.array([float(i), float(i + 1), float(i + 2)]),
            }
        )
    extras = {"rhs": target.copy(), "rhs_coefficients": np.array([0.5, 2.0, -0.5])}
    pre = [
        {
            "rhs_coefficients": np.array([0.5, 2.0, -0.5]),
            "raw_coefficients": np.array([1.0, 2.0, -0.5]),
        }
    ]
    return {
        "target": target,
        "trace": {
            "frame_algorithm": rows,
            "precompute_rhs": pre,
        },
        "extras": extras,
    }


def test_recovery_estimate_timeseries_prepends_first_estimate_before() -> None:
    res = _signal_result(2)
    y = recovery_estimate_timeseries(res["trace"])
    assert y.shape == (3, 2)


def test_recovery_error_timeseries_with_offset_one() -> None:
    res = _signal_result(2)
    tgt = res["target"]
    y = recovery_estimate_timeseries(res["trace"])
    e = recovery_error_timeseries(res["trace"], tgt, y)
    assert e.shape == (3,)
    assert e[1] == pytest.approx(res["trace"]["frame_algorithm"][0]["error"])
    assert e[2] == pytest.approx(res["trace"]["frame_algorithm"][1]["error"])


def test_recovery_error_timeseries_without_offset() -> None:
    trace: dict[str, list[dict[str, Any]]] = {
        "frame_algorithm": [{"estimate": np.array([1.0, 0.0]), "error": 1.25}]
    }
    y = recovery_estimate_timeseries(trace)
    tgt = np.array([1.0, 2.0])
    e = recovery_error_timeseries(trace, tgt, y)
    assert e.shape == (1,)
    assert e[0] == 1.25


def test_activation_rhs_vector_from_extras() -> None:
    res = _signal_result(2)
    v = activation_rhs_vector(res, res["trace"], target_length=2)
    assert v is not None
    np.testing.assert_allclose(v, res["target"])


def test_activation_rhs_vector_length_mismatch() -> None:
    result: dict[str, Any] = {"extras": {"rhs": np.array([1.0, 2.0, 3.0])}}
    assert activation_rhs_vector(result, {}, target_length=2) is None


def test_recovery_analysis_coefficient_timeseries() -> None:
    trace = {
        "precompute_rhs": [
            {
                "raw_coefficients": np.array([1.0, 2.0]),
                "rhs_coefficients": np.array([0.5, 2.0]),
            }
        ],
        "frame_algorithm": [
            {"analysis_coefficients": np.array([0.1, 0.2])},
            {"analysis_coefficients": np.array([0.3, 0.4])},
        ],
    }
    y, raw = recovery_analysis_coefficient_timeseries(trace)
    assert y.shape == (3, 2)
    np.testing.assert_allclose(raw, [1.0, 2.0])
    np.testing.assert_allclose(y[0], [0.5, 2.0])
    np.testing.assert_allclose(y[1], [0.1, 0.2])
    np.testing.assert_allclose(y[2], [0.3, 0.4])


def test_build_signal_spec_default_two_panels_three_glyphs_with_rhs() -> None:
    res = _signal_result(3)
    spec = build_recovery_stem_figure_spec(res, RecoveryStemFigureConfig(show_rhs_stems=True))
    assert [p.name for p in spec.panels] == ["stem", "error"]
    stem, err = spec.panels
    assert len(stem.glyphs) == 3
    assert isinstance(stem.glyphs[0].data, StaticVectorData)  # target
    assert isinstance(stem.glyphs[1].data, StaticVectorData)  # rhs
    assert isinstance(stem.glyphs[2].data, SnapshotVectorData)  # estimate
    assert spec.num_snapshots == stem.glyphs[2].data.ys.shape[0]
    assert spec.grid.cols == 2
    assert err.glyphs[0].data.__class__ is PrefixVectorData
    assert stem.title_includes_snapshot is True


def test_build_signal_spec_without_rhs() -> None:
    res = _signal_result(2)
    spec = build_recovery_stem_figure_spec(res, RecoveryStemFigureConfig(show_rhs_stems=False))
    stem = spec.panels[0]
    assert len(stem.glyphs) == 2


def test_build_signal_spec_without_error_panel() -> None:
    res = _signal_result(2)
    spec = build_recovery_stem_figure_spec(res, RecoveryStemFigureConfig(show_error_panel=False))
    assert [p.name for p in spec.panels] == ["stem"]
    assert spec.grid.cols == 1


def test_build_coefficient_spec_uses_coefficient_axes() -> None:
    res = _signal_result(2)
    spec = build_recovery_stem_figure_spec(
        res,
        RecoveryStemFigureConfig(stem_quantity="analysis_coefficients", show_rhs_stems=True),
    )
    stem, err = spec.panels
    assert stem.x_label == "coefficient index"
    moving = stem.glyphs[-1]
    assert isinstance(moving, StemGlyph)
    assert isinstance(moving.data, SnapshotVectorData)
    # Snapshot 0 of the moving stem is the activated coefficients.
    np.testing.assert_allclose(
        moving.data.ys[0],
        res["trace"]["precompute_rhs"][0]["rhs_coefficients"],
    )
    # Error series mapped to coefficient timeline length (one extra leading snapshot).
    err_glyph = err.glyphs[0]
    from frameflow.viz import LineGlyph, PrefixVectorData

    assert isinstance(err_glyph, LineGlyph)
    assert isinstance(err_glyph.data, PrefixVectorData)
    assert err_glyph.data.y.size == spec.num_snapshots


def test_build_spec_with_animation_carries_timing() -> None:
    from frameflow.viz import AnimationTiming

    res = _signal_result(2)
    timing = AnimationTiming(fps=5.0, first_snapshot_hold_seconds=0.5, body_animation_seconds=1.0)
    spec = build_recovery_stem_figure_spec(res, animation=timing)
    assert spec.animation is timing


def test_build_spec_unknown_stem_quantity_raises() -> None:
    res = _signal_result(2)
    # assert_never inside the builder protects against StemQuantity values that
    # bypassed static type checking; at runtime that surfaces as AssertionError.
    with pytest.raises(AssertionError):
        build_recovery_stem_figure_spec(
            res,
            RecoveryStemFigureConfig(stem_quantity="garbage"),  # type: ignore[arg-type]
        )
