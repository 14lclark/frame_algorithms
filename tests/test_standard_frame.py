"""Smoke tests for the simple standard-frame API and pipeline invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from frameflow import RandomFrame, simple
from frameflow.io import load_run, save_run
from frameflow.pipelines import standard_frame_steps
from frameflow.reconstruction_pipeline import (
    PrecomputeRhsFromTargetStep,
    ReconstructionContext,
    StandardFrameUpdateStep,
    as_column,
    run_pipeline,
)


def test_standard_frame_trace_and_rhs() -> None:
    np.random.seed(0)
    frame = RandomFrame(5, 12, is_unit=True)
    x = np.random.randn(5, 1)
    x = x / np.linalg.norm(x)
    out = simple.standard_frame(frame, x, num_iters=8)
    assert "precompute_rhs" in out["trace"]
    assert "standard_frame" in out["trace"]
    assert len(out["trace"]["standard_frame"]) == 8
    sf0 = out["trace"]["standard_frame"][0]
    for key in (
        "estimate_before",
        "analysis_coefficients",
        "Sy",
        "residual",
        "rhs",
        "estimate",
        "alpha",
        "error",
    ):
        assert key in sf0
    assert "target" in out["trace"]["precompute_rhs"][0]
    assert "rhs" in out["extras"]
    assert out["extras"]["rhs"].shape == (5, 1)


def test_precompute_rhs_sets_extras() -> None:
    np.random.seed(1)
    frame = RandomFrame(4, 9, is_unit=True)
    target = as_column(np.random.randn(4, 1))
    y0 = np.zeros_like(target)
    ctx = ReconstructionContext(frame=frame, target=target, estimate=y0)
    step = PrecomputeRhsFromTargetStep("pre")
    step(ctx)
    assert "rhs" in ctx.extras
    assert "rhs_coefficients" in ctx.extras


def test_pipelines_run_matches_standard_frame() -> None:
    np.random.seed(2)
    frame = RandomFrame(6, 14, is_unit=True)
    x = np.random.randn(6, 1)
    x = x / np.linalg.norm(x)
    steps = standard_frame_steps(7, alpha=None)
    a = simple.run(frame, x, steps)
    b = simple.standard_frame(frame, x, num_iters=7, alpha=None)
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=0, atol=1e-12)


def test_mutation_autotrace_on_estimate() -> None:
    np.random.seed(4)
    frame = RandomFrame(5, 11, is_unit=True)
    x = np.random.randn(5, 1)
    x = x / np.linalg.norm(x)
    out = simple.standard_frame(frame, x, num_iters=6)
    est_events = [
        e for e in out["mutation_log"] if e["field"] == "estimate" and e.get("kind") == "assign"
    ]
    assert len(est_events) == 6
    assert all("prev" in e and "value" in e for e in est_events)
    np.testing.assert_allclose(est_events[-1]["value"], out["estimate"])


def test_inplace_setitem_logged() -> None:
    np.random.seed(6)
    frame = RandomFrame(3, 7, is_unit=True)
    target = as_column(np.random.randn(3, 1))
    y0 = np.zeros_like(target)
    ctx = ReconstructionContext(frame=frame, target=target, estimate=y0)
    run_pipeline(ctx, standard_frame_steps(1))
    n = len(ctx.mutation_log)
    ctx.estimate[0, 0] = 3.14
    assert len(ctx.mutation_log) == n + 1
    assert ctx.mutation_log[-1]["kind"] == "inplace"
    assert ctx.mutation_log[-1]["field"] == "estimate"


def test_inplace_ufunc_out_logged() -> None:
    np.random.seed(7)
    frame = RandomFrame(3, 7, is_unit=True)
    target = as_column(np.random.randn(3, 1))
    y0 = np.zeros_like(target)
    ctx = ReconstructionContext(frame=frame, target=target, estimate=y0)
    run_pipeline(ctx, standard_frame_steps(1))
    n = len(ctx.mutation_log)
    np.add(ctx.estimate, 0.5, out=ctx.estimate)
    assert len(ctx.mutation_log) == n + 1
    assert ctx.mutation_log[-1]["kind"] == "inplace"


def test_mutation_autotrace_disabled() -> None:
    np.random.seed(5)
    frame = RandomFrame(4, 9, is_unit=True)
    target = as_column(np.random.randn(4, 1))
    y0 = np.zeros_like(target)
    ctx = ReconstructionContext(frame=frame, target=target, estimate=y0)
    ctx.autotrace_enabled = False
    PrecomputeRhsFromTargetStep("pre")(ctx)
    StandardFrameUpdateStep("lb", alpha=0.1)(ctx)
    assert ctx.mutation_log == []


def test_save_load_roundtrip(tmp_path: Path) -> None:
    np.random.seed(3)
    frame = RandomFrame(3, 8, is_unit=True)
    x = np.random.randn(3, 1)
    x = x / np.linalg.norm(x)
    out = simple.standard_frame(frame, x, num_iters=2)
    base = tmp_path / "run1"
    save_run(base, out)
    loaded = load_run(base)
    np.testing.assert_allclose(loaded["estimate"], out["estimate"])
    np.testing.assert_allclose(loaded["target"], out["target"])
    assert "standard_frame" in loaded["trace"]
    ml_out = out["mutation_log"]
    ml_ld = loaded.get("mutation_log", [])
    assert len(ml_ld) == len(ml_out)
    for row_a, row_b in zip(ml_ld, ml_out, strict=True):
        assert row_a["field"] == row_b["field"]
        assert row_a.get("kind") == row_b.get("kind")
        np.testing.assert_allclose(row_a["value"], row_b["value"])
        np.testing.assert_allclose(row_a["prev"], row_b["prev"])
