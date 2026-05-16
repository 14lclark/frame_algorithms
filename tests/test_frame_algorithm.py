"""Tests for the standard frame algorithm via the new reconstruct facade."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import frameflow as ff
from frameflow.io import load_run, save_run
from frameflow.linalg import as_column
from frameflow.pipeline import (
    FrameAlgorithmStep,
    ReconstructionContext,
    VectorEntrypointStep,
    frame_algorithm_steps,
    run,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_frame_algorithm_trace_and_rhs() -> None:
    rng = _rng(0)
    frame = ff.RandomFrame(5, 12, rng=rng)
    x = rng.standard_normal((5, 1))
    x = x / np.linalg.norm(x)
    out = ff.frame_algorithm(frame, x, num_iters=8)
    assert "entrypoint" in out["trace"]
    assert "frame_algorithm" in out["trace"]
    assert len(out["trace"]["frame_algorithm"]) == 8
    sf0 = out["trace"]["frame_algorithm"][0]
    for key in (
        "estimate_before",
        "analysis_coefficients",
        "Sy",
        "residual",
        "rhs",
        "estimate",
        "alpha",
        "error",
        "residual_norm",
    ):
        assert key in sf0
    assert "target" in out["trace"]["entrypoint"][0]
    assert "rhs" in out["extras"]
    assert out["extras"]["rhs"].shape == (5, 1)


def test_vector_entrypoint_sets_extras() -> None:
    rng = _rng(1)
    frame = ff.RandomFrame(4, 9, rng=rng)
    target = as_column(rng.standard_normal((4, 1)))
    y0 = np.zeros_like(target)
    ctx = ReconstructionContext(frame=frame, target=None, estimate=y0)
    step = VectorEntrypointStep("entrypoint", vector=target)
    step(ctx)
    assert "rhs" in ctx.extras
    assert "rhs_coefficients" in ctx.extras
    assert ctx.target is not None


def test_pipeline_run_matches_facade() -> None:
    rng = _rng(2)
    frame = ff.RandomFrame(6, 14, rng=rng)
    x = rng.standard_normal((6, 1))
    x = x / np.linalg.norm(x)
    steps = frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), 7, alpha=None)
    a = ff.reconstruct(frame, steps)
    b = ff.frame_algorithm(frame, x, num_iters=7, alpha=None)
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=0, atol=1e-12)


def test_mutation_autotrace_on_estimate() -> None:
    rng = _rng(4)
    frame = ff.RandomFrame(5, 11, rng=rng)
    x = rng.standard_normal((5, 1))
    x = x / np.linalg.norm(x)
    out = ff.frame_algorithm(frame, x, num_iters=6)
    est_events = [
        e for e in out["mutation_log"] if e["field"] == "estimate" and e.get("kind") == "assign"
    ]
    assert len(est_events) == 6
    assert all("prev" in e and "value" in e for e in est_events)
    np.testing.assert_allclose(est_events[-1]["value"], out["estimate"])


def test_inplace_setitem_logged() -> None:
    rng = _rng(6)
    frame = ff.RandomFrame(3, 7, rng=rng)
    x = rng.standard_normal((3, 1))
    ctx = ff.make_context(frame)
    run(ctx, frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), 1))
    n = len(ctx.mutation_log)
    ctx.estimate[0, 0] = 3.14
    assert len(ctx.mutation_log) == n + 1
    assert ctx.mutation_log[-1]["kind"] == "inplace"
    assert ctx.mutation_log[-1]["field"] == "estimate"


def test_inplace_ufunc_out_logged() -> None:
    rng = _rng(7)
    frame = ff.RandomFrame(3, 7, rng=rng)
    x = rng.standard_normal((3, 1))
    ctx = ff.make_context(frame)
    run(ctx, frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=x), 1))
    n = len(ctx.mutation_log)
    np.add(ctx.estimate, 0.5, out=ctx.estimate)
    assert len(ctx.mutation_log) == n + 1
    assert ctx.mutation_log[-1]["kind"] == "inplace"


def test_mutation_autotrace_disabled() -> None:
    rng = _rng(5)
    frame = ff.RandomFrame(4, 9, rng=rng)
    target = as_column(rng.standard_normal((4, 1)))
    ctx = ff.make_context(frame)
    ctx.autotrace_enabled = False
    VectorEntrypointStep("entrypoint", vector=target)(ctx)
    FrameAlgorithmStep("fa", alpha=0.1)(ctx)
    assert ctx.mutation_log == []


def test_save_load_roundtrip(tmp_path: Path) -> None:
    rng = _rng(3)
    frame = ff.RandomFrame(3, 8, rng=rng)
    x = rng.standard_normal((3, 1))
    x = x / np.linalg.norm(x)
    out = ff.frame_algorithm(frame, x, num_iters=2)
    base = tmp_path / "run1"
    save_run(base, out)
    loaded = load_run(base)
    np.testing.assert_allclose(loaded["estimate"], out["estimate"])
    assert loaded["target"] is not None
    assert out["target"] is not None
    np.testing.assert_allclose(loaded["target"], out["target"])
    assert "frame_algorithm" in loaded["trace"]
    ml_out = out["mutation_log"]
    ml_ld = loaded.get("mutation_log", [])
    assert len(ml_ld) == len(ml_out)
    for row_a, row_b in zip(ml_ld, ml_out, strict=True):
        assert row_a["field"] == row_b["field"]
        assert row_a.get("kind") == row_b.get("kind")
        for k in ("value", "prev"):
            va, vb = row_a.get(k), row_b.get(k)
            if va is None and vb is None:
                continue
            assert va is not None
            assert vb is not None
            np.testing.assert_allclose(va, vb)
