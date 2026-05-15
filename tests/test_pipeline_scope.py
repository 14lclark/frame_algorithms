"""Tests for the per-run pipeline mutation-log slice."""

from __future__ import annotations

import numpy as np

import frameflow as ff
from frameflow.linalg import as_column
from frameflow.pipeline import ReconstructionContext, frame_algorithm_steps, run


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_ctx(seed: int) -> ReconstructionContext:
    rng = _rng(seed)
    frame = ff.RandomFrame(3, 7, rng=rng)
    target = as_column(rng.standard_normal((3, 1)))
    y0 = np.zeros_like(target)
    return ReconstructionContext(frame=frame, target=target, estimate=y0)


def test_pre_run_mutations_excluded_from_slice() -> None:
    ctx = _make_ctx(0)
    ctx.estimate[0, 0] = 1.5
    assert len(ctx.mutation_log) == 1
    run(ctx, frame_algorithm_steps(3))
    slice_ = ctx.pipeline_mutation_log()
    full = ctx.mutation_log
    assert len(slice_) < len(full)
    assert ctx.pipeline_mutation_log_start == 1


def test_run_internal_mutations_in_slice() -> None:
    ctx = _make_ctx(1)
    run(ctx, frame_algorithm_steps(3))
    slice_ = ctx.pipeline_mutation_log()
    # the precompute step doesn't touch tracked fields, but the three
    # frame_algorithm iterations each assign ctx.estimate.
    assigns = [e for e in slice_ if e["field"] == "estimate" and e.get("kind") == "assign"]
    assert len(assigns) == 3


def test_rerun_updates_start_index() -> None:
    ctx = _make_ctx(2)
    run(ctx, frame_algorithm_steps(2))
    first_start = ctx.pipeline_mutation_log_start
    assert first_start is not None
    first_total = len(ctx.mutation_log)
    run(ctx, frame_algorithm_steps(2))
    second_start = ctx.pipeline_mutation_log_start
    assert second_start is not None
    assert second_start == first_total
    assert len(ctx.pipeline_mutation_log()) < len(ctx.mutation_log)
