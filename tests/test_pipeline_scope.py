"""Tests for the per-run pipeline mutation-log slice."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

import frameflow as ff
from frameflow.linalg import as_column
from frameflow.pipeline import (
    ReconstructionContext,
    Step,
    VectorEntrypointStep,
    frame_algorithm_steps,
    run,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_ctx(seed: int) -> tuple[ReconstructionContext, npt.NDArray[np.floating[Any]]]:
    rng = _rng(seed)
    frame = ff.RandomFrame(3, 7, rng=rng)
    target = as_column(rng.standard_normal((3, 1)))
    y0 = np.zeros_like(target)
    ctx = ReconstructionContext(frame=frame, target=None, estimate=y0)
    return ctx, target


def _steps(target: npt.NDArray[np.floating[Any]], num_iters: int) -> list[Step]:
    return frame_algorithm_steps(VectorEntrypointStep("entrypoint", vector=target), num_iters)


def test_pre_run_mutations_excluded_from_slice() -> None:
    ctx, target = _make_ctx(0)
    ctx.estimate[0, 0] = 1.5
    assert len(ctx.mutation_log) == 1
    run(ctx, _steps(target, 3))
    slice_ = ctx.pipeline_mutation_log()
    full = ctx.mutation_log
    assert len(slice_) < len(full)
    assert ctx.pipeline_mutation_log_start == 1


def test_run_internal_mutations_in_slice() -> None:
    ctx, target = _make_ctx(1)
    run(ctx, _steps(target, 3))
    slice_ = ctx.pipeline_mutation_log()
    assigns = [e for e in slice_ if e["field"] == "estimate" and e.get("kind") == "assign"]
    assert len(assigns) == 3


def test_rerun_updates_start_index() -> None:
    ctx, target = _make_ctx(2)
    run(ctx, _steps(target, 2))
    first_start = ctx.pipeline_mutation_log_start
    assert first_start is not None
    first_total = len(ctx.mutation_log)
    run(ctx, _steps(target, 2))
    second_start = ctx.pipeline_mutation_log_start
    assert second_start is not None
    assert second_start == first_total
    assert len(ctx.pipeline_mutation_log()) < len(ctx.mutation_log)
