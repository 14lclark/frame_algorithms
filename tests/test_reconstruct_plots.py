"""Smoke tests for the high-level plot_* wrappers in reconstruct."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

import frameflow as ff
from frameflow.reconstruct import RunResult


def _result() -> RunResult:
    rng = np.random.default_rng(0)
    frame = ff.RandomFrame(4, 9, rng=rng)
    target = ff.random_unit_vector(4, rng=rng)
    return ff.frame_algorithm(frame, target, num_iters=4)


def test_plot_recovery_stems_smoke(tmp_path: Path) -> None:
    out = _result()
    path = tmp_path / "recovery.png"
    rendered = ff.plot_recovery_stems(
        out,
        str(path),
        stem_quantity="signal",
        animation_seconds=0.2,
    )
    assert path.exists()
    assert hasattr(rendered, "figure")


def test_plot_error_trace_smoke(tmp_path: Path) -> None:
    out = _result()
    path = tmp_path / "errors.png"
    rendered = ff.plot_error_trace(out, str(path), log_y=True)
    assert path.exists()
    assert hasattr(rendered, "figure")


def test_plot_coefficients_smoke(tmp_path: Path) -> None:
    out = _result()
    path = tmp_path / "coefficients.png"
    rendered = ff.plot_coefficients(out, str(path), snapshot_index=-1)
    assert path.exists()
    assert hasattr(rendered, "figure")
