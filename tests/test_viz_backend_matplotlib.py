"""Tests for the matplotlib backend rendering a FigureSpec."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt  # noqa: E402

import frameflow as ff  # noqa: E402
from frameflow import viz  # noqa: E402
from frameflow.pipeline import frame_algorithm_steps  # noqa: E402
from frameflow.reconstruct import RunResult  # noqa: E402


def _small_result() -> RunResult:
    rng = np.random.default_rng(0)
    frame = ff.RandomFrame(5, 14, is_unit=True, rng=rng)
    x = rng.standard_normal((5, 1))
    x = x / np.linalg.norm(x)
    return ff.reconstruct(frame, x, frame_algorithm_steps(6, alpha=None))


def test_render_static_figure_no_animation() -> None:
    spec = viz.build_recovery_stem_figure_spec(
        _small_result(), viz.RecoveryStemFigureConfig(show_error_panel=False)
    )
    rendered = viz.MatplotlibBackend().render(spec)
    assert rendered.is_animated is False
    assert "stem" in rendered.axes_by_name
    plt.close(rendered.figure)


def test_render_animation_saves_gif_without_closing(tmp_path: Path) -> None:
    spec = viz.build_recovery_stem_figure_spec(
        _small_result(),
        viz.RecoveryStemFigureConfig(show_legend=False),
        animation=viz.AnimationTiming(
            fps=10.0, first_snapshot_hold_seconds=0.0, body_animation_seconds=1.0
        ),
    )
    rendered = viz.MatplotlibBackend().render(spec)
    out = tmp_path / "stem.gif"
    ret = rendered.save(out)
    assert ret == out.resolve()
    assert out.stat().st_size > 100
    assert plt.fignum_exists(rendered.figure.number)
    # Post-render decoration should be allowed without raising.
    rendered.axes_by_name["stem"].set_facecolor("#fafafa")
    plt.close(rendered.figure)


def test_set_snapshot_updates_artists(tmp_path: Path) -> None:
    spec = viz.build_recovery_stem_figure_spec(
        _small_result(),
        viz.RecoveryStemFigureConfig(show_legend=False),
        animation=viz.AnimationTiming(fps=8.0, body_animation_seconds=1.0),
    )
    rendered = viz.MatplotlibBackend().render(spec)
    rendered.set_snapshot(rendered.num_snapshots - 1)
    png = tmp_path / "still.png"
    rendered.save(png)
    assert png.is_file()
    plt.close(rendered.figure)


def test_save_video_on_static_figure_raises(tmp_path: Path) -> None:
    spec = viz.build_recovery_stem_figure_spec(
        _small_result(), viz.RecoveryStemFigureConfig(show_error_panel=False)
    )
    rendered = viz.MatplotlibBackend().render(spec)
    with pytest.raises(ValueError, match="static figure"):
        rendered.save(tmp_path / "still.gif")
    plt.close(rendered.figure)
