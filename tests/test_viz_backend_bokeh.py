"""Tests for the bokeh backend rendering a FigureSpec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("bokeh")

from frameflow import RandomFrame, simple, viz  # noqa: E402
from frameflow.pipelines import standard_frame_steps  # noqa: E402
from frameflow.simple import SimpleRunResult  # noqa: E402


def _small_result() -> SimpleRunResult:
    np.random.seed(1)
    frame = RandomFrame(4, 12, is_unit=True)
    x = np.random.randn(4, 1)
    x = x / np.linalg.norm(x)
    return simple.run(frame, x, standard_frame_steps(5, alpha=None))


def test_render_bokeh_saves_html_with_error_panel(tmp_path: Path) -> None:
    spec = viz.build_recovery_stem_figure_spec(
        _small_result(), viz.RecoveryStemFigureConfig(show_rhs_stems=True)
    )
    rendered = viz.BokehBackend().render(spec)
    out = tmp_path / "stem.html"
    rendered.save(out)
    text = out.read_text(encoding="utf-8")
    assert "Bokeh" in text or "bokeh" in text.lower()
    assert "Reconstruction error" in text
    assert "stem" in rendered.figures_by_name
    assert "error" in rendered.figures_by_name
    assert rendered.snapshot_slider is not None
    # Layout remains usable after save.
    rendered.set_snapshot(rendered.num_snapshots - 1)


def test_render_bokeh_no_error_panel_no_keyword(tmp_path: Path) -> None:
    spec = viz.build_recovery_stem_figure_spec(
        _small_result(),
        viz.RecoveryStemFigureConfig(show_error_panel=False, show_legend=False),
    )
    rendered = viz.BokehBackend().render(spec)
    out = tmp_path / "stem_ne.html"
    rendered.save(out)
    text = out.read_text(encoding="utf-8")
    assert "Reconstruction error" not in text
    assert "error" not in rendered.figures_by_name


def test_set_snapshot_no_slider_is_noop() -> None:
    # Single-snapshot spec produces no slider.
    x = np.arange(3, dtype=np.float64)
    spec = viz.FigureSpec(
        panels=(
            viz.PanelSpec(
                name="solo",
                glyphs=(viz.StemGlyph(viz.StaticVectorData(x=x, y=np.array([1.0, 0.5, -0.5]))),),
            ),
        ),
        num_snapshots=1,
    )
    rendered = viz.BokehBackend().render(spec)
    assert rendered.snapshot_slider is None
    rendered.set_snapshot(0)
