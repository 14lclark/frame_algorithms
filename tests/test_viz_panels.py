"""Tests for generic panel composers in `frameflow.viz.panels`."""

from __future__ import annotations

import numpy as np
import pytest

from frameflow.viz import (
    GlyphStyle,
    LineGlyph,
    PrefixVectorData,
    SnapshotVectorData,
    StaticVectorData,
    StemGlyph,
    make_growing_trace_panel,
    make_stem_panel,
)


def test_make_stem_panel_collects_glyphs_and_autoscales_ylim() -> None:
    x = np.arange(3, dtype=np.float64)
    ref = StemGlyph(
        StaticVectorData(x=x, y=np.array([1.0, -2.0, 0.5])),
        GlyphStyle(label="ref", color="C0"),
    )
    moving = StemGlyph(
        SnapshotVectorData(x=x, ys=np.array([[0.0, 0.0, 0.0], [3.0, -3.5, 0.0]])),
        GlyphStyle(label="moving", color="C1"),
    )
    panel = make_stem_panel("stem", [ref, moving], title="t", title_includes_snapshot=True)
    assert panel.name == "stem"
    assert panel.title == "t"
    assert panel.title_includes_snapshot is True
    assert len(panel.glyphs) == 2
    assert isinstance(panel.glyphs[0], StemGlyph)
    assert panel.y_lim is not None
    lo, hi = panel.y_lim
    assert lo < -3.5
    assert hi > 3.0


def test_make_stem_panel_respects_explicit_ylim() -> None:
    x = np.arange(2, dtype=np.float64)
    g = StemGlyph(StaticVectorData(x=x, y=np.array([0.0, 0.5])))
    panel = make_stem_panel("s", [g], y_lim=(-10.0, 10.0), auto_ylim=True)
    assert panel.y_lim == (-10.0, 10.0)


def test_make_growing_trace_panel_creates_prefix_line() -> None:
    x = np.arange(4, dtype=np.float64)
    y = np.array([0.5, 0.4, 0.3, 0.2])
    panel = make_growing_trace_panel("err", x_values=x, y_values=y, x_lim=(-0.5, 3.5))
    assert panel.name == "err"
    assert len(panel.glyphs) == 1
    glyph = panel.glyphs[0]
    assert isinstance(glyph, LineGlyph)
    assert isinstance(glyph.data, PrefixVectorData)
    np.testing.assert_allclose(glyph.data.x, x)
    np.testing.assert_allclose(glyph.data.y, y)
    assert panel.x_lim == (-0.5, 3.5)
    assert panel.y_lim is not None


def test_make_growing_trace_panel_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        make_growing_trace_panel(
            "err",
            x_values=np.arange(3, dtype=np.float64),
            y_values=np.arange(4, dtype=np.float64),
        )
