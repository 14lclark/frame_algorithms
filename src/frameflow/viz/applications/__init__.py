"""
High-level applications of the generic plotting library.

Modules here are the only place that touches reconstruction-specific keys
(``estimate``, ``rhs``, ``raw_coefficients``, ``analysis_coefficients``, ...).
They build :class:`~frameflow.viz.spec.FigureSpec` instances from frameflow
pipeline results so callers don't have to wire glyphs by hand for common
plots.
"""
