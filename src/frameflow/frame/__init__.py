"""Frame abstractions: base ``Frame``, constructors, metrics, and derived frames."""

from __future__ import annotations

from frameflow.frame.base import Frame
from frameflow.frame.construction import ParsevalFrame, RandomFrame, random_unit_vector
from frameflow.frame.derived import canonical_dual
from frameflow.frame.metrics import (
    coherence,
    frame_bounds,
    frame_operator,
    gram_matrix,
    rank,
    rank_of_subset,
    spark,
    welch_bound,
)

__all__ = [
    "Frame",
    "ParsevalFrame",
    "RandomFrame",
    "canonical_dual",
    "coherence",
    "frame_bounds",
    "frame_operator",
    "gram_matrix",
    "rank",
    "rank_of_subset",
    "random_unit_vector",
    "spark",
    "welch_bound",
]
