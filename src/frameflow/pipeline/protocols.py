"""Type aliases and protocols for the pipeline subpackage."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from frameflow.pipeline.context import ReconstructionContext

__all__ = [
    "CoefficientTransform",
    "Step",
    "VectorTransform",
]

CoefficientTransform = Callable[
    [npt.NDArray[np.floating[Any]]],
    tuple[npt.NDArray[np.floating[Any]], dict[str, Any]],
]
"""``(coefficients) -> (modified_coefficients, metadata)``."""

VectorTransform = Callable[
    [npt.NDArray[np.floating[Any]]],
    tuple[npt.NDArray[np.floating[Any]], dict[str, Any]],
]
"""``(vector) -> (modified_vector, metadata)``."""


@runtime_checkable
class Step(Protocol):
    """A labeled pipeline stage.

    Implementations should append **copies** of any arrays they want to
    retain to ``ctx.trace`` via :meth:`ReconstructionContext.record`,
    because the rolling ``ctx`` fields are updated in place for the next
    step.

    For whole-field replacements on ``estimate`` / ``target`` /
    ``coefficients``, :class:`ReconstructionContext` may also append to
    ``mutation_log`` automatically when ``autotrace_enabled`` is true.
    """

    name: str

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext: ...
