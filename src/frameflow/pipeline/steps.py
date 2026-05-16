"""Basic pipeline steps: analysis, synthesis, vector maps.

Pipeline seeding (building the algorithm's fixed RHS) lives in
:mod:`frameflow.pipeline.entrypoints` and is enforced as the first
step of every pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from frameflow.linalg import as_column
from frameflow.pipeline.context import ReconstructionContext
from frameflow.pipeline.protocols import CoefficientTransform, VectorTransform

__all__ = [
    "AnalysisStep",
    "SynthesisStep",
    "VectorMapStep",
]


@dataclass
class AnalysisStep:
    """Apply the analysis operator ``T*`` to a chosen vector field.

    Optionally post-process the coefficients (an "activation" on inner
    products).
    """

    name: str
    vector_field: str = "estimate"
    coefficient_transform: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        if self.vector_field not in ("estimate", "target"):
            raise ValueError("vector_field must be 'estimate' or 'target'")
        vec = ctx.estimate if self.vector_field == "estimate" else ctx.target
        if vec is None:
            raise ValueError(f"AnalysisStep needs ctx.{self.vector_field} to be set; got None")
        input_vector = as_column(vec).copy()
        raw = ctx.frame.analysis(input_vector)
        coeffs: npt.NDArray[np.floating[Any]]
        if self.coefficient_transform is None:
            coeffs = raw
            transform_meta: dict[str, Any] | None = {}
        else:
            coeffs, transform_meta = self.coefficient_transform(raw)
        ctx.coefficients = coeffs
        ctx.record(
            self.name,
            input_vector=input_vector,
            raw_coefficients=raw.copy(),
            coefficients=coeffs.copy(),
            transform_metadata=transform_meta,
            vector_field=self.vector_field,
        )
        return ctx


@dataclass
class SynthesisStep:
    """Map ``ctx.coefficients`` through the synthesis operator ``T``."""

    name: str
    store_extras_key: str | None = "last_synthesis"

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        if ctx.coefficients is None:
            raise ValueError("coefficients unset; run AnalysisStep first")
        out = ctx.frame.synthesis(ctx.coefficients)
        if self.store_extras_key is not None:
            ctx.extras[self.store_extras_key] = out
        ctx.record(
            self.name,
            coefficients=ctx.coefficients.copy(),
            synthesis=out.copy(),
        )
        return ctx


@dataclass
class VectorMapStep:
    """Apply an arbitrary transform to ``estimate`` or ``target``."""

    name: str
    vector_field: str
    transform: VectorTransform

    def __post_init__(self) -> None:
        if self.vector_field not in ("estimate", "target"):
            raise ValueError("vector_field must be 'estimate' or 'target'")

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        arr = ctx.estimate if self.vector_field == "estimate" else ctx.target
        if arr is None:
            raise ValueError(f"VectorMapStep needs ctx.{self.vector_field} to be set; got None")
        vector_before = as_column(arr).copy()
        new_arr, meta = self.transform(vector_before)
        if self.vector_field == "estimate":
            ctx.estimate = new_arr
        else:
            ctx.target = new_arr
        ctx.record(
            self.name,
            vector_before=vector_before,
            vector=new_arr.copy(),
            transform_metadata=meta,
        )
        return ctx
