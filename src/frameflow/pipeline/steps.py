"""Basic pipeline steps: analysis, synthesis, vector maps, RHS precompute."""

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
    "PrecomputeRhsStep",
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


@dataclass
class PrecomputeRhsStep:
    """Precompute the fixed RHS ``S(activation(T* target))``.

    Stores ``rhs`` and ``rhs_coefficients`` on ``ctx.extras`` and records
    them to ``trace``.
    """

    name: str
    activation: CoefficientTransform | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        raw = ctx.frame.analysis(as_column(ctx.target))
        coeffs: npt.NDArray[np.floating[Any]]
        if self.activation is None:
            coeffs = raw
            act_meta: dict[str, Any] | None = {}
        else:
            coeffs, act_meta = self.activation(raw)
        rhs = ctx.frame.synthesis(coeffs)
        ctx.extras["rhs_coefficients"] = coeffs
        ctx.extras["rhs"] = rhs
        ctx.record(
            self.name,
            target=ctx.target.copy(),
            rhs=rhs.copy(),
            rhs_coefficients=coeffs.copy(),
            raw_coefficients=raw.copy(),
            activation_metadata=act_meta,
        )
        return ctx
