"""Algorithm steps: frame algorithm (Landweber) and stubs for CG / Chebyshev."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from frameflow.linalg import as_column
from frameflow.pipeline.context import ReconstructionContext

__all__ = [
    "ChebyshevStep",
    "ConjugateGradientStep",
    "FrameAlgorithmStep",
]


@dataclass
class FrameAlgorithmStep:
    """One step of the standard frame algorithm.

    Performs the Richardson update
    ``y <- y + alpha * (rhs - S y)``
    on the symmetric positive-definite system ``S y = rhs`` where
    ``S = T T*`` is the frame operator and ``rhs`` is the fixed
    right-hand side built once by the entrypoint step
    (``T c`` for the supplied or computed coefficients ``c``). The same
    iteration is known as the **Landweber iteration** in the
    inverse-problems literature.

    ``alpha`` may be a literal ``float``, ``None`` (defaults to
    ``2 / (A + B)``, the choice that minimises the asymptotic
    contraction factor ``(B - A) / (B + A)``), or the strings ``"A"`` /
    ``"B"`` (``1 / A`` and ``1 / B`` respectively).
    """

    name: str
    alpha: float | str | None = None

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        rhs = ctx.extras.get("rhs")
        if rhs is None:
            raise ValueError(
                "extras['rhs'] missing; the first step of the pipeline must be "
                "an EntrypointStep (e.g. VectorEntrypointStep or "
                "CoefficientEntrypointStep)"
            )
        estimate_before = ctx.estimate.copy()
        analysis_coefficients = ctx.frame.analysis(as_column(ctx.estimate))
        Sy = ctx.frame.synthesis(analysis_coefficients)
        residual = rhs - Sy
        a = self._resolve_alpha(ctx)
        ctx.estimate = estimate_before + a * residual
        residual_norm = float(np.linalg.norm(residual))
        if ctx.target is not None:
            err = float(np.linalg.norm(ctx.target - ctx.estimate))
        else:
            err = float("nan")
        ctx.record(
            self.name,
            estimate_before=estimate_before,
            analysis_coefficients=analysis_coefficients.copy(),
            Sy=Sy.copy(),
            residual=residual.copy(),
            rhs=rhs.copy(),
            estimate=ctx.estimate.copy(),
            alpha=a,
            error=err,
            residual_norm=residual_norm,
        )
        return ctx

    def _resolve_alpha(self, ctx: ReconstructionContext) -> float:
        if isinstance(self.alpha, (float, int)):
            return float(self.alpha)
        if self.alpha is None:
            a, b = float(ctx.frame.A), float(ctx.frame.B)
            return 2.0 / (a + b)
        if self.alpha == "B":
            return 1.0 / float(ctx.frame.B)
        if self.alpha == "A":
            return 1.0 / float(ctx.frame.A)
        raise ValueError("alpha must be float, None, 'A', or 'B'")


@dataclass
class ConjugateGradientStep:
    """Conjugate-gradient style step (not implemented; placeholder)."""

    name: str

    def __call__(self, _ctx: Any) -> Any:
        raise NotImplementedError(
            "ConjugateGradientStep is not implemented yet; see docs/future-work.md."
        )


@dataclass
class ChebyshevStep:
    """Chebyshev-iteration step (not implemented; placeholder)."""

    name: str

    def __call__(self, _ctx: Any) -> Any:
        raise NotImplementedError("ChebyshevStep is not implemented yet; see docs/future-work.md.")
