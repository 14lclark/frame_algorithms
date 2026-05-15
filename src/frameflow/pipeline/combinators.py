"""Step combinators: sequence, repeat, and function adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from frameflow.pipeline.context import ReconstructionContext
from frameflow.pipeline.protocols import Step

__all__ = [
    "FunctionStep",
    "RepeatedStep",
    "Sequential",
    "function_step",
]


@dataclass
class RepeatedStep:
    """Run ``inner`` a fixed number of times (each iteration records to trace)."""

    inner: Step
    count: int
    name: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "name",
            f"repeat({getattr(self.inner, 'name', 'anonymous')},{self.count})",
        )

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        for _ in range(self.count):
            ctx = self.inner(ctx)
        return ctx


@dataclass
class Sequential:
    """Run substeps in order; records a "completed" marker at the end."""

    name: str
    steps: tuple[Step, ...]

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        for s in self.steps:
            ctx = s(ctx)
        ctx.record(self.name, completed=True)
        return ctx


@dataclass
class FunctionStep:
    """Callable wrapper implementing :class:`~frameflow.pipeline.Step`."""

    name: str
    fn: Callable[[ReconstructionContext], ReconstructionContext]

    def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
        return self.fn(ctx)


def function_step(
    name: str,
    fn: Callable[[ReconstructionContext], ReconstructionContext],
) -> FunctionStep:
    """Build a step from any function ``(ctx) -> ctx``."""
    return FunctionStep(name=name, fn=fn)
