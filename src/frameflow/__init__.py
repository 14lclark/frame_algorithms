"""Frame reconstruction library: composable pipelines and optional simple helpers."""

from __future__ import annotations

from . import io, pipeline, pipelines, simple, viz
from .frame import Frame, ParsevalFrame, RandomFrame
from .io import load_run, save_run
from .pipelines import standard_frame_steps
from .reconstruction_pipeline import (
    AnalysisStep,
    CoefficientTransform,
    MutationLogEntry,
    PrecomputeRhsFromTargetStep,
    ReconstructionContext,
    RepeatedStep,
    Sequential,
    StandardFrameUpdateStep,
    Step,
    SynthesisStep,
    VectorMapStep,
    VectorTransform,
    run_pipeline,
    standard_frame_pipeline,
)
from .simple import (
    FunctionStep,
    SimpleRunResult,
    function_step,
    get_errors,
    make_context,
    run,
    standard_frame,
    trace_to_dataframe,
)

__all__ = [
    "AnalysisStep",
    "CoefficientTransform",
    "Frame",
    "FunctionStep",
    "MutationLogEntry",
    "ParsevalFrame",
    "PrecomputeRhsFromTargetStep",
    "RandomFrame",
    "ReconstructionContext",
    "RepeatedStep",
    "Sequential",
    "SimpleRunResult",
    "StandardFrameUpdateStep",
    "Step",
    "SynthesisStep",
    "VectorMapStep",
    "VectorTransform",
    "function_step",
    "get_errors",
    "io",
    "load_run",
    "make_context",
    "pipeline",
    "pipelines",
    "run",
    "run_pipeline",
    "standard_frame",
    "save_run",
    "simple",
    "standard_frame_pipeline",
    "standard_frame_steps",
    "trace_to_dataframe",
    "viz",
]
