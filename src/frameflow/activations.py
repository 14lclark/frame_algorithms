"""Coefficient activation functions for analysis-side measurements.

All built-ins in this module are **real-only**: they use comparisons and
sign extraction that don't generalise straightforwardly to complex
coefficients. Each function calls :func:`_require_real_coefficients`
first and raises ``TypeError`` on complex input. To use complex frames
with activations, write your own callable (e.g. a magnitude-based
saturation) — see ``docs/future-work.md`` for the planned complex-aware
activation library.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "band_removal_clip",
    "band_removal_shift",
    "gate",
    "relu",
    "saturation",
]


def _require_real_coefficients(
    coefficients: npt.NDArray[Any],
    activation_name: str,
) -> None:
    """Raise ``TypeError`` if ``coefficients`` is complex-valued.

    The built-in activations rely on sign / inequality semantics that
    only make sense for real values. Complex-frame users should provide
    their own activation.
    """
    if np.issubdtype(coefficients.dtype, np.complexfloating):
        raise TypeError(
            f"{activation_name} expects real-valued coefficients; "
            f"received complex dtype {coefficients.dtype}. Write a custom "
            "magnitude- or phase-aware activation for complex frames."
        )


def saturation(
    saturation_value: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
    """Clip coefficient magnitudes to ``saturation_value`` (real-only)."""
    _require_real_coefficients(vector, "saturation")
    abs_vec = abs(vector)
    sign = np.where(vector == 0, 0, vector / abs_vec)
    condition = abs_vec >= saturation_value
    measurements = np.where(condition, sign * saturation_value, vector)
    indices = {"saturated_indices": condition}
    return measurements, indices


def relu(
    bias: npt.NDArray[np.floating[Any]],
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
    """Rectified-linear measurement with an additive bias (real-only)."""
    _require_real_coefficients(vector, "relu")
    condition = vector < 0
    unbiased = bias == 0
    measurements = np.where(condition, 0, vector) - bias
    indices = {"unbiased_indices": unbiased}
    return measurements, indices


def gate(
    threshold: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
    """Zero out coefficients below ``threshold`` (real-only)."""
    _require_real_coefficients(vector, "gate")
    condition = vector < threshold
    measurements = np.where(condition, 0, vector)
    indices = {
        "gated_indices": condition,
    }
    return measurements, indices


def band_removal_clip(
    lower_threshold: float,
    upper_threshold: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
    """Clip coefficients in ``[lower, upper)`` down to ``lower`` (real-only)."""
    _require_real_coefficients(vector, "band_removal_clip")
    condition = (lower_threshold <= vector) & (vector < upper_threshold)
    measurements = np.where(condition, lower_threshold, vector)
    indices = {"in_band_indices": condition}
    return measurements, indices


def band_removal_shift(
    lower_threshold: float,
    upper_threshold: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
    """Clip then shift above-band coefficients down by ``lower`` (real-only)."""
    _require_real_coefficients(vector, "band_removal_shift")
    condition1 = (lower_threshold <= vector) & (vector < upper_threshold)
    measurements = np.where(condition1, lower_threshold, vector)
    condition2 = measurements > lower_threshold
    measurements = np.where(condition2, vector - lower_threshold, vector)
    indices = {
        "below_band_indices": ~(condition1 & condition2),
        "in_band_indices": condition1,
        "above_band_indices": condition2,
    }
    return measurements, indices
