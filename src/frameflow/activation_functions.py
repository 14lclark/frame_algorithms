from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def saturation(
    saturation_value: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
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
    condition = vector < 0
    unbiased = bias == 0
    measurements = np.where(condition, 0, vector) - bias
    indices = {"unbiased_indices": unbiased}
    return measurements, indices


def gate(
    threshold: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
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
    """Clip coefficients lying in ``[lower_threshold, upper_threshold)`` down to
    ``lower_threshold``; leave everything else untouched."""
    condition = (lower_threshold <= vector) & (vector < upper_threshold)
    measurements = np.where(condition, lower_threshold, vector)
    indices = {"in_band_indices": condition}
    return measurements, indices


def band_removal_shift(
    lower_threshold: float,
    upper_threshold: float,
    vector: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any]]:
    """Clip the ``[lower_threshold, upper_threshold)`` band as in
    :func:`band_removal_clip`, then shift above-band coefficients down by
    ``lower_threshold`` so the band gap closes."""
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
