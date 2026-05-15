"""
Generic helpers for pulling arrays out of a :class:`frameflow` pipeline trace.

A *trace* is the shape produced by :func:`frameflow.reconstruct` and friends:
``Mapping[str, list[dict[str, Any]]]`` where the outer key is a step name and
each row is a payload from one invocation of that step.

Functions in this module don't care what the rows mean. Recovery-specific
defaults (key names, fallbacks) live in :mod:`frameflow.viz.applications`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt


def stack_field_from_trace(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str,
    key: str,
    prepend_first_row_key: str | None = None,
) -> npt.NDArray[np.float64]:
    """
    Stack one array field across every row of a trace step into a 2-D matrix.

    Returns shape ``(num_snapshots, n)`` where each row is one snapshot of the
    requested vector. When ``prepend_first_row_key`` is provided **and** the
    first trace row contains that key, its value is prepended so the matrix
    represents the state **before** the first recorded update as well.
    """
    entries = trace.get(step_name)
    if not entries:
        msg = f"trace[{step_name!r}] is missing or empty"
        raise ValueError(msg)
    parts: list[npt.NDArray[np.float64]] = []
    first = entries[0]
    if prepend_first_row_key is not None and prepend_first_row_key in first:
        parts.append(np.asarray(first[prepend_first_row_key], dtype=np.float64).reshape(-1))
    for i, row in enumerate(entries):
        if key not in row:
            msg = f"trace[{step_name!r}][{i}] has no {key!r}"
            raise KeyError(msg)
        parts.append(np.asarray(row[key], dtype=np.float64).reshape(-1))
    n = parts[0].size
    for j, p in enumerate(parts):
        if p.size != n:
            msg = f"mismatched vector length at index {j}: expected {n}, got {p.size}"
            raise ValueError(msg)
    return np.stack(parts, axis=0).astype(np.float64, copy=False)


def field_from_first_row(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str,
    key: str,
) -> npt.NDArray[np.float64] | None:
    """Return ``trace[step_name][0][key]`` as a 1-D float array, or ``None`` if absent."""
    rows = trace.get(step_name)
    if not rows:
        return None
    obj = rows[0].get(key)
    if obj is None:
        return None
    return np.asarray(obj, dtype=np.float64).reshape(-1)


def field_per_step_with_fallback(
    trace: Mapping[str, list[dict[str, Any]]],
    *,
    step_name: str,
    key: str,
    fallback_for_index: Callable[[int], float],
    num_values: int,
    offset: int = 0,
) -> npt.NDArray[np.float64]:
    """
    Collect a **scalar** field across trace rows, with a fallback callback per index.

    Produces a length-``num_values`` array. The first ``offset`` indices are filled
    with ``fallback_for_index(j)`` directly (used when the array begins with a
    pre-iteration sample that has no corresponding trace row). For ``j >= offset``,
    we look up ``trace[step_name][j - offset][key]`` and fall back to
    ``fallback_for_index(j)`` if the key is missing.
    """
    if num_values < 0:
        msg = "num_values must be non-negative"
        raise ValueError(msg)
    if not 0 <= offset <= num_values:
        msg = "offset must satisfy 0 <= offset <= num_values"
        raise ValueError(msg)
    entries = trace.get(step_name) or []
    out = np.empty(num_values, dtype=np.float64)
    for j in range(offset):
        out[j] = float(fallback_for_index(j))
    for j in range(offset, num_values):
        row_idx = j - offset
        if row_idx < len(entries) and key in entries[row_idx]:
            out[j] = float(entries[row_idx][key])
        else:
            out[j] = float(fallback_for_index(j))
    return out


def auto_ylim_from_arrays(
    *arrays: npt.NDArray[np.floating[Any]] | None,
    margin: float = 0.08,
) -> tuple[float, float]:
    """Vertical limits with a symmetric proportional margin across all inputs."""
    lo: float | None = None
    hi: float | None = None
    for a in arrays:
        if a is None:
            continue
        arr = np.asarray(a, dtype=np.float64).ravel()
        if arr.size == 0:
            continue
        amin = float(arr.min())
        amax = float(arr.max())
        lo = amin if lo is None else min(lo, amin)
        hi = amax if hi is None else max(hi, amax)
    if lo is None or hi is None:
        return -1.0, 1.0
    if lo == hi:
        lo -= 1.0
        hi += 1.0
    span = hi - lo
    return lo - margin * span, hi + margin * span
