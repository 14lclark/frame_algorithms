"""
Save and load reconstruction runs: NumPy ``.npz`` for arrays plus a JSON sidecar for ``trace``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

import numpy as np
import numpy.typing as npt

from frameflow.pipeline.context import ReconstructionContext
from frameflow.reconstruct import RunResult

__all__ = ["LoadedRun", "load_run", "save_run"]

type _JSONValue = Any


def _encode(obj: _JSONValue) -> _JSONValue:
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "data": obj.tolist(),
        }
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(x) for x in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, (bool, str, int, float)) or obj is None:
        return obj
    return str(obj)


def _decode(obj: _JSONValue) -> _JSONValue:
    if isinstance(obj, dict) and obj.get("__ndarray__") is True:
        dtype = np.dtype(str(obj["dtype"]))
        return np.asarray(obj["data"], dtype=dtype).reshape(tuple(obj["shape"]))
    if isinstance(obj, dict):
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(x) for x in obj]
    return obj


def save_run(
    base_path: str | Path,
    result: RunResult | ReconstructionContext,
) -> tuple[Path, Path]:
    """
    Write ``{base}.npz`` (arrays) and ``{base}.trace.json`` (``trace``, ``mutation_log``, metadata).

    ``result`` may be a :class:`frameflow.reconstruct.RunResult` dict or a
    :class:`frameflow.pipeline.ReconstructionContext` (same fields used).
    """
    base = Path(base_path)
    if base.suffix:
        stem = base.with_suffix("")
    else:
        stem = base

    if isinstance(result, dict):
        estimate = np.asarray(result["estimate"])
        target_obj = result["target"]
        target = None if target_obj is None else np.asarray(target_obj)
        trace = result["trace"]
        extras = dict(result["extras"])
        mutation_log = list(result.get("mutation_log", []))
    elif isinstance(result, ReconstructionContext):
        estimate = np.asarray(result.estimate)
        target = None if result.target is None else np.asarray(result.target)
        trace = result.trace
        extras = dict(result.extras)
        mutation_log = list(result.mutation_log)
    else:
        raise TypeError("result must be a RunResult dict or ReconstructionContext")

    npz_kw: dict[str, npt.NDArray[Any]] = {"estimate": estimate}
    if target is not None:
        npz_kw["target"] = target
    for key in ("rhs", "rhs_coefficients", "last_synthesis"):
        val = extras.get(key)
        if isinstance(val, np.ndarray):
            npz_kw[key] = val

    npz_path = stem.with_suffix(".npz")
    json_path = stem.with_suffix(".trace.json")
    savez = cast(Any, np.savez_compressed)
    savez(npz_path, **npz_kw)

    meta = {
        "trace": _encode(trace),
        "mutation_log": _encode(mutation_log),
        "extras_non_arrays": {
            k: _encode(v) for k, v in extras.items() if not isinstance(v, np.ndarray)
        },
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, json_path


class LoadedRun(TypedDict):
    estimate: npt.NDArray[np.floating[Any]]
    target: npt.NDArray[np.floating[Any]] | None
    trace: dict[str, list[dict[str, Any]]]
    extras: dict[str, Any]
    mutation_log: NotRequired[list[dict[str, Any]]]


def load_run(base_path: str | Path) -> LoadedRun:
    """Inverse of :func:`save_run` (reads ``.npz`` + ``.trace.json``).

    The returned ``target`` is ``None`` for runs saved from the
    real-world / measurement path (no ground-truth signal known).
    """
    base = Path(base_path)
    stem = base.with_suffix("") if base.suffix in (".npz", ".json") else base
    npz_path = stem.with_suffix(".npz")
    json_path = stem.with_suffix(".trace.json")

    data = np.load(npz_path, allow_pickle=False)
    estimate = np.asarray(data["estimate"], dtype=np.float64)
    target: npt.NDArray[np.floating[Any]] | None
    if "target" in data.files:
        target = np.asarray(data["target"], dtype=np.float64)
    else:
        target = None
    extras: dict[str, Any] = {}
    for key in data.files:
        if key not in ("estimate", "target"):
            extras[key] = np.asarray(data[key])

    raw_meta = json.loads(json_path.read_text(encoding="utf-8"))
    trace_obj = _decode(raw_meta["trace"])
    trace = trace_obj if isinstance(trace_obj, dict) else {}
    ml_raw = raw_meta.get("mutation_log", [])
    mutation_log_obj = _decode(ml_raw)
    mutation_log = mutation_log_obj if isinstance(mutation_log_obj, list) else []

    for k, v in raw_meta.get("extras_non_arrays", {}).items():
        extras[k] = _decode(v)

    return {
        "estimate": estimate,
        "target": target,
        "trace": trace,
        "extras": extras,
        "mutation_log": mutation_log,
    }
