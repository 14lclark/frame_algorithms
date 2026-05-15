"""
ndarray subclass that forwards in-place writes to ``ReconstructionContext``.

``weakref`` avoids reference cycles (context holds arrays; arrays only weakly point back).

Note: ``frameflow.frame.Frame`` instances are **never** wrapped with this
subclass — their ``frame_vectors`` are stored as ordinary read-only NumPy
arrays. Only the rolling context fields (``estimate``, ``target``,
``coefficients``) are wrapped, and only inside an active pipeline run.
"""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "TracingNDArray",
    "as_tracing_ndarray",
    "strip_tracing_subtype",
]


class TracingNDArray(np.ndarray):
    """
    Subclass of ``numpy.ndarray`` that logs in-place mutations on a host context.

    Covers ``__setitem__``, augmented assignment (``+=``, …), and ufuncs with ``out=``
    targeting this array. Does **not** hook every ndarray method (e.g. ``.sort()``,
    ``.fill()``); call :meth:`numpy.copy` before such ops if you need a trace, or
    assign the result back to the context field.
    """

    _frameflow_ctx_ref: weakref.ref[Any] | None
    _frameflow_field: str | None

    def __array_finalize__(self, obj: npt.NDArray[Any] | None) -> None:
        if obj is None:
            return
        self._frameflow_ctx_ref = getattr(obj, "_frameflow_ctx_ref", None)
        self._frameflow_field = getattr(obj, "_frameflow_field", None)

    def _emit_inplace(self, prev: npt.NDArray[Any]) -> None:
        ref = getattr(self, "_frameflow_ctx_ref", None)
        field = getattr(self, "_frameflow_field", None)
        if ref is None or field is None:
            return
        ctx = ref()
        if ctx is None:
            return
        if not getattr(ctx, "_ctx_init_complete", False):
            return
        if not getattr(ctx, "autotrace_enabled", False):
            return
        if not getattr(ctx, "autotrace_inplace", True):
            return
        post = np.asarray(self, dtype=self.dtype, order="K").copy()
        ctx._record_inplace_mutation(str(field), prev, post)

    def __setitem__(self, key: Any, value: Any) -> None:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__setitem__(key, value)
        self._emit_inplace(prev)

    def __iadd__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__iadd__(other)
        self._emit_inplace(prev)
        return self

    def __isub__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__isub__(other)
        self._emit_inplace(prev)
        return self

    def __imul__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__imul__(other)
        self._emit_inplace(prev)
        return self

    def __itruediv__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__itruediv__(other)
        self._emit_inplace(prev)
        return self

    def __ifloordiv__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__ifloordiv__(other)
        self._emit_inplace(prev)
        return self

    def __imod__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__imod__(other)
        self._emit_inplace(prev)
        return self

    def __ipow__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__ipow__(other)
        self._emit_inplace(prev)
        return self

    def __imatmul__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__imatmul__(other)
        self._emit_inplace(prev)
        return self

    def __ilshift__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__ilshift__(other)
        self._emit_inplace(prev)
        return self

    def __irshift__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__irshift__(other)
        self._emit_inplace(prev)
        return self

    def __iand__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__iand__(other)
        self._emit_inplace(prev)
        return self

    def __ixor__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__ixor__(other)
        self._emit_inplace(prev)
        return self

    def __ior__(self, other: Any) -> Any:
        prev = np.asarray(self, dtype=self.dtype, order="K").copy()
        super().__ior__(other)
        self._emit_inplace(prev)
        return self

    def __array_ufunc__(
        self,
        ufunc: np.ufunc,
        method: Any,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        out_kw = kwargs.get("out")
        out_tuple: tuple[Any, ...] = ()
        if out_kw is not None:
            out_tuple = out_kw if isinstance(out_kw, tuple) else (out_kw,)
        mutate = method == "__call__" and any(o is self for o in out_tuple)

        prev = np.asarray(self, dtype=self.dtype, order="K").copy() if mutate else None

        inputs_arr = tuple(
            x.view(np.ndarray) if isinstance(x, TracingNDArray) else x for x in inputs
        )
        kwargs2 = dict(kwargs)
        if out_kw is not None:
            mapped = tuple(
                o.view(np.ndarray) if isinstance(o, TracingNDArray) else o for o in out_tuple
            )
            kwargs2["out"] = mapped if isinstance(out_kw, tuple) else mapped[0]

        res = super().__array_ufunc__(ufunc, method, *inputs_arr, **kwargs2)

        if mutate and prev is not None:
            self._emit_inplace(prev)
        return res


def as_tracing_ndarray(arr: npt.NDArray[Any], ctx: Any, field: str) -> TracingNDArray:
    """Return a ``TracingNDArray`` view sharing memory with ``arr`` (metadata on the view)."""
    base = np.asarray(arr)
    t = base.view(TracingNDArray)
    t._frameflow_ctx_ref = weakref.ref(ctx)
    t._frameflow_field = field
    return t


def strip_tracing_subtype(arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return a plain ndarray copy (for public API boundaries)."""
    return np.asarray(arr, dtype=arr.dtype, order="K").copy()
