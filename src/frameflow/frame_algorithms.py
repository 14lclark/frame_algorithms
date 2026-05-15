from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from frameflow.frame import Frame, RandomFrame

_ActivationFn = Callable[
    [npt.NDArray[np.floating[Any]]],
    tuple[npt.NDArray[np.floating[Any]], dict[str, Any] | None],
]


def _identity_activation(
    x: npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any] | None]:
    return x, None


def random_unit_vector(dimension: int) -> npt.NDArray[np.floating[Any]]:
    """
    Generate a random unit vector.
    """
    vec: npt.NDArray[np.float64] = np.random.randn(dimension, 1).astype(np.float64)
    denom = float(np.sqrt(np.sum(vec**2)))
    return vec / denom


def error(vec1: npt.NDArray[Any], vec2: npt.NDArray[Any]) -> float:
    return float(np.sqrt(np.sum((vec1 - vec2) ** 2)))


def standard_frame_algorithm(
    frame: Frame,
    vector: npt.NDArray[np.floating[Any]],
    num_iters: int,
    alpha: float | str | None = None,
    activation_fn: _ActivationFn | None = None,
) -> tuple[list[npt.NDArray[np.floating[Any]]], list[float]]:
    if activation_fn is None:
        activation_fn = _identity_activation
    y = [np.zeros_like(vector) for _ in range(num_iters + 1)]
    errors: list[float] = [0.0 for _ in range(num_iters)]
    measurements, _indices = activation_fn(frame.analysis(vector))
    Sv = frame.synthesis(measurements)
    if alpha is None:
        alpha_f = 2.0 / (float(frame.A) + float(frame.B))
    elif alpha == "B":
        alpha_f = 1.0 / float(frame.B)
    elif alpha == "A":
        alpha_f = 1.0 / float(frame.A)
    elif isinstance(alpha, (int, float)):
        alpha_f = float(alpha)
    else:
        raise ValueError("alpha must be None, a float, 'A', or 'B'")
    for k in range(num_iters):
        Sy_k = frame.synthesis(frame.analysis(y[k]))
        y[k + 1] = y[k] + alpha_f * (Sv - Sy_k)
        errors[k] = error(vector, y[k + 1])
    return y, errors


def conjugate_gradient_algorithm(
    frame: Frame,
    vector: npt.NDArray[np.floating[Any]],
    num_iters: int,
    activation_fn: _ActivationFn | None = None,
) -> tuple[list[npt.NDArray[np.floating[Any]]], list[float]]:
    if activation_fn is None:
        activation_fn = _identity_activation
    # y is actually just an upside down lambda
    y = [0.0 for _ in range(num_iters + 2)]
    g = [np.zeros_like(vector) for _ in range(num_iters + 2)]
    r = [np.zeros_like(vector) for _ in range(num_iters + 2)]
    p = [np.zeros_like(vector) for _ in range(num_iters + 2)]
    Sp = [np.zeros_like(vector) for _ in range(num_iters + 2)]
    p_dot_Sp = [0.0 for _ in range(num_iters + 2)]
    errors = [0.0 for _ in range(num_iters + 2)]
    measurements, _indices = activation_fn(frame.analysis(vector))
    r[1] = p[1] = frame.synthesis(measurements)
    for k in range(1, num_iters + 1):
        Sp[k] = frame.frame_operator @ p[k]
        p_dot_Sp[k] = float((p[k] * Sp[k]).sum())
        y[k] = float((r[k] * p[k]).sum()) / p_dot_Sp[k]
        g[k + 1] = g[k] + y[k] * p[k]
        r[k + 1] = r[k] - y[k] * Sp[k]
        p[k + 1] = (
            Sp[k]
            - (Sp[k] * Sp[k]).sum() / p_dot_Sp[k] * p[k]
            - (
                (Sp[k] * Sp[k - 1]).sum()
                / (1 if (a := p_dot_Sp[k - 1]) == 0 else a)  # if denom is 0, make it 1 instead
                * p[k - 1]
            )
        )
        errors[k + 1] = error(vector, g[k + 1])
    return g[2:], errors[2:]


def chebyshev_algorithm(
    _frame: Frame,
    _vector: npt.NDArray[np.floating[Any]],
    _num_iters: int,
    _activation_fn: _ActivationFn | None = None,
) -> None:
    """Stub: not yet implemented."""


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    dim = 16
    iters = 20
    frame = RandomFrame(dimension=dim, num_frame_vecs=37, is_unit=True)
    print("A: ", frame.A, "\nB: ", frame.B)
    vector = random_unit_vector(dimension=dim)
    recover, errors = standard_frame_algorithm(frame, vector, iters)
    plt.semilogy(np.arange(1, iters + 1), errors, "-ob")
    plt.xlabel("Iteration")
    plt.ylabel("||x-y_k||")
    plt.show()
