"""Tests for the real-world / measurement-coefficients reconstruction path.

The R&D path uses a :class:`VectorEntrypointStep` and analyses a known
``target``. The real-world path uses a :class:`CoefficientEntrypointStep`
and synthesises pre-measured coefficients directly. These tests cover:

- Coefficients-only path produces the same estimate as the target path
  when ``coefficients = T* target``.
- ``residual_norm`` is always recorded and decreases monotonically (for
  the default step size).
- ``error`` is NaN when the entrypoint did not set a target.
- Polymorphic ``frame_algorithm`` dispatches by input shape; ambiguous
  square frames raise.
- ``CoefficientEntrypointStep.coefficients`` length is validated.
- The runner enforces an ``EntrypointStep`` as the first step.
- ``save_run`` / ``load_run`` round-trips the no-target case (target
  comes back as ``None``).
- Viz applications fall back gracefully (coefficient-space recovery
  stem works; signal-space raises a helpful error; the error panel
  switches to residual-norm).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import frameflow as ff
from frameflow.io import load_run, save_run
from frameflow.pipeline import (
    CoefficientEntrypointStep,
    FrameAlgorithmStep,
    VectorAndCoefficientEntrypointStep,
    frame_algorithm_steps,
    run,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_coefficients_only_matches_target_path() -> None:
    """coefficients = T* target -> same final estimate as the target path."""
    rng = _rng(0)
    frame = ff.RandomFrame(5, 12, rng=rng)
    x = rng.standard_normal((5, 1))
    x = x / np.linalg.norm(x)
    c = frame.analysis(x)
    from_target = ff.frame_algorithm_on_vector(frame, x, num_iters=12)
    from_coeffs = ff.frame_algorithm_on_coefficients(frame, c, num_iters=12)
    np.testing.assert_allclose(from_target["estimate"], from_coeffs["estimate"], rtol=0, atol=1e-12)
    assert from_coeffs["target"] is None


def test_residual_norm_recorded_and_decreasing() -> None:
    rng = _rng(1)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=10)
    residuals = np.array(
        [row["residual_norm"] for row in out["trace"]["frame_algorithm"]],
        dtype=np.float64,
    )
    assert residuals.shape == (10,)
    assert np.all(np.diff(residuals) <= 1e-10), (
        f"residual_norm should be non-increasing under default alpha; got {residuals}"
    )


def test_error_is_nan_without_target() -> None:
    rng = _rng(2)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=5)
    for row in out["trace"]["frame_algorithm"]:
        assert np.isnan(row["error"]), "error should be NaN without a target"
        assert np.isfinite(row["residual_norm"])


def test_polymorphic_dispatch_by_shape() -> None:
    """frame_algorithm picks the right entrypoint based on input length."""
    rng = _rng(3)
    frame = ff.RandomFrame(4, 10, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out_vec = ff.frame_algorithm(frame, x, num_iters=6)
    out_coef = ff.frame_algorithm(frame, c, num_iters=6)
    assert out_vec["target"] is not None
    assert out_coef["target"] is None
    np.testing.assert_allclose(out_vec["estimate"], out_coef["estimate"], rtol=0, atol=1e-12)


def test_dispatch_raises_for_square_frame() -> None:
    """When n == m, dispatch is ambiguous and must raise."""
    rng = _rng(4)
    frame = ff.RandomFrame(5, 5, rng=rng)
    x = rng.standard_normal((5, 1))
    with pytest.raises(ValueError, match="square"):
        ff.frame_algorithm(frame, x, num_iters=1)
    # explicit named functions still work
    explicit = ff.frame_algorithm_on_vector(frame, x, num_iters=1)
    assert explicit["target"] is not None


def test_dispatch_raises_for_bad_shape() -> None:
    rng = _rng(5)
    frame = ff.RandomFrame(4, 9, rng=rng)
    with pytest.raises(ValueError, match=r"matches neither"):
        ff.frame_algorithm(frame, np.zeros(7), num_iters=1)


def test_coefficients_length_validation() -> None:
    rng = _rng(6)
    frame = ff.RandomFrame(4, 9, rng=rng)
    with pytest.raises(ValueError, match=r"expected frame.number_of_frame_vectors"):
        ff.frame_algorithm_on_coefficients(frame, np.zeros(7), num_iters=1)


def test_vector_length_validation() -> None:
    rng = _rng(7)
    frame = ff.RandomFrame(4, 9, rng=rng)
    with pytest.raises(ValueError, match=r"expected frame.vector_space_dim"):
        ff.frame_algorithm_on_vector(frame, np.zeros(3), num_iters=1)


def test_runner_requires_entrypoint_first() -> None:
    rng = _rng(8)
    frame = ff.RandomFrame(3, 7, rng=rng)
    ctx = ff.make_context(frame)
    with pytest.raises(TypeError, match=r"must be an EntrypointStep"):
        run(ctx, [FrameAlgorithmStep("fa", alpha=0.1)])


def test_runner_rejects_empty_steps() -> None:
    rng = _rng(9)
    frame = ff.RandomFrame(3, 7, rng=rng)
    ctx = ff.make_context(frame)
    with pytest.raises(ValueError, match=r"at least one step"):
        run(ctx, [])


def test_save_load_no_target_roundtrip(tmp_path: Path) -> None:
    rng = _rng(10)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=3)
    base = tmp_path / "run_no_target"
    save_run(base, out)
    loaded = load_run(base)
    assert loaded["target"] is None
    np.testing.assert_allclose(loaded["estimate"], out["estimate"])
    assert "frame_algorithm" in loaded["trace"]


def test_signal_space_plot_without_target_raises(tmp_path: Path) -> None:
    """Signal-space stems need a ground-truth target."""
    rng = _rng(11)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=3)
    with pytest.raises(ValueError, match=r"signal-space recovery stems need a target"):
        ff.plot_recovery_stems(
            out, str(tmp_path / "x.png"), stem_quantity="signal", animation_seconds=0.1
        )


def test_coefficient_space_plot_without_target(tmp_path: Path) -> None:
    """Coefficient-space stems work without a target; error panel uses residual norm."""
    rng = _rng(12)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=4)
    path = tmp_path / "coeffs.png"
    rendered = ff.plot_recovery_stems(
        out,
        str(path),
        stem_quantity="analysis_coefficients",
        animation_seconds=0.2,
    )
    assert path.exists()
    assert rendered is not None


def test_error_plot_falls_back_to_residual_norm(tmp_path: Path) -> None:
    rng = _rng(13)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    out = ff.frame_algorithm_on_coefficients(frame, c, num_iters=4)
    path = tmp_path / "err.png"
    rendered = ff.plot_error_trace(out, str(path), log_y=False)
    assert path.exists()
    ax = rendered.axes_by_name["error"]
    assert "Residual" in ax.get_title()


def test_explicit_pipeline_with_coefficient_entrypoint() -> None:
    rng = _rng(14)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    steps = frame_algorithm_steps(CoefficientEntrypointStep("entrypoint", coefficients=c), 6)
    out = ff.reconstruct(frame, steps)
    np.testing.assert_allclose(
        out["estimate"],
        ff.frame_algorithm_on_vector(frame, x, 6)["estimate"],
        rtol=0,
        atol=1e-12,
    )


def test_two_runs_share_context() -> None:
    """Two pipeline runs on the same context: estimate keeps advancing."""
    rng = _rng(15)
    frame = ff.RandomFrame(3, 8, rng=rng)
    x = rng.standard_normal((3, 1))
    c = frame.analysis(x)
    ctx = ff.make_context(frame)
    run(ctx, frame_algorithm_steps(CoefficientEntrypointStep("entrypoint", coefficients=c), 2))
    after_first = np.asarray(ctx.estimate).copy()
    run(ctx, frame_algorithm_steps(CoefficientEntrypointStep("entrypoint", coefficients=c), 2))
    assert not np.allclose(after_first, ctx.estimate), "second run should keep iterating"


def test_subclass_can_extend_entrypoint() -> None:
    """Users can subclass EntrypointStep for custom seeding strategies."""
    from dataclasses import dataclass

    from frameflow.pipeline import EntrypointStep, ReconstructionContext

    @dataclass
    class ZeroRhsEntrypoint(EntrypointStep):
        """Pathological seeding for testing -- rhs = 0."""

        name: str

        def __call__(self, ctx: ReconstructionContext) -> ReconstructionContext:
            n = ctx.frame.vector_space_dim
            m = ctx.frame.number_of_frame_vectors
            coeffs = np.zeros((m, 1), dtype=ctx.frame.dtype)
            rhs = np.zeros((n, 1), dtype=ctx.frame.dtype)
            ctx.extras["rhs"] = rhs
            ctx.extras["rhs_coefficients"] = coeffs
            self._record(
                ctx,
                raw=coeffs.copy(),
                coeffs=coeffs.copy(),
                rhs=rhs.copy(),
                activation_metadata={"note": "all zero"},
            )
            return ctx

    rng = _rng(16)
    frame = ff.RandomFrame(3, 8, rng=rng)
    out = ff.reconstruct(
        frame,
        frame_algorithm_steps(ZeroRhsEntrypoint("entrypoint"), 3),
    )
    # rhs = 0 -> estimate stays at zero forever.
    assert np.allclose(out["estimate"], 0.0)
    assert out["target"] is None


# ----- VectorAndCoefficientEntrypointStep ---------------------------------


def test_vector_and_coefficient_facade_tracks_error_and_uses_coefficients() -> None:
    """error is finite (target known); estimate is driven by the supplied coefficients."""
    rng = _rng(17)
    frame = ff.RandomFrame(5, 12, rng=rng)
    x = rng.standard_normal((5, 1))
    x = x / np.linalg.norm(x)
    # Noisy / perturbed coefficients independent of x's analysis.
    c = frame.analysis(x) + 0.05 * rng.standard_normal((12, 1))
    out = ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, num_iters=15)
    assert out["target"] is not None
    rows = out["trace"]["frame_algorithm"]
    assert all(np.isfinite(row["error"]) for row in rows)
    assert all(np.isfinite(row["residual_norm"]) for row in rows)
    # The estimate must come from the supplied coefficients, not from T* x.
    coeffs_match = ff.frame_algorithm_on_coefficients(frame, c, num_iters=15)
    np.testing.assert_allclose(out["estimate"], coeffs_match["estimate"], rtol=0, atol=1e-12)


def test_vector_and_coefficient_equivalent_to_vector_for_clean_inputs() -> None:
    """With c == T* x, the result matches frame_algorithm_on_vector."""
    rng = _rng(18)
    frame = ff.RandomFrame(4, 10, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    a = ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, num_iters=12)
    b = ff.frame_algorithm_on_vector(frame, x, num_iters=12)
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        [row["error"] for row in a["trace"]["frame_algorithm"]],
        [row["error"] for row in b["trace"]["frame_algorithm"]],
        rtol=0,
        atol=1e-12,
    )


def test_vector_and_coefficient_step_validation() -> None:
    rng = _rng(19)
    frame = ff.RandomFrame(4, 9, rng=rng)
    with pytest.raises(ValueError, match=r"expected frame.vector_space_dim"):
        ff.frame_algorithm_on_vector_and_coefficients(frame, np.zeros(3), np.zeros(9), num_iters=1)
    with pytest.raises(ValueError, match=r"expected frame.number_of_frame_vectors"):
        ff.frame_algorithm_on_vector_and_coefficients(frame, np.zeros(4), np.zeros(7), num_iters=1)


def test_vector_and_coefficient_explicit_pipeline() -> None:
    rng = _rng(20)
    frame = ff.RandomFrame(4, 10, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x) + 0.02 * rng.standard_normal((10, 1))
    steps = frame_algorithm_steps(
        VectorAndCoefficientEntrypointStep("entrypoint", vector=x, coefficients=c),
        8,
    )
    out_pipeline = ff.reconstruct(frame, steps)
    out_facade = ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, num_iters=8)
    np.testing.assert_allclose(out_pipeline["estimate"], out_facade["estimate"], rtol=0, atol=1e-12)


def test_vector_and_coefficient_signal_space_plot_works(tmp_path: Path) -> None:
    """Because target is set, signal-space stems are allowed."""
    rng = _rng(21)
    frame = ff.RandomFrame(4, 9, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x) + 0.02 * rng.standard_normal((9, 1))
    out = ff.frame_algorithm_on_vector_and_coefficients(frame, x, c, num_iters=4)
    path = tmp_path / "both.png"
    rendered = ff.plot_recovery_stems(out, str(path), stem_quantity="signal", animation_seconds=0.2)
    assert path.exists()
    assert rendered is not None


def test_vector_and_coefficient_with_activation() -> None:
    """Activation applies to the supplied coefficients, target stays untouched."""
    from functools import partial

    from frameflow.activations import saturation

    rng = _rng(22)
    frame = ff.RandomFrame(4, 12, rng=rng)
    x = rng.standard_normal((4, 1))
    c = frame.analysis(x)
    activation = partial(saturation, 0.5)
    out = ff.frame_algorithm_on_vector_and_coefficients(
        frame, x, c, num_iters=6, activation=activation
    )
    entry = out["trace"]["entrypoint"][0]
    # The raw coefficients are c, the rhs_coefficients are the saturated c.
    np.testing.assert_allclose(np.asarray(entry["raw_coefficients"]).reshape(-1), c.reshape(-1))
    activated, _ = activation(c)
    np.testing.assert_allclose(entry["rhs_coefficients"], activated)
    np.testing.assert_allclose(entry["target"], x)
