"""
Snapshot-based animation timing primitives.

Domain-agnostic: only "we have ``N`` snapshots, hold the first one this long,
spread the rest across this much time at this fps." Backends that don't support
real-time playback (e.g. Bokeh's slider) ignore these.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def repeat_counts_for_animation(
    num_snapshots: int,
    *,
    first_snapshot_hold_seconds: float,
    body_animation_seconds: float,
    fps: float,
) -> npt.NDArray[np.int64]:
    """
    Integer frame counts per snapshot for a no-interpolation matplotlib animation.

    Snapshot ``0`` is held ``max(1, int(first_snapshot_hold_seconds * fps))`` frames;
    each later snapshot gets ``max(1, int(body_animation_seconds * fps) //
    max(1, num_snapshots - 1))`` frames.
    """
    if num_snapshots < 1:
        msg = "num_snapshots must be >= 1"
        raise ValueError(msg)
    if fps <= 0:
        msg = "fps must be positive"
        raise ValueError(msg)
    if first_snapshot_hold_seconds < 0 or body_animation_seconds < 0:
        msg = "hold times must be non-negative"
        raise ValueError(msg)
    r0 = max(1, int(first_snapshot_hold_seconds * fps))
    if num_snapshots == 1:
        return np.array([r0], dtype=np.int64)
    if body_animation_seconds <= 0:
        msg = "body_animation_seconds must be positive when num_snapshots > 1"
        raise ValueError(msg)
    body_frames = int(body_animation_seconds * fps)
    r_body = max(1, body_frames // (num_snapshots - 1))
    out = np.empty(num_snapshots, dtype=np.int64)
    out[0] = r0
    out[1:] = r_body
    return out


def frame_index_for_each_movie_frame(
    repeat_counts: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Length-``sum(repeat_counts)`` mapping movie-frame index to snapshot index."""
    rc = np.asarray(repeat_counts, dtype=np.int64).reshape(-1)
    parts = [np.full(int(rc[i]), i, dtype=np.int64) for i in range(rc.size)]
    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.int64)


@dataclass(frozen=True)
class AnimationTiming:
    """
    Snapshot-paced animation timing.

    ``fps`` controls real-time playback for backends that need it (matplotlib).
    ``first_snapshot_hold_seconds`` holds snapshot ``0`` before the body of the
    animation; the remaining ``num_snapshots - 1`` snapshots share
    ``body_animation_seconds`` evenly (with a floor of one frame each).

    Slider-based backends (Bokeh) ignore the timing and present one slider step
    per snapshot.
    """

    fps: float = 8.0
    first_snapshot_hold_seconds: float = 0.0
    body_animation_seconds: float = 12.0

    def repeat_counts(self, num_snapshots: int) -> npt.NDArray[np.int64]:
        return repeat_counts_for_animation(
            num_snapshots,
            first_snapshot_hold_seconds=self.first_snapshot_hold_seconds,
            body_animation_seconds=self.body_animation_seconds,
            fps=self.fps,
        )

    def frame_to_snapshot(self, num_snapshots: int) -> npt.NDArray[np.int64]:
        return frame_index_for_each_movie_frame(self.repeat_counts(num_snapshots))

    def interval_ms(self) -> int:
        return max(1, int(round(1000.0 / self.fps)))
