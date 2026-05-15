from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt


class Frame:
    """
    Class containing important frame information and methods.
    """

    def __init__(
        self,
        frame_vectors: npt.NDArray[np.float64],
        compute_frame_bounds: bool = True,
    ):
        """
        For a frame in an n-dimensional vector space V with m frame vectors,
        frame_vectors should have shape (n, m).
        """
        self.vector_space_dim: int = frame_vectors.shape[0]
        self.number_of_frame_vectors: int = frame_vectors.shape[1]
        self._frame_vectors: npt.NDArray[np.float64] = frame_vectors
        self.frame_operator: npt.NDArray[np.float64] = frame_vectors @ frame_vectors.T
        self.lower_bound: np.float64 = np.float64(-1.0)
        self.upper_bound: np.float64 = np.float64(-1.0)
        if compute_frame_bounds:
            self.lower_bound, self.upper_bound = self.calculate_frame_bounds()

    @property
    def A(self) -> np.float64:
        """Lower frame bound (alias for ``lower_bound``)."""
        return self.lower_bound

    @property
    def B(self) -> np.float64:
        """Upper frame bound (alias for ``upper_bound``)."""
        return self.upper_bound

    def calculate_frame_bounds(self) -> tuple[np.float64, np.float64]:
        """
        Sets self.lower_bound and self.upper_bound to the lower and upper frame bounds.

        Returns (A, B), the lower and upper frame bounds.
        """
        eigenvalues = np.linalg.eigvalsh(self.frame_operator)
        (self.lower_bound, self.upper_bound) = eigenvalues[0], eigenvalues[-1]
        return eigenvalues[0], eigenvalues[-1]

    def analysis(self, vector: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
        """
        Analysis operator.
        Vector must have shape (n, 1), where n is the dimension of the vector space.

        Returns a vector with shape (m, 1), where m is the number of frame vectors.
        """
        return self._frame_vectors.T @ vector

    def analysis_with_activation(
        self,
        vector: npt.NDArray[np.floating[Any]],
        activation_function: (
            Callable[
                [npt.NDArray[np.floating[Any]]],
                tuple[npt.NDArray[np.floating[Any]], dict[str, Any] | None],
            ]
            | None
        ) = None,
    ) -> tuple[npt.NDArray[np.floating[Any]], dict[str, Any] | None]:
        """
        Analysis then optional coefficient nonlinearity.

        ``activation_function`` maps raw coefficients to
        ``(modified_coefficients, metadata)``.
        """
        measurements = self._frame_vectors.T @ vector
        if activation_function is None:
            return measurements, None
        return activation_function(measurements)

    def synthesis(self, vector: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
        """
        Synthesis operator.
        Vector must have shape (m, 1), where m is the number of frame vectors.

        Returns a vector with shape (n, 1), where n is the dimension of the vector space.
        """
        return self._frame_vectors @ vector


class RandomFrame(Frame):
    """
    Class for creating and using random frames.
    """

    def __init__(
        self,
        dimension: int,
        num_frame_vecs: int,
        is_unit: bool = True,
        compute_frame_bounds: bool = True,
    ):
        """
        If is_unit is true, scale the random frame vectors to be unit length.
        """
        frame = np.random.randn(dimension, num_frame_vecs)
        if is_unit:
            for col in range(num_frame_vecs):
                frame[:, col] = frame[:, col] / np.sqrt(np.sum(frame[:, col] ** 2))
        super().__init__(frame_vectors=frame, compute_frame_bounds=compute_frame_bounds)


class ParsevalFrame(Frame):
    pass


# projection of onb onto smaller dimension subspace is a Parseval frame
