from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator


@dataclass(frozen=True)
class MinkowskiDistance:
    """
    The Minkowski distance ``(sum |x_i - y_i|^order)^(1 / order)`` between points.

    Attributes
    ----------
    order : float
        At least one, where the distance is a metric: one is Manhattan, two Euclidean and
        ``inf`` Chebyshev.
    """

    order: float = 2.0

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(order=self.order)
        if not self.order >= 1.0:
            raise ValueError(f"order must be at least 1, got {self.order}")

    def between(self, first: Float64Array, second: Float64Array) -> Float64Array:
        """
        Distances between paired points.

        Parameters
        ----------
        first : Float64Array
            Points with shape ``(M, D)``.
        second : Float64Array
            Points with shape ``(M, D)``.

        Returns
        -------
        Float64Array
            Distance of each pair, with shape ``(M,)``.
        """
        return np.asarray(np.linalg.norm(first - second, ord=self.order, axis=1), dtype=np.float64)
