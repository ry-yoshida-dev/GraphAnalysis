from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from .weighting import EdgeWeighting


@dataclass(frozen=True)
class EdgeWeighter:
    """
    Turns edge distances into edge weights.

    Choose by what reads the weights: algorithms that minimize a cost, such as shortest
    paths and spanning trees, want ``DISTANCE``; algorithms that read weight as the strength
    of a tie, such as community detection, spectral clustering and centrality, want
    ``GAUSSIAN`` or ``UNIT``.

    Attributes
    ----------
    weighting : EdgeWeighting
        How distances become weights.
    bandwidth : float | None
        Kernel width of ``EdgeWeighting.GAUSSIAN``, positive. ``None`` uses the median edge
        distance, or one when that is zero. Only the Gaussian weighting takes one.
    """

    weighting: EdgeWeighting = EdgeWeighting.DISTANCE
    bandwidth: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(EdgeWeighting, weighting=self.weighting)
        if self.bandwidth is not None:
            ParameterValidator.require_real_numbers(bandwidth=self.bandwidth)
        if self.bandwidth is None:
            return
        if self.weighting is not EdgeWeighting.GAUSSIAN:
            raise ValueError(f"only the Gaussian weighting takes a bandwidth, not {self.weighting}")
        if not self.bandwidth > 0.0:
            raise ValueError(f"bandwidth must be positive, got {self.bandwidth}")

    def weights(self, distances: Float64Array) -> Float64Array:
        """
        Weigh edges by their distances.

        Parameters
        ----------
        distances : Float64Array
            Distance of each edge, with shape ``(M,)``.

        Returns
        -------
        Float64Array
            Weight of each edge, with shape ``(M,)``.
        """
        match self.weighting:
            case EdgeWeighting.DISTANCE:
                return distances.copy()
            case EdgeWeighting.UNIT:
                return np.ones_like(distances)
            case EdgeWeighting.GAUSSIAN:
                width = self.bandwidth
                if width is None:
                    median = float(np.median(distances)) if distances.size > 0 else 0.0
                    width = median if median > 0.0 else 1.0
                return np.asarray(np.exp(-(distances**2) / (2.0 * width**2)), dtype=np.float64)
