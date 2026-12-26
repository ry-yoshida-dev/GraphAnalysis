from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import Float64Array


class CentralityScaling(Enum):
    """
    How a centrality vector defined only up to a constant factor is scaled.

    Attributes
    ----------
    UNIT_LENGTH : CentralityScaling
        Euclidean norm one, the convention of NetworkX.
    UNIT_SUM : CentralityScaling
        Scores add up to one, so they read as shares.
    UNIT_MAXIMUM : CentralityScaling
        The most central node scores one.
    """

    UNIT_LENGTH = "unit_length"
    UNIT_SUM = "unit_sum"
    UNIT_MAXIMUM = "unit_maximum"

    def apply(self, scores: Float64Array) -> Float64Array:
        """
        Scale a non-negative score vector.

        Parameters
        ----------
        scores : Float64Array
            Scores with shape ``(N,)``.

        Returns
        -------
        Float64Array
            The scaled scores; all zeros stay zero.
        """
        match self:
            case CentralityScaling.UNIT_LENGTH:
                total = float(np.linalg.norm(scores))
            case CentralityScaling.UNIT_SUM:
                total = float(np.sum(scores))
            case CentralityScaling.UNIT_MAXIMUM:
                total = float(np.max(scores, initial=0.0))
        return scores / total if total > 0.0 else scores.copy()
