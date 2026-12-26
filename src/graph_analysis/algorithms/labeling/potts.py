from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray, IndexArray

from .pairwise import PairwiseCost


@dataclass(frozen=True, eq=False)
class PottsCost(PairwiseCost):
    """
    The Potts model: an edge costs its weight when its ends differ in label.

    Attributes
    ----------
    weights : FloatArray
        Non-negative weight of every edge, with shape ``(E,)``.
    """

    weights: FloatArray

    @override
    def costs(
        self, edges: IndexArray, first_labels: IndexArray, second_labels: IndexArray
    ) -> FloatArray:
        """
        Return the weights of the edges whose labels differ, zero elsewhere.

        See :meth:`PairwiseCost.costs`.
        """
        return np.where(np.not_equal(first_labels, second_labels), self.weights[edges], 0.0)
