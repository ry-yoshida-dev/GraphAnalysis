from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import FloatArray, IndexArray


class PairwiseCost(ABC):
    """
    Cost of the labels at the two ends of every edge.

    Alpha-expansion finds labelings within a constant factor of the optimum when the cost
    of every edge is a metric of its two labels: zero for equal labels, symmetric, and
    obeying the triangle inequality. Every expansion move stays an exact minimum cut as
    long as V(a, alpha) + V(alpha, b) >= V(a, b) + V(alpha, alpha); terms that break it
    are truncated.
    """

    @abstractmethod
    def costs(
        self, edges: IndexArray, first_labels: IndexArray, second_labels: IndexArray
    ) -> FloatArray:
        """
        Return the costs of label pairs on edges.

        Parameters
        ----------
        edges : IndexArray
            Positions of the edges in the solver's edge list, with shape ``(K,)``.
        first_labels : IndexArray
            Label of the first end of each edge, with shape ``(K,)``; -1 for none.
        second_labels : IndexArray
            Label of the second end of each edge, with shape ``(K,)``; -1 for none.

        Returns
        -------
        FloatArray
            Non-negative costs, with shape ``(K,)``.
        """
