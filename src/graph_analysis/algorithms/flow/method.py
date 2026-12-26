from __future__ import annotations

from enum import Enum
from typing import Literal


class MaximumFlowMethod(Enum):
    """
    Augmenting path algorithm that computes a maximum flow.

    Both are exact on integer capacities.

    Attributes
    ----------
    DINIC : MaximumFlowMethod
        Blocking flows along BFS level graphs, ``O(N^2 M)`` and far faster in practice, in
        particular ``O(M sqrt(N))`` on unit-capacity graphs. The default.
    EDMONDS_KARP : MaximumFlowMethod
        Shortest augmenting paths one at a time, ``O(N M^2)``. Simple and predictable;
        competitive on graphs with few augmenting paths.
    """

    DINIC = "dinic"
    EDMONDS_KARP = "edmonds_karp"

    @property
    def scipy_code(self) -> Literal["dinic", "edmonds_karp"]:
        """
        Name of the method in ``scipy.sparse.csgraph.maximum_flow``.

        Returns
        -------
        Literal["dinic", "edmonds_karp"]
            The SciPy method code.
        """
        match self:
            case MaximumFlowMethod.DINIC:
                return "dinic"
            case MaximumFlowMethod.EDMONDS_KARP:
                return "edmonds_karp"
