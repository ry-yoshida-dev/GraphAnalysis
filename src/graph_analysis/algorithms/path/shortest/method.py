from __future__ import annotations

from enum import Enum
from typing import Literal


class ShortestPathMethod(Enum):
    """
    Algorithm that computes shortest path distances.

    All are exact. ``N`` is the number of nodes, ``M`` the number of edges and ``S`` the
    number of sources.

    Attributes
    ----------
    AUTO : ShortestPathMethod
        Let SciPy choose from the graph: Johnson's algorithm when a weight is negative,
        otherwise Dijkstra's or Floyd-Warshall by density. The default.
    DIJKSTRA : ShortestPathMethod
        Dijkstra's algorithm with a Fibonacci heap, ``O(S (M + N log N))``. Needs
        non-negative weights. The fastest for sparse graphs and few sources, and the only
        method that stops at a distance limit.
    BELLMAN_FORD : ShortestPathMethod
        ``O(S N M)``. Allows negative weights and detects negative cycles. Suited to one
        source on a small graph with negative weights.
    JOHNSON : ShortestPathMethod
        Reweights the edges with one Bellman-Ford pass, then runs Dijkstra from each
        source, ``O(N M + S (M + N log N))``. Allows negative weights; the best choice for
        many sources on a sparse graph with negative weights.
    FLOYD_WARSHALL : ShortestPathMethod
        ``O(N^3)`` time and ``O(N^2)`` memory, always for every pair of nodes. Allows
        negative weights. Competitive only for small dense graphs.
    """

    AUTO = "auto"
    DIJKSTRA = "dijkstra"
    BELLMAN_FORD = "bellman_ford"
    JOHNSON = "johnson"
    FLOYD_WARSHALL = "floyd_warshall"

    @property
    def is_negative_weight_allowed(self) -> bool:
        """
        Whether the method handles negative edge weights.

        Returns
        -------
        bool
            ``False`` only for Dijkstra's algorithm.
        """
        return self is not ShortestPathMethod.DIJKSTRA

    @property
    def scipy_code(self) -> Literal["auto", "D", "BF", "J", "FW"]:
        """
        Name of the method in ``scipy.sparse.csgraph.shortest_path``.

        Returns
        -------
        Literal["auto", "D", "BF", "J", "FW"]
            The SciPy method code.
        """
        match self:
            case ShortestPathMethod.AUTO:
                return "auto"
            case ShortestPathMethod.DIJKSTRA:
                return "D"
            case ShortestPathMethod.BELLMAN_FORD:
                return "BF"
            case ShortestPathMethod.JOHNSON:
                return "J"
            case ShortestPathMethod.FLOYD_WARSHALL:
                return "FW"
