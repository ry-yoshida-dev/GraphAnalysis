from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .....graphs.graph import Graph


class BetweennessSolver(ABC):
    """Computes unnormalized shortest path betweenness."""

    @abstractmethod
    def solve(self, graph: Graph, is_weighted: bool) -> Float64Array:
        """
        Compute betweenness.

        Parameters
        ----------
        graph : Graph
            Graph to analyze. Weighted paths need positive weights.
        is_weighted : bool
            Whether a path's length is the sum of its edge weights, or its number of edges.

        Returns
        -------
        Float64Array
            Number of shortest paths through each node, summed over node pairs with each
            path split evenly among equally short alternatives, with shape ``(N,)``. An
            undirected pair counts once.
        """
