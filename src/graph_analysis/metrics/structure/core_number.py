from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray

from ...graphs.graph import Graph
from ...matrices.coordinates import row_columns


@dataclass(frozen=True)
class CoreNumber:
    """
    Largest ``k`` for which a node lies in the ``k``-core.

    The ``k``-core is the maximal subgraph whose nodes all have degree at least ``k``;
    weights and self-loops are ignored. Peels the graph as Batagelj and Zaversnik do,
    ``O(N + M)``, but removes every node at the current level together, so that each round
    is one vectorized step.
    """

    def compute(self, graph: Graph) -> IndexArray:
        """
        Core number of every node.

        Parameters
        ----------
        graph : Graph
            Undirected graph.

        Returns
        -------
        IndexArray
            Core numbers, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        if graph.is_directed:
            raise ValueError(
                "core numbers are defined here for undirected graphs; call to_undirected()"
            )
        adjacency = graph.adjacency_matrix.without_self_loops().sparse
        degrees = np.diff(adjacency.indptr).astype(np.intp)
        cores = np.zeros(graph.node_count, dtype=np.intp)
        is_remaining = np.ones(graph.node_count, dtype=np.bool_)
        level = 0
        while np.any(is_remaining):
            level = max(level, int(degrees[is_remaining].min()))
            frontier = np.flatnonzero(is_remaining & (degrees <= level))
            while frontier.size > 0:
                cores[frontier] = level
                is_remaining[frontier] = False
                neighbors = row_columns(adjacency, frontier)
                touched, decrements = np.unique(
                    neighbors[is_remaining[neighbors]], return_counts=True
                )
                degrees[touched] -= decrements
                frontier = touched[degrees[touched] <= level]
        return cores

    def core(self, graph: Graph, k: int) -> IndexArray:
        """
        Nodes of the ``k``-core.

        Parameters
        ----------
        graph : Graph
            Undirected graph.
        k : int
            Minimum degree, non-negative.

        Returns
        -------
        IndexArray
            Nodes whose core number is at least ``k``, ascending.

        Raises
        ------
        ValueError
            If ``k`` is negative or the graph is directed.
        """
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        return np.flatnonzero(self.compute(graph) >= k)
