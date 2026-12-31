from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray

from ...matrix.matrices.adjacency import AdjacencyMatrix
from .search import CliqueSearch


@dataclass(frozen=True)
class MaximumCliqueFinder:
    """
    Largest group of nodes that are all joined to each other.

    An exact branch and bound after Tomita. The nodes are taken in degeneracy order, so each
    search covers only the few later neighbors of one node, which keeps large sparse graphs
    fast; the time grows exponentially with the size of dense parts.
    """

    def find(self, adjacency: AdjacencyMatrix) -> IndexArray:
        """
        Find a maximum clique.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph, whose weights and self-loops do not matter.

        Returns
        -------
        IndexArray
            Nodes of one of the largest cliques, ascending. Empty only for a graph without
            nodes.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("cliques are defined here for undirected graphs; call symmetrized()")
        if adjacency.node_count == 0:
            return np.empty(0, dtype=np.intp)
        matrix = adjacency.without_self_loops().sparse
        pointers: list[int] = matrix.indptr.tolist()
        indices: list[int] = matrix.indices.tolist()
        neighbors = [
            indices[pointers[node] : pointers[node + 1]] for node in range(adjacency.node_count)
        ]
        order = self._degeneracy_order(neighbors)
        places = [0] * len(order)
        for place, node in enumerate(order):
            places[node] = place
        best = [order[-1]]
        # The last nodes are in the densest part, so large cliques are found early.
        for node in reversed(order):
            later = [other for other in neighbors[node] if places[other] > places[node]]
            if len(later) < len(best):
                continue
            clique = CliqueSearch(later, neighbors).larger_than(len(best) - 1)
            if clique:
                best = [node, *clique]
        return np.array(sorted(best), dtype=np.intp)

    @staticmethod
    def _degeneracy_order(neighbors: list[list[int]]) -> list[int]:
        # Repeatedly takes a node with the fewest neighbors left, from buckets by degree.
        degrees = [len(adjacent) for adjacent in neighbors]
        buckets: list[list[int]] = [[] for _ in range(max(degrees) + 1)]
        for node, degree in enumerate(degrees):
            buckets[degree].append(node)
        is_taken = [False] * len(neighbors)
        order: list[int] = []
        lowest = 0
        while len(order) < len(neighbors):
            while not buckets[lowest]:
                lowest += 1
            node = buckets[lowest].pop()
            if is_taken[node] or degrees[node] != lowest:
                continue
            is_taken[node] = True
            order.append(node)
            for other in neighbors[node]:
                if not is_taken[other]:
                    degrees[other] -= 1
                    buckets[degrees[other]].append(other)
            lowest = max(lowest - 1, 0)
        return order
