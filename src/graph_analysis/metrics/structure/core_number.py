from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IndexArray
from parameter_validator import ParameterValidator

from ...matrix.coordinates import row_columns
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.type_alias import SparseMatrix


@dataclass(frozen=True)
class CoreNumber:
    """
    Largest ``k`` for which a node lies in the ``k``-core.

    The ``k``-core is the maximal subgraph whose nodes all have degree at least ``k``;
    weights and self-loops are ignored. Peels the graph as Batagelj and Zaversnik do,
    ``O(N + M)``, but removes every node at the current level together, so that each round
    is one vectorized step. A graph like a long path removes only a few nodes per round, so
    once the rounds smaller than ``minimum_batch_size`` add up to one per
    ``minimum_batch_size`` remaining nodes, the rest is peeled node by node with Batagelj
    and Zaversnik's bucket queue. Small rounds have then cost about as much as the node by
    node peel will, so neither part can dominate, and the whole stays ``O(N + M)``.

    Attributes
    ----------
    minimum_batch_size : int
        Rounds that remove fewer nodes count as small, positive.
    """

    minimum_batch_size: int = 64

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(minimum_batch_size=self.minimum_batch_size)
        if self.minimum_batch_size < 1:
            raise ValueError(f"minimum_batch_size must be positive, got {self.minimum_batch_size}")

    def compute(self, adjacency: AdjacencyMatrix) -> IndexArray:
        """
        Core number of every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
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
        if not adjacency.is_symmetric:
            raise ValueError(
                "core numbers are defined here for undirected graphs; call symmetrized()"
            )
        neighbors = adjacency.to_adjacency().without_self_loops().sparse
        degrees = np.diff(neighbors.indptr).astype(np.intp)
        cores = np.zeros(adjacency.node_count, dtype=np.intp)
        is_remaining = np.ones(adjacency.node_count, dtype=np.bool_)
        remaining_count = adjacency.node_count
        small_round_count = 0
        level = 0
        while np.any(is_remaining):
            level = max(level, int(degrees[is_remaining].min()))
            frontier = np.flatnonzero(is_remaining & (degrees <= level))
            while frontier.size > 0:
                if frontier.size < self.minimum_batch_size:
                    small_round_count += 1
                    if small_round_count * self.minimum_batch_size >= remaining_count:
                        self._peel_sequentially(neighbors, degrees, is_remaining, level, cores)
                        return cores
                cores[frontier] = level
                is_remaining[frontier] = False
                remaining_count -= frontier.size
                adjacent = row_columns(neighbors, frontier)
                touched, decrements = np.unique(
                    adjacent[is_remaining[adjacent]], return_counts=True
                )
                degrees[touched] -= decrements
                frontier = touched[degrees[touched] <= level]
        return cores

    def core(self, adjacency: AdjacencyMatrix, k: int) -> IndexArray:
        """
        Nodes of the ``k``-core.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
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
        return np.flatnonzero(self.compute(adjacency) >= k)

    @staticmethod
    def _peel_sequentially(
        neighbors: SparseMatrix,
        degrees: IndexArray,
        is_remaining: BoolArray,
        level: int,
        cores: IndexArray,
    ) -> None:
        # Every node removed so far has a core number below or at ``level`` and every
        # remaining one at least ``level``; for ``j > level`` the j-core lies among the
        # remaining nodes, so their core numbers are ``level`` or their core numbers within
        # the remaining subgraph, whichever is larger.
        indptr: list[int] = neighbors.indptr.tolist()
        indices: list[int] = neighbors.indices.tolist()
        remaining: list[bool] = is_remaining.tolist()
        degree: list[int] = degrees.tolist()
        nodes = np.flatnonzero(is_remaining)
        order: list[int] = nodes[np.argsort(degrees[nodes], kind="stable")].tolist()
        position = [0] * len(degree)
        for index, node in enumerate(order):
            position[node] = index
        bin_starts = [0] * (max(degree[node] for node in order) + 2)
        for node in order:
            bin_starts[degree[node] + 1] += 1
        for value in range(1, len(bin_starts)):
            bin_starts[value] += bin_starts[value - 1]
        result: list[int] = []
        for index in range(len(order)):
            node = order[index]
            node_degree = degree[node]
            result.append(max(level, node_degree))
            remaining[node] = False
            for neighbor in indices[indptr[node] : indptr[node + 1]]:
                neighbor_degree = degree[neighbor]
                if not remaining[neighbor] or neighbor_degree <= node_degree:
                    continue
                # Move the neighbor to the front of its bucket, then shrink the bucket by one.
                front = bin_starts[neighbor_degree]
                swapped = order[front]
                neighbor_position = position[neighbor]
                if swapped != neighbor:
                    order[front], order[neighbor_position] = neighbor, swapped
                    position[neighbor], position[swapped] = front, neighbor_position
                bin_starts[neighbor_degree] = front + 1
                degree[neighbor] = neighbor_degree - 1
        cores[np.asarray(order, dtype=np.intp)] = np.asarray(result, dtype=np.intp)
