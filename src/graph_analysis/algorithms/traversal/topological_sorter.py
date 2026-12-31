from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from parameter_validator import ParameterValidator

from ...matrix.coordinates import row_columns
from ...matrix.degree_direction import DegreeDirection
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.matrices.degree import DegreeMatrix
from ...matrix.type_alias import SparseMatrix


@dataclass(frozen=True)
class TopologicalSorter:
    """
    Orders the nodes of a directed acyclic graph so that every edge points forward.

    Kahn's algorithm, processed one level at a time: all nodes whose predecessors are
    placed join the order together, so each level costs a few array operations over its
    out-edges instead of one step per node, ``O(N + M)`` in all. A graph like a long path
    has levels of a few nodes each, so once the levels smaller than ``minimum_batch_size``
    add up to one per ``minimum_batch_size`` unplaced nodes, the rest is placed node by
    node. Small levels have then cost about as much as the node by node search will, so
    neither part can dominate, and the whole stays ``O(N + M)``.

    Attributes
    ----------
    minimum_batch_size : int
        Levels with fewer nodes count as small, positive.
    """

    minimum_batch_size: int = 64

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(minimum_batch_size=self.minimum_batch_size)
        if self.minimum_batch_size < 1:
            raise ValueError(f"minimum_batch_size must be positive, got {self.minimum_batch_size}")

    def levels(self, adjacency: AdjacencyMatrix) -> IndexArray:
        """
        Longest-path level of each node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Directed acyclic graph.

        Returns
        -------
        IndexArray
            ``levels[v]`` is the number of edges on the longest path ending at ``v``, with
            shape ``(N,)``. Nodes of one level have no edge between them, so they can be
            processed in parallel.

        Raises
        ------
        ValueError
            If the graph has a cycle, as every undirected edge is one.
        """
        matrix = adjacency.sparse
        remaining = DegreeMatrix.from_adjacency(adjacency, DegreeDirection.IN).degrees.astype(
            np.intp
        )
        levels = np.full(adjacency.node_count, -1, dtype=np.intp)
        frontier = np.flatnonzero(remaining == 0)
        level = 0
        unplaced_count = adjacency.node_count
        small_level_count = 0
        while frontier.size > 0:
            if frontier.size < self.minimum_batch_size:
                small_level_count += 1
                if small_level_count * self.minimum_batch_size >= unplaced_count:
                    self._place_sequentially(matrix, remaining, frontier, level, levels)
                    break
            levels[frontier] = level
            unplaced_count -= frontier.size
            targets = row_columns(matrix, frontier)
            # Count per touched node only, so each level costs its own edges, not N.
            touched, decrements = np.unique(targets, return_counts=True)
            remaining[touched] -= decrements
            frontier = touched[remaining[touched] == 0]
            level += 1
        if np.any(levels < 0):
            raise ValueError("the graph has a cycle, so no topological order exists")
        return levels

    def sort(self, adjacency: AdjacencyMatrix) -> IndexArray:
        """
        Order the nodes topologically.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Directed acyclic graph.

        Returns
        -------
        IndexArray
            Every node once, each after all nodes with an edge into it. Nodes are grouped by
            :meth:`levels`, ascending node index within a level.

        Raises
        ------
        ValueError
            If the graph has a cycle, as every undirected edge is one.
        """
        return np.argsort(self.levels(adjacency), kind="stable")

    @staticmethod
    def _place_sequentially(
        matrix: SparseMatrix,
        remaining: IndexArray,
        frontier: IndexArray,
        level: int,
        levels: IndexArray,
    ) -> None:
        # Kahn's algorithm one node at a time from the current frontier: a node is taken once
        # all its predecessors are, so its level is final by then.
        indptr: list[int] = matrix.indptr.tolist()
        indices: list[int] = matrix.indices.tolist()
        in_degree: list[int] = remaining.tolist()
        level_of: list[int] = levels.tolist()
        queue: list[int] = frontier.tolist()
        for node in queue:
            level_of[node] = level
        for node in queue:
            next_level = level_of[node] + 1
            for target in indices[indptr[node] : indptr[node + 1]]:
                if level_of[target] < next_level:
                    level_of[target] = next_level
                in_degree[target] -= 1
                if in_degree[target] == 0:
                    queue.append(target)
        placed = np.asarray(queue, dtype=np.intp)
        levels[placed] = np.asarray(level_of, dtype=np.intp)[placed]
