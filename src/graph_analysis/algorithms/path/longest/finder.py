from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....node_selection import selected_nodes
from ...traversal import TopologicalSorter
from .result import LongestPaths


@dataclass(frozen=True)
class LongestPathFinder:
    """
    Longest paths of a directed acyclic graph, such as the critical path of a project plan.

    One pass over the edges in topological order, ``O(N + M)``.

    Attributes
    ----------
    is_weighted : bool
        Whether a path's length is the sum of its edge weights, or its number of edges.
    sorter : TopologicalSorter
        Orders the nodes.
    """

    is_weighted: bool = True
    sorter: TopologicalSorter = field(default_factory=TopologicalSorter)

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        ParameterValidator.require_instances(TopologicalSorter, sorter=self.sorter)

    def find(self, adjacency: AdjacencyMatrix, sources: ArrayLike | None = None) -> LongestPaths:
        """
        Find the longest path to every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Directed acyclic graph. Weights may be negative.
        sources : ArrayLike | None
            Nodes a path may start from. ``None`` lets it start anywhere.

        Returns
        -------
        LongestPaths
            The paths.

        Raises
        ------
        ValueError
            If the graph has a cycle, as every undirected edge is one, or a source is out of
            range.
        """
        order: list[int] = self.sorter.sort(adjacency).tolist()
        matrix = adjacency.sparse
        pointers: list[int] = matrix.indptr.tolist()
        targets: list[int] = matrix.indices.tolist()
        weights: list[float] = (matrix.data if self.is_weighted else np.ones(matrix.nnz)).tolist()
        distances = [-math.inf] * adjacency.node_count
        for source in selected_nodes(sources, adjacency.node_count).tolist():
            distances[source] = 0.0
        predecessors = [-1] * adjacency.node_count
        for node in order:
            distance = distances[node]
            if distance == -math.inf:
                continue
            for position in range(pointers[node], pointers[node + 1]):
                target = targets[position]
                reached = distance + weights[position]
                if reached > distances[target]:
                    distances[target] = reached
                    predecessors[target] = node
        return LongestPaths(
            np.array(distances, dtype=np.float64), np.array(predecessors, dtype=np.intp)
        )
