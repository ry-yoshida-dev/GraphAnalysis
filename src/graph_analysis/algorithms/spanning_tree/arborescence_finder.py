from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.matrices.weight import WeightMatrix
from ...node_selection import selected_nodes
from .cycle_contraction import lightest_entering_edges
from .objective import SpanningTreeObjective


@dataclass(frozen=True)
class ArborescenceFinder:
    """
    Optimal arborescence of a directed graph: a tree with a path from its root to every node.

    Edmonds' algorithm, by growing paths against the edges as Gabow, Galil, Spencer and Tarjan
    do: every node takes its best edge in, and each cycle this makes is merged into one node.

    Attributes
    ----------
    objective : SpanningTreeObjective
        Whether to minimize or maximize the total weight.
    """

    objective: SpanningTreeObjective = SpanningTreeObjective.MINIMUM

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(SpanningTreeObjective, objective=self.objective)

    def find(self, adjacency: AdjacencyMatrix, root: int) -> WeightMatrix:
        """
        Find the arborescence.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to span. An undirected edge can be used either way.
        root : int
            Node every path starts from.

        Returns
        -------
        WeightMatrix
            Directed tree on the same nodes, with their labels and the original weights of its
            edges.

        Raises
        ------
        ValueError
            If the root is out of range or does not reach every node.
        """
        root = int(selected_nodes([root], adjacency.node_count)[0])
        reached = csgraph.breadth_first_order(
            adjacency.sparse, root, directed=True, return_predecessors=False
        )
        if reached.size < adjacency.node_count:
            raise ValueError(f"the root {root} does not reach every node")
        sources, targets = adjacency.row_and_column_indices()
        weights = np.asarray(adjacency.sparse.data, dtype=np.float64)
        if self.objective is SpanningTreeObjective.MAXIMUM:
            weights = -weights
        chosen = lightest_entering_edges(sources, targets, weights, adjacency.node_count, root)
        return WeightMatrix.from_edges(
            adjacency.node_count,
            sources[chosen],
            targets[chosen],
            adjacency.sparse.data[chosen],
            labels=adjacency.labels,
        )
