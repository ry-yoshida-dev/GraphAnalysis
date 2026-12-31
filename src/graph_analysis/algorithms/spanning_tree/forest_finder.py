from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator
from scipy.sparse import csgraph

from ...matrix.coordinates import coordinate_matrix
from ...matrix.edges.direction import EdgeDirection
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.matrices.weight import WeightMatrix
from .objective import SpanningTreeObjective


@dataclass(frozen=True)
class SpanningForestFinder:
    """
    Optimal spanning forest of an undirected graph: one spanning tree per component.

    Kruskal's algorithm in ``O(M log M)``. A spanning tree depends only on the order of the
    edge weights, so the weights are replaced by their ranks before the search. That keeps
    the result exact for every weight, including zero and negative weights, which SciPy
    would otherwise drop or mishandle, and turns the maximum tree into a minimum one without
    rounding.

    Attributes
    ----------
    objective : SpanningTreeObjective
        Whether to minimize or maximize the total weight.
    """

    objective: SpanningTreeObjective = SpanningTreeObjective.MINIMUM

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(SpanningTreeObjective, objective=self.objective)

    def find(self, adjacency: AdjacencyMatrix) -> WeightMatrix:
        """
        Find the spanning forest.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph. Self-loops never belong to a tree.

        Returns
        -------
        WeightMatrix
            Undirected forest on the same nodes, with their labels and the original weights of
            its edges.

        Raises
        ------
        ValueError
            If the graph is directed: its optimal spanning structure is an arborescence,
            which :class:`ArborescenceFinder` computes.
        """
        if not adjacency.is_symmetric:
            raise ValueError(
                "spanning trees are defined here for undirected graphs; call symmetrized()"
            )
        edges = adjacency.edges()
        is_loop = edges.sources == edges.targets
        sources, targets = edges.sources[~is_loop], edges.targets[~is_loop]
        weights = edges.weights[~is_loop]
        ordered = weights if self.objective is SpanningTreeObjective.MINIMUM else -weights
        _, ranks = np.unique(ordered, return_inverse=True)
        ranked = coordinate_matrix(
            ranks + 1.0, sources, targets, (adjacency.node_count, adjacency.node_count)
        )
        tree = csgraph.minimum_spanning_tree(ranked).tocoo()
        rows, columns = tree.row.astype(np.intp), tree.col.astype(np.intp)
        tree_weights = adjacency.entries(rows, columns)
        return WeightMatrix.from_edges(
            adjacency.node_count,
            rows,
            columns,
            tree_weights,
            EdgeDirection.UNDIRECTED,
            labels=adjacency.labels,
        )
