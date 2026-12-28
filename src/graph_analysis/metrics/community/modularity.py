from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from parameter_validator import ParameterValidator

from ...algorithms.node_partition import NodePartition
from ...matrix.matrices.adjacency import AdjacencyMatrix


@dataclass(frozen=True)
class Modularity:
    """
    How much more weight a partition keeps inside its groups than chance would (Newman).

    For an undirected graph with total edge weight ``m`` and weighted degrees ``d``,
    ``Q = sum_c [ L_c / m - resolution * (d_c / 2m)^2 ]``, where ``L_c`` is the weight inside
    group ``c`` and ``d_c`` its degree sum. A directed graph compares each edge with its
    source's out-degree and its target's in-degree,
    ``Q = sum_c [ L_c / m - resolution * out_c in_c / m^2 ]``. Self-loops count once in
    ``L_c`` and ``m``, and twice in an undirected degree, as in NetworkX and igraph.

    Attributes
    ----------
    resolution : float
        Weight of the chance term, positive. Values above one favor smaller groups.
    is_weighted : bool
        Whether edges count by their weight, which must then be non-negative.
    """

    resolution: float = 1.0
    is_weighted: bool = True

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(resolution=self.resolution)
        ParameterValidator.require_booleans(is_weighted=self.is_weighted)
        if not self.resolution > 0.0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")

    def compute(self, adjacency: AdjacencyMatrix, partition: NodePartition) -> float:
        """
        Score a partition.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph the partition splits.
        partition : NodePartition
            Groups of the nodes.

        Returns
        -------
        float
            The modularity, at most one. Zero for a graph without edge weight, as in
            NetworkX.

        Raises
        ------
        ValueError
            If the partition does not cover the graph's nodes, or a used weight is negative.
        """
        partition.check_covers(adjacency.node_count)
        if self.is_weighted and not adjacency.is_nonnegative:
            raise ValueError("modularity needs non-negative weights")
        matrix = adjacency if self.is_weighted else adjacency.to_adjacency()
        rows, columns = matrix.row_and_column_indices()
        weights = matrix.sparse.data
        labels = partition.labels
        count = partition.count
        is_inside = labels[rows] == labels[columns]
        inside = np.bincount(labels[rows[is_inside]], weights[is_inside], minlength=count)
        out_degrees = np.bincount(labels[rows], weights, minlength=count)
        in_degrees = np.bincount(labels[columns], weights, minlength=count)
        if not adjacency.is_symmetric:
            total = float(weights.sum())
            if total <= 0.0:
                return 0.0
            chance = out_degrees * in_degrees / total**2
            return float(np.sum(inside / total - self.resolution * chance))
        # The symmetric matrix stores each edge twice and each self-loop once.
        is_loop = rows == columns
        loop_inside = np.bincount(labels[rows[is_loop]], weights[is_loop], minlength=count)
        total = (float(weights.sum()) + float(weights[is_loop].sum())) / 2.0
        if total <= 0.0:
            return 0.0
        inside_weight = (inside + loop_inside) / 2.0
        degree_sums = out_degrees + loop_inside
        chance = (degree_sums / (2.0 * total)) ** 2
        return float(np.sum(inside_weight / total - self.resolution * chance))
