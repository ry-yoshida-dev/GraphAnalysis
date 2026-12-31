from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ...matrix.matrices.adjacency import AdjacencyMatrix
from .triangle_count import TriangleCount


@dataclass(frozen=True)
class ClusteringCoefficient:
    """
    How close each node's neighbors are to forming a clique (Watts and Strogatz).

    Weights and self-loops are ignored. The local coefficient of a node of degree ``k`` in
    ``t`` triangles is ``2 t / (k (k - 1))``, and zero below degree two, as in NetworkX.

    Attributes
    ----------
    triangle_count : TriangleCount
        How the triangles are counted.
    """

    triangle_count: TriangleCount = field(default_factory=TriangleCount)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(TriangleCount, triangle_count=self.triangle_count)

    def compute(self, adjacency: AdjacencyMatrix) -> Float64Array:
        """
        Local clustering coefficient of every node.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph.

        Returns
        -------
        Float64Array
            Coefficients in ``[0, 1]``, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        triangles = self.triangle_count.compute(adjacency).astype(np.float64)
        pairs = self._neighbor_pairs(adjacency)
        return np.divide(triangles, pairs, out=np.zeros_like(triangles), where=pairs > 0.0)

    def average(self, adjacency: AdjacencyMatrix) -> float:
        """
        Mean local coefficient, nodes below degree two included as zeros.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph.

        Returns
        -------
        float
            The average, zero for a graph without nodes.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        coefficients = self.compute(adjacency)
        return float(coefficients.mean()) if coefficients.size > 0 else 0.0

    def transitivity(self, adjacency: AdjacencyMatrix) -> float:
        """
        Global coefficient: three times the triangles over the connected triples.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph.

        Returns
        -------
        float
            The transitivity, zero without connected triples.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        triangles = float(self.triangle_count.compute(adjacency).sum())
        pairs = float(self._neighbor_pairs(adjacency).sum())
        return triangles / pairs if pairs > 0.0 else 0.0

    @staticmethod
    def _neighbor_pairs(adjacency: AdjacencyMatrix) -> Float64Array:
        # Called after the triangle count, which refuses directed graphs.
        degrees = np.diff(adjacency.to_adjacency().without_self_loops().sparse.indptr)
        return np.asarray(degrees * (degrees - 1) / 2.0, dtype=np.float64)
