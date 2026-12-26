from __future__ import annotations

import numpy as np

from ..graph_matrix import GraphMatrix
from .weight import WeightMatrix


class AdjacencyMatrix(GraphMatrix):
    """
    Which node pairs an edge joins: one at every edge, whatever its weight.

    Parameters
    ----------
    matrix : SparseInput
        Square sparse matrix with one at every edge.
    """

    @classmethod
    def from_weight_matrix(cls, weight_matrix: WeightMatrix) -> AdjacencyMatrix:
        """
        Build the adjacency matrix of a graph.

        Parameters
        ----------
        weight_matrix : WeightMatrix
            Edge weights of the graph.

        Returns
        -------
        AdjacencyMatrix
            One at every stored entry of ``weight_matrix``, including edges of weight zero.
        """
        rows, columns = weight_matrix.row_and_column_indices()
        ones = np.ones(weight_matrix.stored_count, dtype=np.float64)
        return cls(
            WeightMatrix.from_coordinates(weight_matrix.node_count, rows, columns, ones).sparse
        )
