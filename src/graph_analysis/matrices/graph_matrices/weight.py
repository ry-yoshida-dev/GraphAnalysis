from __future__ import annotations

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from scipy.sparse import csr_array

from ...node_selection import selected_nodes
from ..coordinates import coordinate_matrix
from ..graph_matrix import GraphMatrix
from ..type_alias import SparseInput, SparseMatrix


class WeightMatrix(GraphMatrix):
    """
    Edge weights of a graph: entry ``(u, v)`` weighs the edge from ``u`` to ``v``.

    The defining matrix of a :class:`Graph`, from which every other matrix is derived. A
    stored entry is an edge, so an edge may weigh zero, and a pair without an entry has no
    edge.

    Parameters
    ----------
    matrix : SparseInput
        Square sparse matrix of edge weights.

    Raises
    ------
    ValueError
        If the matrix is not square or a weight is not finite.
    """

    def __init__(self, matrix: SparseInput) -> None:
        super().__init__(matrix)
        if self.shape[0] != self.shape[1]:
            raise ValueError(f"a weight matrix must be square, got shape {self.shape}")

    @classmethod
    def from_coordinates(
        cls, node_count: int, sources: ArrayLike, targets: ArrayLike, weights: ArrayLike
    ) -> WeightMatrix:
        """
        Build a weight matrix from edge coordinates.

        Parameters
        ----------
        node_count : int
            Number of nodes.
        sources : ArrayLike
            Node each edge starts from, with shape ``(M,)``.
        targets : ArrayLike
            Node each edge ends at, with shape ``(M,)``.
        weights : ArrayLike
            Weight of each edge, with shape ``(M,)``. Repeated edges are added.

        Returns
        -------
        WeightMatrix
            The matrix.
        """
        return cls(coordinate_matrix(weights, sources, targets, (node_count, node_count)))

    @property
    def node_count(self) -> int:
        """
        Number of nodes.

        Returns
        -------
        int
            Size of the matrix.
        """
        return self.shape[0]

    @property
    def is_symmetric(self) -> bool:
        """
        Whether every edge has a reverse edge of equal weight.

        Returns
        -------
        bool
            ``True`` when the matrix equals its transpose exactly, stored zeros included.
        """
        matrix = self.sparse
        transposed: SparseMatrix = csr_array(matrix.T)
        transposed.sort_indices()
        return bool(
            np.array_equal(matrix.indptr, transposed.indptr)
            and np.array_equal(matrix.indices, transposed.indices)
            and np.array_equal(matrix.data, transposed.data)
        )

    @property
    def is_nonnegative(self) -> bool:
        """
        Whether no edge has a negative weight.

        Returns
        -------
        bool
            ``True`` when every weight is at least zero, as Dijkstra's algorithm needs.
        """
        return bool(self.stored_count == 0 or self.sparse.data.min() >= 0.0)

    @property
    def self_loop_count(self) -> int:
        """
        Number of edges from a node to itself.

        Returns
        -------
        int
            Stored diagonal entries.
        """
        rows, columns = self.row_and_column_indices()
        return int(np.count_nonzero(rows == columns))

    def transposed(self) -> WeightMatrix:
        """
        Reverse every edge.

        Returns
        -------
        WeightMatrix
            The transpose.
        """
        return WeightMatrix(self.sparse.T)

    def with_weights(self, weights: Float64Array) -> WeightMatrix:
        """
        Replace the weights, keeping the edges.

        Parameters
        ----------
        weights : Float64Array
            Weight of each stored entry, in storage order, with shape ``(M,)``.

        Returns
        -------
        WeightMatrix
            The reweighted matrix.

        Raises
        ------
        ValueError
            If there is not one weight per edge.
        """
        if weights.shape != (self.stored_count,):
            raise ValueError(
                f"weights must have one entry per edge, got shape {weights.shape} for "
                f"{self.stored_count} edges"
            )
        rows, columns = self.row_and_column_indices()
        return WeightMatrix.from_coordinates(self.node_count, rows, columns, weights)

    def restricted(self, nodes: ArrayLike) -> WeightMatrix:
        """
        Keep the weights among some nodes.

        Parameters
        ----------
        nodes : ArrayLike
            Distinct nodes to keep. Node ``nodes[i]`` becomes node ``i``.

        Returns
        -------
        WeightMatrix
            The weights of the induced subgraph.

        Raises
        ------
        ValueError
            If a node is out of range or repeated.
        """
        node_array = selected_nodes(nodes, self.node_count)
        if np.unique(node_array).size != node_array.size:
            raise ValueError("nodes must be distinct")
        return WeightMatrix(self.sparse[node_array][:, node_array])
