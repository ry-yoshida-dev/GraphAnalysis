from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..matrices import BiadjacencyMatrix, SparseInput
from ..node_selection import selected_nodes
from .edge_merge_rule import EdgeMergeRule


class BipartiteGraph:
    """
    A weighted bipartite graph: a :class:`BiadjacencyMatrix` between left and right nodes.

    Parameters
    ----------
    biadjacency_matrix : BiadjacencyMatrix
        Edge weights, left nodes as rows and right nodes as columns.
    """

    def __init__(self, biadjacency_matrix: BiadjacencyMatrix) -> None:
        self._biadjacency_matrix = biadjacency_matrix

    @classmethod
    def from_sparse(cls, matrix: SparseInput) -> BipartiteGraph:
        """
        Build a bipartite graph from a sparse biadjacency matrix.

        Parameters
        ----------
        matrix : SparseInput
            ``(L, R)`` sparse matrix whose stored entries are the edges.

        Returns
        -------
        BipartiteGraph
            The graph.
        """
        return cls(BiadjacencyMatrix(matrix))

    @classmethod
    def from_edges(
        cls,
        left_count: int,
        right_count: int,
        lefts: ArrayLike,
        rights: ArrayLike,
        weights: ArrayLike | None = None,
        merge_rule: EdgeMergeRule = EdgeMergeRule.SUM,
    ) -> BipartiteGraph:
        """
        Build a bipartite graph from edge arrays.

        Parameters
        ----------
        left_count : int
            Number of left nodes.
        right_count : int
            Number of right nodes.
        lefts : ArrayLike
            Left node of each edge, with shape ``(M,)``.
        rights : ArrayLike
            Right node of each edge, with shape ``(M,)``.
        weights : ArrayLike | None
            Weight of each edge, with shape ``(M,)``. ``None`` gives every edge weight one.
        merge_rule : EdgeMergeRule
            How the weights of repeated edges combine.

        Returns
        -------
        BipartiteGraph
            The graph.

        Raises
        ------
        ValueError
            If a count is negative, the arrays differ in shape, or a node is out of range.
        """
        if left_count < 0 or right_count < 0:
            raise ValueError(f"node counts must be non-negative, got {left_count}, {right_count}")
        rows = selected_nodes(lefts, left_count).astype(np.int64)
        columns = selected_nodes(rights, right_count).astype(np.int64)
        weight_array = (
            np.ones(rows.shape, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).ravel()
        )
        if not (rows.shape == columns.shape == weight_array.shape):
            raise ValueError(
                f"lefts, rights and weights must have the same shape, got {rows.shape}, "
                f"{columns.shape} and {weight_array.shape}"
            )
        rows, columns, merged = merge_rule.merge_coordinates(
            rows, columns, weight_array, right_count
        )
        return cls(
            BiadjacencyMatrix.from_coordinates(left_count, right_count, rows, columns, merged)
        )

    @property
    def biadjacency_matrix(self) -> BiadjacencyMatrix:
        """
        Edge weights, left nodes as rows and right nodes as columns.

        Returns
        -------
        BiadjacencyMatrix
            The biadjacency matrix.
        """
        return self._biadjacency_matrix

    @property
    def left_count(self) -> int:
        """
        Number of left nodes.

        Returns
        -------
        int
            Rows of the biadjacency matrix.
        """
        return self._biadjacency_matrix.left_count

    @property
    def right_count(self) -> int:
        """
        Number of right nodes.

        Returns
        -------
        int
            Columns of the biadjacency matrix.
        """
        return self._biadjacency_matrix.right_count

    @property
    def edge_count(self) -> int:
        """
        Number of edges.

        Returns
        -------
        int
            Stored entries of the biadjacency matrix.
        """
        return self._biadjacency_matrix.stored_count

    def __repr__(self) -> str:
        return (
            f"BipartiteGraph(left_count={self.left_count}, right_count={self.right_count}, "
            f"edge_count={self.edge_count})"
        )
