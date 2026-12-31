from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..edges.merge_rule import EdgeMergeRule
from ..matrix import Matrix
from ..node_indices import validate_node_indices


class BiadjacencyMatrix(Matrix):
    """
    Edge weights of a bipartite graph, left nodes as rows and right nodes as columns.

    As in a :class:`WeightMatrix`, a stored entry is an edge, including one of weight zero.

    Parameters
    ----------
    matrix : SparseInput
        ``(L, R)`` sparse matrix of edge weights.

    Raises
    ------
    ValueError
        If a weight is not finite.
    """

    @classmethod
    def from_edges(
        cls,
        left_count: int,
        right_count: int,
        lefts: ArrayLike,
        rights: ArrayLike,
        weights: ArrayLike | None = None,
        merge_rule: EdgeMergeRule = EdgeMergeRule.SUM,
    ) -> BiadjacencyMatrix:
        """
        Build a biadjacency matrix from edge arrays.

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
        BiadjacencyMatrix
            The matrix.

        Raises
        ------
        ValueError
            If a count is negative, the arrays differ in shape, a node is out of range, or a
            weight is not finite.
        """
        if left_count < 0 or right_count < 0:
            raise ValueError(f"node counts must be non-negative, got {left_count}, {right_count}")
        rows = validate_node_indices(lefts, left_count)
        columns = validate_node_indices(rights, right_count)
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
        merged = merge_rule.merged_matrix(weight_array, rows, columns, (left_count, right_count))
        return cls(merged)

    @property
    def left_count(self) -> int:
        """
        Number of left nodes.

        Returns
        -------
        int
            Rows of the matrix.
        """
        return self.shape[0]

    @property
    def right_count(self) -> int:
        """
        Number of right nodes.

        Returns
        -------
        int
            Columns of the matrix.
        """
        return self.shape[1]
