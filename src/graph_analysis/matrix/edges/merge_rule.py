from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import FloatArray, Int64Array
from numpy.typing import ArrayLike

from ..coordinates import compressed_matrix, grouped_matrix
from ..type_alias import SparseMatrix


class EdgeMergeRule(Enum):
    """
    How the weights of edges that join the same ordered pair of nodes combine into one.

    Applies to repeated edges given to :meth:`WeightMatrix.from_edges`, and to the two directions of
    a node pair when :meth:`AdjacencyMatrix.symmetrized` drops their direction.

    Attributes
    ----------
    SUM : EdgeMergeRule
        Add the weights. Suited to counts and capacities, such as co-occurrences or the
        parallel lanes of a road.
    MINIMUM : EdgeMergeRule
        Keep the smallest weight. Suited to distances and costs: the cheapest connection
        wins.
    MAXIMUM : EdgeMergeRule
        Keep the largest weight. Suited to similarities and strengths.
    MEAN : EdgeMergeRule
        Average the weights.
    """

    SUM = "sum"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"
    MEAN = "mean"

    def merged_matrix(
        self, weights: ArrayLike, rows: ArrayLike, columns: ArrayLike, shape: tuple[int, int]
    ) -> SparseMatrix:
        """
        Build a CSR matrix from coordinates, combining repeated coordinates by this rule.

        Parameters
        ----------
        weights : ArrayLike
            Weight of each entry, with shape ``(M,)``.
        rows : ArrayLike
            Row of each entry, with shape ``(M,)``, in ``[0, shape[0])``.
        columns : ArrayLike
            Column of each entry, with shape ``(M,)``, in ``[0, shape[1])``.
        shape : tuple[int, int]
            Shape of the matrix.

        Returns
        -------
        SparseMatrix
            A canonical CSR matrix with one entry per distinct coordinate. Stored zeros are
            kept.
        """
        grouped = grouped_matrix(weights, rows, columns, shape)
        indices = grouped.indices
        indptr = grouped.indptr
        if indices.size == 0:
            return grouped
        is_group_start = np.empty(indices.shape, dtype=np.bool_)
        is_group_start[0] = True
        np.not_equal(indices[1:], indices[:-1], out=is_group_start[1:])
        row_starts = indptr[:-1][np.diff(indptr) > 0]
        is_group_start[row_starts] = True
        starts = np.flatnonzero(is_group_start)
        if starts.size == indices.size:
            return grouped
        cumulative = np.concatenate([[0], np.cumsum(is_group_start)]).astype(indptr.dtype)
        merged = np.asarray(self._reduced(grouped.data, starts), dtype=np.float64)
        return compressed_matrix(merged, indices[starts], cumulative[indptr], shape)

    def _reduced(self, sorted_values: FloatArray, starts: Int64Array) -> FloatArray:
        match self:
            case EdgeMergeRule.SUM:
                return np.add.reduceat(sorted_values, starts)
            case EdgeMergeRule.MINIMUM:
                return np.minimum.reduceat(sorted_values, starts)
            case EdgeMergeRule.MAXIMUM:
                return np.maximum.reduceat(sorted_values, starts)
            case EdgeMergeRule.MEAN:
                counts = np.diff(np.append(starts, sorted_values.size))
                return np.add.reduceat(sorted_values, starts) / counts
