from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import FloatArray, Int64Array
from numpy.typing import ArrayLike

from ...matrices.coordinates import compressed_matrix, grouped_matrix
from ...matrices.type_alias import SparseMatrix


class EdgeMergeRule(Enum):
    """
    How the weights of edges that join the same ordered pair of nodes combine into one.

    Applies to repeated edges given to :meth:`Graph.from_edges`, and to the two directions of
    a node pair when :meth:`Graph.to_undirected` drops the direction of a graph.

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

    def merge(self, keys: Int64Array, weights: FloatArray) -> tuple[Int64Array, FloatArray]:
        """
        Combine the weights that share a key.

        Parameters
        ----------
        keys : Int64Array
            Key of each weight, with shape ``(M,)``.
        weights : FloatArray
            Weights to combine, with shape ``(M,)``.

        Returns
        -------
        tuple[Int64Array, FloatArray]
            The distinct keys in ascending order and the combined weight of each.

        Raises
        ------
        ValueError
            If the arrays differ in shape or are not one-dimensional.
        """
        if keys.shape != weights.shape or keys.ndim != 1:
            raise ValueError(
                f"keys and weights must be one-dimensional with the same shape, got "
                f"{keys.shape} and {weights.shape}"
            )
        values = weights.astype(np.float64, copy=False)
        if keys.size == 0:
            return keys.copy(), values.copy()
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        is_group_start = np.empty(sorted_keys.shape, dtype=np.bool_)
        is_group_start[0] = True
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=is_group_start[1:])
        starts = np.flatnonzero(is_group_start)
        return sorted_keys[starts], self._reduced(values[order], starts)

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

    def merge_coordinates(
        self, rows: Int64Array, columns: Int64Array, weights: FloatArray, width: int
    ) -> tuple[Int64Array, Int64Array, FloatArray]:
        """
        Combine the weights of entries that share a row and a column.

        Parameters
        ----------
        rows : Int64Array
            Row of each entry, with shape ``(M,)``.
        columns : Int64Array
            Column of each entry, with shape ``(M,)``, below ``width``.
        weights : FloatArray
            Weight of each entry, with shape ``(M,)``.
        width : int
            Number of columns.

        Returns
        -------
        tuple[Int64Array, Int64Array, FloatArray]
            Rows, columns and merged weights of the distinct entries, sorted by row and
            then column.
        """
        stride = max(width, 1)
        keys, merged = self.merge(rows * stride + columns, weights)
        merged_rows, merged_columns = np.divmod(keys, stride)
        return merged_rows, merged_columns, merged
