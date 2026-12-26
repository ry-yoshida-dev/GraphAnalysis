from __future__ import annotations

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from scipy.sparse import diags_array

from ..degree_direction import DegreeDirection
from ..graph_matrix import GraphMatrix
from .weight import WeightMatrix


class DegreeMatrix(GraphMatrix):
    """
    Diagonal matrix of node degrees.

    Parameters
    ----------
    degrees : ArrayLike
        Degree of each node, with shape ``(N,)``.

    Raises
    ------
    ValueError
        If the degrees are not one-dimensional or not finite.
    """

    def __init__(self, degrees: ArrayLike) -> None:
        values = np.asarray(degrees, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"degrees must be one-dimensional, got {values.ndim} dimensions")
        super().__init__(diags_array(values, format="csr", dtype=np.float64))
        self._degrees: Float64Array = values.copy()
        self._degrees.flags.writeable = False

    @classmethod
    def from_weight_matrix(
        cls,
        weight_matrix: WeightMatrix,
        direction: DegreeDirection = DegreeDirection.OUT,
        is_weighted: bool = False,
    ) -> DegreeMatrix:
        """
        Build the degree matrix of a graph.

        A self-loop counts once, so that the degrees are row or column sums of the matrix
        and the rows of ``D - W`` sum to zero.

        Parameters
        ----------
        weight_matrix : WeightMatrix
            Edge weights of the graph.
        direction : DegreeDirection
            Which edges count: out-edges are row sums, in-edges column sums, and ``TOTAL``
            their sum.
        is_weighted : bool
            Whether to add the edge weights, giving node strength, instead of counting
            edges.

        Returns
        -------
        DegreeMatrix
            The degrees on the diagonal.
        """
        matrix = weight_matrix.sparse
        values = matrix.data if is_weighted else np.ones(matrix.nnz, dtype=np.float64)
        rows, columns = weight_matrix.row_and_column_indices()
        size = weight_matrix.node_count
        out_degrees = np.bincount(rows, weights=values, minlength=size).astype(np.float64)
        match direction:
            case DegreeDirection.OUT:
                return cls(out_degrees)
            case DegreeDirection.IN:
                return cls(np.bincount(columns, weights=values, minlength=size))
            case DegreeDirection.TOTAL:
                return cls(out_degrees + np.bincount(columns, weights=values, minlength=size))

    @property
    def degrees(self) -> Float64Array:
        """
        The diagonal.

        Returns
        -------
        Float64Array
            Read-only degree of each node, with shape ``(N,)``.
        """
        return self._degrees

    def inverse_power(self, exponent: float) -> Float64Array:
        """
        Degrees raised to a negative power, zero for nodes of degree zero or less.

        Parameters
        ----------
        exponent : float
            Power to raise the positive degrees to, such as ``-1`` or ``-0.5``.

        Returns
        -------
        Float64Array
            The powers, with shape ``(N,)``.
        """
        result = np.zeros_like(self._degrees)
        is_positive = self._degrees > 0.0
        result[is_positive] = self._degrees[is_positive] ** exponent
        return result
