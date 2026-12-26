from __future__ import annotations

from numpy.typing import ArrayLike

from ..coordinates import coordinate_matrix
from ..graph_matrix import GraphMatrix


class BiadjacencyMatrix(GraphMatrix):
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
    def from_coordinates(
        cls,
        left_count: int,
        right_count: int,
        lefts: ArrayLike,
        rights: ArrayLike,
        weights: ArrayLike,
    ) -> BiadjacencyMatrix:
        """
        Build a biadjacency matrix from edge coordinates.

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
        weights : ArrayLike
            Weight of each edge, with shape ``(M,)``. Repeated edges are added.

        Returns
        -------
        BiadjacencyMatrix
            The matrix.
        """
        return cls(coordinate_matrix(weights, lefts, rights, (left_count, right_count)))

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
