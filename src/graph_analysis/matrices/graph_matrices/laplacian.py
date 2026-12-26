from __future__ import annotations

import numpy as np
from scipy.sparse import diags_array

from ..degree_direction import DegreeDirection
from ..graph_matrix import GraphMatrix
from ..laplacian_normalization import LaplacianNormalization
from ..type_alias import SparseInput
from .adjacency import AdjacencyMatrix
from .degree import DegreeMatrix
from .weight import WeightMatrix


class LaplacianMatrix(GraphMatrix):
    """
    Graph Laplacian ``L = D - W``, optionally normalized.

    Parameters
    ----------
    matrix : SparseInput
        Square sparse Laplacian.
    normalization : LaplacianNormalization
        Scaling the matrix was built with.
    is_positive_semidefinite : bool
        Whether the matrix is known to be symmetric positive semidefinite, so that zero
        bounds its spectrum from below.
    """

    def __init__(
        self,
        matrix: SparseInput,
        normalization: LaplacianNormalization,
        is_positive_semidefinite: bool,
    ) -> None:
        super().__init__(matrix)
        self._normalization = normalization
        self._is_positive_semidefinite = is_positive_semidefinite

    @classmethod
    def from_weight_matrix(
        cls,
        weight_matrix: WeightMatrix,
        normalization: LaplacianNormalization = LaplacianNormalization.UNNORMALIZED,
        direction: DegreeDirection = DegreeDirection.OUT,
        is_weighted: bool = True,
    ) -> LaplacianMatrix:
        """
        Build the Laplacian of a graph.

        Parameters
        ----------
        weight_matrix : WeightMatrix
            Edge weights of the graph.
        normalization : LaplacianNormalization
            Scaling of the Laplacian. A node of degree zero gets a zero row and column in
            the normalized forms.
        direction : DegreeDirection
            For an asymmetric matrix, ``OUT`` uses out-degrees so that the rows of
            ``D - W`` sum to zero, and ``IN`` uses in-degrees so that its columns do.
            ``TOTAL`` has no such Laplacian and is refused.
        is_weighted : bool
            Whether to use the edge weights, or one for every edge.

        Returns
        -------
        LaplacianMatrix
            The Laplacian.

        Raises
        ------
        ValueError
            If ``direction`` is ``TOTAL``, or the Laplacian is normalized and a degree is
            negative, which has no square root or meaningful inverse.
        """
        if direction is DegreeDirection.TOTAL:
            raise ValueError("a Laplacian uses either out-degrees or in-degrees")
        weights = (
            weight_matrix.sparse
            if is_weighted
            else AdjacencyMatrix.from_weight_matrix(weight_matrix).sparse
        )
        degree_matrix = DegreeMatrix.from_weight_matrix(weight_matrix, direction, is_weighted)
        is_normalized = normalization is not LaplacianNormalization.UNNORMALIZED
        if is_normalized and bool(np.any(degree_matrix.degrees < 0.0)):
            raise ValueError("a normalized Laplacian needs non-negative degrees")
        laplacian = degree_matrix.sparse - weights
        is_symmetric = weight_matrix.is_symmetric
        is_semidefinite = is_symmetric and (weight_matrix.is_nonnegative or not is_weighted)
        match normalization:
            case LaplacianNormalization.UNNORMALIZED:
                return cls(laplacian, normalization, is_semidefinite)
            case LaplacianNormalization.SYMMETRIC:
                scale = diags_array(degree_matrix.inverse_power(-0.5), format="csr")
                return cls(scale @ laplacian @ scale, normalization, is_semidefinite)
            case LaplacianNormalization.RANDOM_WALK:
                scale = diags_array(degree_matrix.inverse_power(-1.0), format="csr")
                # Similar to the symmetric form, but not itself symmetric.
                return cls(scale @ laplacian, normalization, False)

    @property
    def normalization(self) -> LaplacianNormalization:
        """
        Scaling the matrix was built with.

        Returns
        -------
        LaplacianNormalization
            The normalization.
        """
        return self._normalization

    @property
    def is_positive_semidefinite(self) -> bool:
        """
        Whether the matrix is known to be symmetric positive semidefinite.

        True for the unnormalized and symmetric Laplacians of an undirected graph with
        non-negative weights, whose smallest eigenvalue is then zero.

        Returns
        -------
        bool
            Whether zero bounds the spectrum from below.
        """
        return self._is_positive_semidefinite
