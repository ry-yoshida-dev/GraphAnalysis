from __future__ import annotations

from array_type import BoolArray
from scipy.sparse import diags_array

from ..degree_direction import DegreeDirection
from ..graph_matrix import GraphMatrix
from ..type_alias import SparseInput
from .adjacency import AdjacencyMatrix
from .degree import DegreeMatrix
from .weight import WeightMatrix


class TransitionMatrix(GraphMatrix):
    """
    Random walk transition probabilities ``P = D^(-1) W`` over out-edges.

    Rows sum to one, except the zero rows of dangling nodes, which have no out-edge.

    Parameters
    ----------
    matrix : SparseInput
        Square sparse transition matrix.
    is_dangling : BoolArray
        Which nodes have no out-edge, with shape ``(N,)``.
    """

    def __init__(self, matrix: SparseInput, is_dangling: BoolArray) -> None:
        super().__init__(matrix)
        if is_dangling.shape != (self.shape[0],):
            raise ValueError(
                f"is_dangling must have one entry per node, got shape {is_dangling.shape}"
            )
        self._is_dangling: BoolArray = is_dangling.copy()
        self._is_dangling.flags.writeable = False

    @classmethod
    def from_weight_matrix(
        cls, weight_matrix: WeightMatrix, is_weighted: bool = True
    ) -> TransitionMatrix:
        """
        Build the transition matrix of a graph.

        Parameters
        ----------
        weight_matrix : WeightMatrix
            Edge weights of the graph.
        is_weighted : bool
            Whether to step along an edge in proportion to its weight, or uniformly over the
            out-edges. Weighted steps need non-negative weights.

        Returns
        -------
        TransitionMatrix
            The transition matrix.

        Raises
        ------
        ValueError
            If ``is_weighted`` is set and a weight is negative.
        """
        if is_weighted and not weight_matrix.is_nonnegative:
            raise ValueError("transition probabilities need non-negative weights")
        weights = (
            weight_matrix.sparse
            if is_weighted
            else AdjacencyMatrix.from_weight_matrix(weight_matrix).sparse
        )
        degrees = DegreeMatrix.from_weight_matrix(weight_matrix, DegreeDirection.OUT, is_weighted)
        scale = diags_array(degrees.inverse_power(-1.0), format="csr")
        return cls(scale @ weights, degrees.degrees <= 0.0)

    @property
    def is_dangling(self) -> BoolArray:
        """
        Which nodes have no out-edge, or only edges of total weight zero.

        Returns
        -------
        BoolArray
            Read-only mask with shape ``(N,)``.
        """
        return self._is_dangling
