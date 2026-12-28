from __future__ import annotations

from typing import Any, Self, override

import numpy as np
from numpy.typing import ArrayLike

from ..edges.direction import EdgeDirection
from ..edges.merge_rule import EdgeMergeRule
from ..node_labels import NodeLabels
from ..type_alias import SparseMatrix
from .adjacency import AdjacencyMatrix, edge_matrix


class WeightMatrix(AdjacencyMatrix):
    """
    A graph with weights: entry ``(u, v)`` weighs the edge from ``u`` to ``v``.

    A stored entry is an edge, so an edge may weigh zero, and a pair without an entry has no
    edge.

    Parameters
    ----------
    matrix : SparseInput
        Square sparse matrix of edge weights.
    labels : NodeLabels[Any] | None
        Name of each node. ``None`` leaves the nodes known by index only.

    Raises
    ------
    ValueError
        If the matrix is not square, a weight is not finite, or there is not one label per
        node.
    """

    # An alternative constructor is called on the class it builds, so the weights it needs
    # here do not break code written for an AdjacencyMatrix.
    @override
    @classmethod
    def from_edges(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        node_count: int,
        sources: ArrayLike,
        targets: ArrayLike,
        weights: ArrayLike,
        direction: EdgeDirection = EdgeDirection.DIRECTED,
        merge_rule: EdgeMergeRule = EdgeMergeRule.SUM,
        labels: NodeLabels[Any] | None = None,
    ) -> Self:
        """
        Build the matrix from edge arrays.

        Parameters
        ----------
        node_count : int
            Number of nodes. Nodes without edges are allowed.
        sources : ArrayLike
            Node each edge starts from, with shape ``(M,)``.
        targets : ArrayLike
            Node each edge ends at, with shape ``(M,)``.
        weights : ArrayLike
            Weight of each edge, with shape ``(M,)``.
        direction : EdgeDirection
            Whether the edges have a direction. Undirected edges ``(u, v)`` and ``(v, u)``
            are the same edge, and are entered both ways.
        merge_rule : EdgeMergeRule
            How the weights of repeated edges combine.
        labels : NodeLabels[Any] | None
            Name of each node. ``labels.indices`` turns named sources and targets into nodes.

        Returns
        -------
        Self
            The matrix.

        Raises
        ------
        ValueError
            If the node count is negative, the arrays differ in shape, a node is out of
            range, a weight is not finite, or there is not one label per node.
        """
        return cls(
            edge_matrix(node_count, sources, targets, weights, direction, merge_rule), labels
        )

    @classmethod
    def from_dense(cls, matrix: ArrayLike, non_edge_value: float = 0.0) -> Self:
        """
        Build the matrix from a dense array.

        Parameters
        ----------
        matrix : ArrayLike
            Square array of edge weights.
        non_edge_value : float
            Entry that marks a missing edge, such as ``0``, ``inf`` or ``nan``. Every other
            entry is an edge, so with ``inf`` an entry of zero is an edge of weight zero.

        Returns
        -------
        Self
            The matrix.

        Raises
        ------
        ValueError
            If the array is not square or holds an edge weight that is not finite.
        """
        dense = np.asarray(matrix, dtype=np.float64)
        if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
            raise ValueError(f"matrix must be square, got shape {dense.shape}")
        is_edge = ~np.isnan(dense) if np.isnan(non_edge_value) else dense != non_edge_value
        rows, columns = np.nonzero(is_edge)
        return cls.from_edges(dense.shape[0], rows, columns, dense[rows, columns])

    @override
    def _check_values(self) -> None:
        # Any finite value is a weight, which Matrix has checked.
        pass

    @override
    def _with_edges_of(self, matrix: SparseMatrix) -> Self:
        return type(self)(matrix, self.labels)
