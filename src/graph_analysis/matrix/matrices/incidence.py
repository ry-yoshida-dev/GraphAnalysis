from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..coordinates import coordinate_matrix
from ..matrix import Matrix
from ..node_indices import validate_node_indices
from ..type_alias import SparseInput
from .adjacency import AdjacencyMatrix


class IncidenceMatrix(Matrix):
    """
    Node-edge incidence: column ``e`` marks the two ends of edge ``e``.

    Parameters
    ----------
    matrix : SparseInput
        ``(N, M)`` sparse incidence matrix.
    is_oriented : bool
        Whether edges carry ``-1`` at their source and ``+1`` at their target, instead of
        ``+1`` at both ends.
    """

    def __init__(self, matrix: SparseInput, is_oriented: bool) -> None:
        super().__init__(matrix)
        self._is_oriented = is_oriented

    @classmethod
    def from_edges(
        cls, node_count: int, sources: ArrayLike, targets: ArrayLike, is_oriented: bool
    ) -> IncidenceMatrix:
        """
        Build an incidence matrix from edges.

        Parameters
        ----------
        node_count : int
            Number of nodes.
        sources : ArrayLike
            Node each edge starts from, with shape ``(M,)``; edge ``e`` becomes column ``e``.
        targets : ArrayLike
            Node each edge ends at, with shape ``(M,)``.
        is_oriented : bool
            Whether to sign the ends. An oriented incidence matrix ``B`` of an undirected
            graph gives its unweighted Laplacian as ``B @ B.T``. A self-loop has no entries
            when oriented and ``2`` otherwise.

        Returns
        -------
        IncidenceMatrix
            ``(N, M)`` incidence matrix.

        Raises
        ------
        ValueError
            If a node is out of range or the arrays differ in shape.
        """
        source_nodes = validate_node_indices(sources, node_count)
        target_nodes = validate_node_indices(targets, node_count)
        if source_nodes.shape != target_nodes.shape:
            raise ValueError("sources and targets must have the same shape")
        edge_count = source_nodes.size
        edge_indices = np.arange(edge_count, dtype=np.intp)
        source_sign = -1.0 if is_oriented else 1.0
        matrix = coordinate_matrix(
            np.concatenate([np.full(edge_count, source_sign), np.ones(edge_count)]),
            np.concatenate([source_nodes, target_nodes]),
            np.concatenate([edge_indices, edge_indices]),
            (node_count, edge_count),
        )
        matrix.eliminate_zeros()
        return cls(matrix, is_oriented)

    @classmethod
    def from_adjacency(
        cls, adjacency: AdjacencyMatrix, is_oriented: bool | None = None
    ) -> IncidenceMatrix:
        """
        Build the incidence matrix of a graph, with edges in the order of its ``edges()``.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            The graph.
        is_oriented : bool | None
            Whether to sign the ends, as in :meth:`from_edges`. ``None`` signs them unless
            the matrix is symmetric.

        Returns
        -------
        IncidenceMatrix
            ``(N, M)`` incidence matrix.
        """
        edges = adjacency.edges()
        is_signed = not adjacency.is_symmetric if is_oriented is None else is_oriented
        return cls.from_edges(adjacency.node_count, edges.sources, edges.targets, is_signed)

    @property
    def is_oriented(self) -> bool:
        """
        Whether the ends of each edge are signed.

        Returns
        -------
        bool
            ``True`` for ``-1`` at the source and ``+1`` at the target.
        """
        return self._is_oriented
