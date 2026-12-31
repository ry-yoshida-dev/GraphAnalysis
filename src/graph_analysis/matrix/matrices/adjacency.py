from __future__ import annotations

from functools import cached_property
from typing import Any, Self

import numpy as np
from array_type import IndexArray
from numpy.typing import ArrayLike
from scipy.sparse import csr_array

from ..coordinates import compressed_matrix, coordinate_matrix, grouped_matrix, index_dtype
from ..edges.direction import EdgeDirection
from ..edges.edge_list import EdgeList
from ..edges.merge_rule import EdgeMergeRule
from ..matrix import Matrix
from ..node_indices import validate_node_indices
from ..node_labels import NodeLabels
from ..type_alias import SparseInput, SparseMatrix


class AdjacencyMatrix(Matrix):
    """
    A graph: an entry at ``(u, v)`` is an edge from ``u`` to ``v``.

    Nodes are the integers ``0`` to ``node_count - 1``. Every entry is one; a
    :class:`WeightMatrix` is the adjacency matrix of a graph with weights. A symmetric matrix
    is an undirected graph: its entries at ``(u, v)`` and ``(v, u)`` are one edge.

    Parameters
    ----------
    matrix : SparseInput
        Square sparse matrix with one at every edge.
    labels : NodeLabels[Any] | None
        Name of each node. ``None`` leaves the nodes known by index only.

    Raises
    ------
    ValueError
        If the matrix is not square, an entry is not one, or there is not one label per node.
    """

    def __init__(self, matrix: SparseInput, labels: NodeLabels[Any] | None = None) -> None:
        super().__init__(matrix)
        if self.shape[0] != self.shape[1]:
            raise ValueError(f"{type(self).__name__} must be square, got shape {self.shape}")
        self._check_values()
        if labels is not None and labels.node_count != self.node_count:
            raise ValueError(
                f"there must be one label per node: {labels.node_count} labels for "
                f"{self.node_count} nodes"
            )
        self._labels = labels

    @classmethod
    def from_edges(
        cls,
        node_count: int,
        sources: ArrayLike,
        targets: ArrayLike,
        direction: EdgeDirection = EdgeDirection.DIRECTED,
        labels: NodeLabels[Any] | None = None,
    ) -> Self:
        """
        Build the matrix from edge arrays.

        Parameters
        ----------
        node_count : int
            Number of nodes. Nodes without edges are allowed.
        sources : ArrayLike
            Node each edge starts from, with shape ``(M,)``. Repeated edges count once.
        targets : ArrayLike
            Node each edge ends at, with shape ``(M,)``.
        direction : EdgeDirection
            Whether the edges have a direction. Undirected edges are entered both ways.
        labels : NodeLabels[Any] | None
            Name of each node. ``labels.indices`` turns named sources and targets into nodes.

        Returns
        -------
        Self
            The matrix.

        Raises
        ------
        ValueError
            If the node count is negative, the arrays differ in shape, a node is out of range,
            or there is not one label per node.
        """
        ones = np.ones(np.shape(sources), dtype=np.float64)
        return cls(
            cls._edge_matrix(node_count, sources, targets, ones, direction, EdgeMergeRule.MAXIMUM),
            labels,
        )

    @property
    def node_count(self) -> int:
        """
        Number of nodes.

        Returns
        -------
        int
            Size of the matrix.
        """
        return self.shape[0]

    @property
    def labels(self) -> NodeLabels[Any] | None:
        """
        Name of each node.

        Returns
        -------
        NodeLabels[Any] | None
            The names, or ``None`` when the nodes are known by index only.
        """
        return self._labels

    @cached_property
    def is_symmetric(self) -> bool:
        """
        Whether the graph is undirected: every edge has a reverse edge of equal weight.

        Returns
        -------
        bool
            ``True`` when the matrix equals its transpose exactly, stored zeros included.
        """
        matrix = self.sparse
        transposed: SparseMatrix = csr_array(matrix.T)
        transposed.sort_indices()
        return bool(
            np.array_equal(matrix.indptr, transposed.indptr)
            and np.array_equal(matrix.indices, transposed.indices)
            and np.array_equal(matrix.data, transposed.data)
        )

    @property
    def is_nonnegative(self) -> bool:
        """
        Whether no edge has a negative weight.

        Returns
        -------
        bool
            ``True`` when every entry is at least zero, as Dijkstra's algorithm needs.
        """
        return bool(self.stored_count == 0 or self.sparse.data.min() >= 0.0)

    @property
    def self_loop_count(self) -> int:
        """
        Number of edges from a node to itself.

        Returns
        -------
        int
            Stored diagonal entries.
        """
        rows, columns = self.row_and_column_indices()
        return int(np.count_nonzero(rows == columns))

    @property
    def edge_count(self) -> int:
        """
        Number of edges.

        Returns
        -------
        int
            Stored entries. In a symmetric matrix an edge counts once, although it is stored
            twice.
        """
        if not self.is_symmetric:
            return self.stored_count
        return (self.stored_count + self.self_loop_count) // 2

    def edges(self) -> EdgeList:
        """
        List the edges.

        Returns
        -------
        EdgeList
            Edges in row-major order. An edge of a symmetric matrix is listed once, with
            ``source <= target``.
        """
        rows, columns = self.row_and_column_indices()
        weights = self.sparse.data
        if self.is_symmetric:
            is_upper = rows <= columns
            rows, columns, weights = rows[is_upper], columns[is_upper], weights[is_upper]
        return EdgeList(rows, columns, weights.copy())

    def transposed(self) -> Self:
        """
        Reverse every edge.

        Returns
        -------
        Self
            The transpose.
        """
        return type(self)(self.sparse.T, self._labels)

    def symmetrized(self, merge_rule: EdgeMergeRule = EdgeMergeRule.MAXIMUM) -> Self:
        """
        Drop the direction of every edge.

        Parameters
        ----------
        merge_rule : EdgeMergeRule
            How the weights of ``u -> v`` and ``v -> u`` combine when both exist. A one-way
            edge keeps its weight. Irrelevant without weights.

        Returns
        -------
        Self
            A symmetric matrix. A symmetric matrix is returned unchanged.
        """
        if self.is_symmetric:
            return self
        rows, columns = self.row_and_column_indices()
        merged = self._edge_matrix(
            self.node_count,
            rows,
            columns,
            self.sparse.data,
            EdgeDirection.UNDIRECTED,
            merge_rule,
        )
        return self._with_edges(merged)

    def validate_nodes(self, nodes: ArrayLike | None) -> IndexArray:
        """
        Check that nodes are in the graph.

        Parameters
        ----------
        nodes : ArrayLike | None
            Node indices, or ``None`` for every node.

        Returns
        -------
        IndexArray
            The nodes as a one-dimensional array.

        Raises
        ------
        ValueError
            If a node is not an integer or out of range.
        """
        return validate_node_indices(nodes, self.node_count)

    def restricted(self, nodes: ArrayLike) -> Self:
        """
        Keep some nodes and the edges among them: the induced subgraph.

        Parameters
        ----------
        nodes : ArrayLike
            Distinct nodes to keep. Node ``nodes[i]`` becomes node ``i``.

        Returns
        -------
        Self
            The matrix of the subgraph, with the names of the kept nodes.

        Raises
        ------
        ValueError
            If a node is out of range or repeated.
        """
        node_array = self.validate_nodes(nodes)
        if np.unique(node_array).size != node_array.size:
            raise ValueError("nodes must be distinct")
        labels = None if self._labels is None else self._labels.restricted(node_array)
        return type(self)(self.sparse[node_array][:, node_array], labels)

    def to_adjacency(self) -> AdjacencyMatrix:
        """
        Drop the weights.

        Returns
        -------
        AdjacencyMatrix
            One at every edge, including edges of weight zero.
        """
        return AdjacencyMatrix(self._with_ones(self.sparse), self._labels)

    def without_self_loops(self) -> AdjacencyMatrix:
        """
        Drop the diagonal and the weights, as measures of simple graphs such as triangles need.

        Returns
        -------
        AdjacencyMatrix
            One at every edge between different nodes.
        """
        rows, columns = self.row_and_column_indices()
        is_kept = rows != columns
        return AdjacencyMatrix(
            coordinate_matrix(
                np.ones(int(is_kept.sum())), rows[is_kept], columns[is_kept], self.shape
            ),
            self._labels,
        )

    def _check_values(self) -> None:
        if np.any(self.sparse.data != 1.0):
            raise ValueError("entries of an adjacency matrix must be one; use WeightMatrix")

    def _with_edges(self, matrix: SparseMatrix) -> Self:
        # Adding opposite edges gives entries of two, which are still one edge.
        return type(self)(self._with_ones(matrix), self._labels)

    @staticmethod
    def _with_ones(matrix: SparseMatrix) -> SparseMatrix:
        ones = np.ones(matrix.nnz, dtype=np.float64)
        shape = (int(matrix.shape[0]), int(matrix.shape[1]))
        return compressed_matrix(ones, matrix.indices, matrix.indptr, shape)

    @staticmethod
    def _edge_matrix(
        node_count: int,
        sources: ArrayLike,
        targets: ArrayLike,
        weights: ArrayLike,
        direction: EdgeDirection,
        merge_rule: EdgeMergeRule,
    ) -> SparseMatrix:
        """
        Enter edges into a square CSR matrix.

        Parameters
        ----------
        node_count : int
            Number of nodes.
        sources : ArrayLike
            Node each edge starts from, with shape ``(M,)``.
        targets : ArrayLike
            Node each edge ends at, with shape ``(M,)``.
        weights : ArrayLike
            Weight of each edge, with shape ``(M,)``.
        direction : EdgeDirection
            Whether the edges have a direction. Undirected edges ``(u, v)`` and ``(v, u)`` are the
            same edge, and are entered both ways.
        merge_rule : EdgeMergeRule
            How the weights of repeated edges combine.

        Returns
        -------
        SparseMatrix
            The matrix.

        Raises
        ------
        ValueError
            If the node count is negative, the arrays differ in shape, or a node is out of range.
        """
        if node_count < 0:
            raise ValueError(f"node_count must be non-negative, got {node_count}")
        source_array, target_array = np.asarray(sources), np.asarray(targets)
        weight_array = np.asarray(weights, dtype=np.float64)
        if not (source_array.shape == target_array.shape == weight_array.shape):
            raise ValueError(
                f"sources, targets and weights must have the same shape, got "
                f"{source_array.shape}, {target_array.shape} and {weight_array.shape}"
            )
        if source_array.ndim != 1:
            raise ValueError(f"edge arrays must be one-dimensional, got {source_array.ndim}")
        shape = (node_count, node_count)
        # Mirroring undirected edges at most doubles the entries.
        dtype = index_dtype(shape, 2 * source_array.size)
        rows: IndexArray = validate_node_indices(source_array, node_count).astype(dtype, copy=False)
        columns: IndexArray = validate_node_indices(target_array, node_count).astype(
            dtype, copy=False
        )
        if direction.is_directed:
            return merge_rule.merged_matrix(weight_array, rows, columns, shape)
        # Repeated edges merge once, in the upper triangle, and the merged weights are mirrored:
        # merging both triangles could add the same weights in another order and round them
        # differently.
        upper = merge_rule.merged_matrix(
            weight_array, np.minimum(rows, columns), np.maximum(rows, columns), shape
        ).tocoo()
        upper_rows = upper.row.astype(dtype, copy=False)
        upper_columns = upper.col.astype(dtype, copy=False)
        is_off_diagonal = upper_rows != upper_columns
        return grouped_matrix(
            np.concatenate([upper.data, upper.data[is_off_diagonal]]),
            np.concatenate([upper_rows, upper_columns[is_off_diagonal]]),
            np.concatenate([upper_columns, upper_rows[is_off_diagonal]]),
            shape,
        )
