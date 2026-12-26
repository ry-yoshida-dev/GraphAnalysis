from __future__ import annotations

import numpy as np
from array_type import Float64Array, FloatArray
from numpy.typing import ArrayLike

from ..matrices import (
    AdjacencyMatrix,
    DegreeDirection,
    DegreeMatrix,
    IncidenceMatrix,
    LaplacianMatrix,
    LaplacianNormalization,
    SparseInput,
    TransitionMatrix,
    WeightMatrix,
)
from ..matrices.coordinates import grouped_matrix, index_dtype
from ..node_selection import selected_nodes
from .edges.direction import EdgeDirection
from .edges.edge_list import EdgeList
from .edges.merge_rule import EdgeMergeRule


class Graph:
    """
    A weighted graph: a :class:`WeightMatrix` and whether its edges have a direction.

    Nodes are the integers ``0`` to ``node_count - 1``. The weight matrix is the only state;
    the adjacency, degree, Laplacian, incidence and transition matrices are derived from it
    on request, each as its own ``*Matrix`` class. An undirected graph keeps its weight
    matrix symmetric, storing each edge at both ``(u, v)`` and ``(v, u)``.

    Parameters
    ----------
    weight_matrix : WeightMatrix
        Edge weights.
    direction : EdgeDirection
        Whether the edges have a direction. An undirected graph needs a symmetric weight
        matrix; build one from an asymmetric matrix with :meth:`to_undirected`.

    Raises
    ------
    ValueError
        If the weight matrix is asymmetric for an undirected graph.
    """

    def __init__(self, weight_matrix: WeightMatrix, direction: EdgeDirection) -> None:
        if not direction.is_directed and not weight_matrix.is_symmetric:
            raise ValueError(
                "an undirected graph needs a symmetric weight matrix; build it as directed "
                "and call to_undirected() to merge the two directions"
            )
        self._weight_matrix = weight_matrix
        self._direction = direction

    @classmethod
    def from_sparse(cls, matrix: SparseInput, direction: EdgeDirection) -> Graph:
        """
        Build a graph from a sparse weight matrix.

        Parameters
        ----------
        matrix : SparseInput
            Square sparse matrix whose stored entries are the edges, including stored zeros.
        direction : EdgeDirection
            Whether the edges have a direction.

        Returns
        -------
        Graph
            The graph.
        """
        return cls(WeightMatrix(matrix), direction)

    @classmethod
    def from_edges(
        cls,
        node_count: int,
        sources: ArrayLike,
        targets: ArrayLike,
        weights: ArrayLike | None = None,
        direction: EdgeDirection = EdgeDirection.DIRECTED,
        merge_rule: EdgeMergeRule = EdgeMergeRule.SUM,
    ) -> Graph:
        """
        Build a graph from edge arrays.

        Parameters
        ----------
        node_count : int
            Number of nodes. Nodes without edges are allowed.
        sources : ArrayLike
            Node each edge starts from, with shape ``(M,)``.
        targets : ArrayLike
            Node each edge ends at, with shape ``(M,)``.
        weights : ArrayLike | None
            Weight of each edge, with shape ``(M,)``. ``None`` gives every edge weight one.
        direction : EdgeDirection
            Whether the edges have a direction. Undirected edges ``(u, v)`` and ``(v, u)``
            are the same edge.
        merge_rule : EdgeMergeRule
            How the weights of repeated edges combine.

        Returns
        -------
        Graph
            The graph.

        Raises
        ------
        ValueError
            If the node count is negative, the arrays differ in shape, a node is out of
            range, or a weight is not finite.
        """
        if node_count < 0:
            raise ValueError(f"node_count must be non-negative, got {node_count}")
        source_array = np.asarray(sources)
        target_array = np.asarray(targets)
        weight_array: FloatArray = (
            np.ones(source_array.shape, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        if not (source_array.shape == target_array.shape == weight_array.shape):
            raise ValueError(
                f"sources, targets and weights must have the same shape, got "
                f"{source_array.shape}, {target_array.shape} and {weight_array.shape}"
            )
        if source_array.ndim != 1:
            raise ValueError(f"edge arrays must be one-dimensional, got {source_array.ndim}")
        # Mirroring an undirected graph at most doubles the entries.
        dtype = index_dtype((node_count, node_count), 2 * source_array.size)
        rows = selected_nodes(source_array, node_count).astype(dtype, copy=False)
        columns = selected_nodes(target_array, node_count).astype(dtype, copy=False)
        shape = (node_count, node_count)
        if direction.is_directed:
            merged = merge_rule.merged_matrix(weight_array, rows, columns, shape)
            return cls(WeightMatrix(merged), direction)
        # Repeated edges merge once, in the upper triangle, and the merged weights are
        # mirrored: merging both triangles could add the same weights in another order
        # and round them differently.
        upper = merge_rule.merged_matrix(
            weight_array, np.minimum(rows, columns), np.maximum(rows, columns), shape
        ).tocoo()
        upper_rows = upper.row.astype(dtype, copy=False)
        upper_columns = upper.col.astype(dtype, copy=False)
        is_off_diagonal = upper_rows != upper_columns
        mirrored = grouped_matrix(
            np.concatenate([upper.data, upper.data[is_off_diagonal]]),
            np.concatenate([upper_rows, upper_columns[is_off_diagonal]]),
            np.concatenate([upper_columns, upper_rows[is_off_diagonal]]),
            shape,
        )
        return cls(WeightMatrix(mirrored), direction)

    @classmethod
    def from_dense(
        cls,
        matrix: ArrayLike,
        direction: EdgeDirection,
        non_edge_value: float = 0.0,
    ) -> Graph:
        """
        Build a graph from a dense weight matrix.

        Parameters
        ----------
        matrix : ArrayLike
            Square matrix of edge weights.
        direction : EdgeDirection
            Whether the edges have a direction. An undirected graph needs a symmetric
            matrix.
        non_edge_value : float
            Entry that marks a missing edge, such as ``0``, ``inf`` or ``nan``. Every other
            entry is an edge, so with ``inf`` an entry of zero is an edge of weight zero.

        Returns
        -------
        Graph
            The graph.

        Raises
        ------
        ValueError
            If the matrix is not square, holds an edge weight that is not finite, or is
            asymmetric for an undirected graph.
        """
        dense = np.asarray(matrix, dtype=np.float64)
        if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
            raise ValueError(f"matrix must be square, got shape {dense.shape}")
        is_edge = ~np.isnan(dense) if np.isnan(non_edge_value) else dense != non_edge_value
        rows, columns = np.nonzero(is_edge)
        weights = WeightMatrix.from_coordinates(dense.shape[0], rows, columns, dense[rows, columns])
        return cls(weights, direction)

    @property
    def direction(self) -> EdgeDirection:
        """
        Whether the edges have a direction.

        Returns
        -------
        EdgeDirection
            The direction given at construction.
        """
        return self._direction

    @property
    def is_directed(self) -> bool:
        """
        Whether the edges have a direction.

        Returns
        -------
        bool
            ``True`` for a directed graph.
        """
        return self._direction.is_directed

    @property
    def node_count(self) -> int:
        """
        Number of nodes.

        Returns
        -------
        int
            Size of the weight matrix.
        """
        return self._weight_matrix.node_count

    @property
    def edge_count(self) -> int:
        """
        Number of edges.

        Returns
        -------
        int
            Stored entries of the weight matrix. An undirected edge counts once, although it
            is stored twice.
        """
        stored = self._weight_matrix.stored_count
        if self.is_directed:
            return stored
        return (stored + self._weight_matrix.self_loop_count) // 2

    @property
    def is_nonnegative(self) -> bool:
        """
        Whether no edge has a negative weight.

        Returns
        -------
        bool
            ``True`` when every weight is at least zero, as Dijkstra's algorithm needs.
        """
        return self._weight_matrix.is_nonnegative

    @property
    def weight_matrix(self) -> WeightMatrix:
        """
        Edge weights, the matrix that defines the graph.

        Returns
        -------
        WeightMatrix
            The weight matrix.
        """
        return self._weight_matrix

    @property
    def adjacency_matrix(self) -> AdjacencyMatrix:
        """
        Which node pairs an edge joins.

        Returns
        -------
        AdjacencyMatrix
            One at every edge, including edges of weight zero.
        """
        return AdjacencyMatrix.from_weight_matrix(self._weight_matrix)

    def degree_matrix(
        self,
        direction: DegreeDirection = DegreeDirection.OUT,
        is_weighted: bool = False,
    ) -> DegreeMatrix:
        """
        Diagonal matrix of node degrees.

        Parameters
        ----------
        direction : DegreeDirection
            Which edges of a directed graph count. In an undirected graph every direction
            gives the same degrees, so that no edge counts twice.
        is_weighted : bool
            Whether to add the edge weights, giving node strength, instead of counting
            edges.

        Returns
        -------
        DegreeMatrix
            The degree matrix.
        """
        effective = direction if self.is_directed else DegreeDirection.OUT
        return DegreeMatrix.from_weight_matrix(self._weight_matrix, effective, is_weighted)

    def degrees(
        self,
        direction: DegreeDirection = DegreeDirection.OUT,
        is_weighted: bool = False,
    ) -> Float64Array:
        """
        Degree of each node: the diagonal of :meth:`degree_matrix`.

        Parameters
        ----------
        direction : DegreeDirection
            Which edges of a directed graph count.
        is_weighted : bool
            Whether to add the edge weights instead of counting edges.

        Returns
        -------
        Float64Array
            Read-only degrees with shape ``(N,)``.
        """
        return self.degree_matrix(direction, is_weighted).degrees

    def laplacian_matrix(
        self,
        normalization: LaplacianNormalization = LaplacianNormalization.UNNORMALIZED,
        direction: DegreeDirection = DegreeDirection.OUT,
        is_weighted: bool = True,
    ) -> LaplacianMatrix:
        """
        Graph Laplacian ``L = D - W``, optionally normalized.

        Parameters
        ----------
        normalization : LaplacianNormalization
            Scaling of the Laplacian.
        direction : DegreeDirection
            For a directed graph, ``OUT`` or ``IN`` degrees; ``TOTAL`` is refused.
            Irrelevant for an undirected graph.
        is_weighted : bool
            Whether to use the edge weights, or one for every edge.

        Returns
        -------
        LaplacianMatrix
            The Laplacian.

        Raises
        ------
        ValueError
            If ``direction`` is ``TOTAL`` for a directed graph.
        """
        effective = direction if self.is_directed else DegreeDirection.OUT
        return LaplacianMatrix.from_weight_matrix(
            self._weight_matrix, normalization, effective, is_weighted
        )

    def incidence_matrix(self, is_oriented: bool | None = None) -> IncidenceMatrix:
        """
        Node-edge incidence matrix, with edges in the order of :meth:`edges`.

        Parameters
        ----------
        is_oriented : bool | None
            Whether an edge has ``-1`` at its source and ``+1`` at its target, instead of
            ``+1`` at both ends. ``None`` follows the graph's direction.

        Returns
        -------
        IncidenceMatrix
            ``(N, M)`` incidence matrix.
        """
        edge_list = self.edges()
        return IncidenceMatrix.from_edges(
            self.node_count,
            edge_list.sources,
            edge_list.targets,
            self.is_directed if is_oriented is None else is_oriented,
        )

    def transition_matrix(self, is_weighted: bool = True) -> TransitionMatrix:
        """
        Random walk transition matrix over out-edges.

        Parameters
        ----------
        is_weighted : bool
            Whether to step along an edge in proportion to its weight, or uniformly over the
            out-edges.

        Returns
        -------
        TransitionMatrix
            The transition matrix.

        Raises
        ------
        ValueError
            If ``is_weighted`` is set and a weight is negative.
        """
        return TransitionMatrix.from_weight_matrix(self._weight_matrix, is_weighted)

    def edges(self) -> EdgeList:
        """
        List the edges.

        Returns
        -------
        EdgeList
            Edges in row-major order. An undirected edge is listed once, with
            ``source <= target``.
        """
        rows, columns = self._weight_matrix.row_and_column_indices()
        weights = self._weight_matrix.sparse.data
        if not self.is_directed:
            is_upper = rows <= columns
            rows, columns, weights = rows[is_upper], columns[is_upper], weights[is_upper]
        return EdgeList(rows, columns, weights.copy())

    def edge_weights(self, sources: ArrayLike, targets: ArrayLike) -> Float64Array:
        """
        Weights of given edges.

        Parameters
        ----------
        sources : ArrayLike
            Node each edge starts from, with shape ``(K,)``.
        targets : ArrayLike
            Node each edge ends at, with shape ``(K,)``.

        Returns
        -------
        Float64Array
            Weight of each edge, with shape ``(K,)``.

        Raises
        ------
        ValueError
            If a node is out of range or a pair is not an edge.
        """
        return self._weight_matrix.entries(
            selected_nodes(sources, self.node_count), selected_nodes(targets, self.node_count)
        )

    def reversed(self) -> Graph:
        """
        Reverse every edge.

        Returns
        -------
        Graph
            The transposed graph. An undirected graph is returned unchanged.
        """
        if not self.is_directed:
            return self
        return Graph(self._weight_matrix.transposed(), EdgeDirection.DIRECTED)

    def to_directed(self) -> Graph:
        """
        Treat every undirected edge as two opposite directed edges.

        Returns
        -------
        Graph
            A directed graph with the same weight matrix.
        """
        if self.is_directed:
            return self
        return Graph(self._weight_matrix, EdgeDirection.DIRECTED)

    def to_undirected(self, merge_rule: EdgeMergeRule = EdgeMergeRule.MAXIMUM) -> Graph:
        """
        Drop the direction of every edge.

        Parameters
        ----------
        merge_rule : EdgeMergeRule
            How the weights of ``u -> v`` and ``v -> u`` combine when both exist. A one-way
            edge keeps its weight. The default, the larger weight, returns a graph made
            directed by :meth:`to_directed` to its original weights; ``SUM`` would double
            them.

        Returns
        -------
        Graph
            An undirected graph. An undirected graph is returned unchanged.
        """
        if not self.is_directed:
            return self
        edge_list = self.edges()
        return Graph.from_edges(
            self.node_count,
            edge_list.sources,
            edge_list.targets,
            edge_list.weights,
            EdgeDirection.UNDIRECTED,
            merge_rule,
        )

    def unweighted(self) -> Graph:
        """
        Give every edge weight one.

        Returns
        -------
        Graph
            A graph with the same edges and direction.
        """
        ones = np.ones(self._weight_matrix.stored_count, dtype=np.float64)
        return Graph(self._weight_matrix.with_weights(ones), self._direction)

    def subgraph(self, nodes: ArrayLike) -> Graph:
        """
        Keep the given nodes and the edges among them.

        Parameters
        ----------
        nodes : ArrayLike
            Distinct nodes to keep. Node ``nodes[i]`` becomes node ``i`` of the subgraph.

        Returns
        -------
        Graph
            The induced subgraph.

        Raises
        ------
        ValueError
            If a node is out of range or repeated.
        """
        return Graph(self._weight_matrix.restricted(nodes), self._direction)

    def __repr__(self) -> str:
        return (
            f"Graph(node_count={self.node_count}, edge_count={self.edge_count}, "
            f"direction={self._direction.name})"
        )
