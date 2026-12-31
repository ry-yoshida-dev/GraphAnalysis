from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IndexArray
from numpy.typing import ArrayLike

from ..matrix.edges.edge_list import EdgeList
from ..matrix.matrices.adjacency import AdjacencyMatrix


@dataclass(frozen=True)
class Highlight:
    """
    Nodes and edges to set apart in a drawing, such as a path or a cut.

    Attributes
    ----------
    nodes : IndexArray
        The nodes.
    sources : IndexArray
        Node each edge starts from, with shape ``(K,)``.
    targets : IndexArray
        Node each edge ends at, with shape ``(K,)``. In an undirected graph the two ends are
        interchangeable.
    """

    nodes: IndexArray
    sources: IndexArray
    targets: IndexArray

    def __post_init__(self) -> None:
        if self.nodes.ndim != 1 or self.sources.ndim != 1:
            raise ValueError("nodes, sources and targets must be one-dimensional")
        if self.sources.shape != self.targets.shape:
            raise ValueError(
                f"sources and targets must have the same shape, got {self.sources.shape} "
                + f"and {self.targets.shape}"
            )

    @classmethod
    def from_nodes(cls, nodes: ArrayLike) -> Highlight:
        """
        Highlight nodes only.

        Parameters
        ----------
        nodes : ArrayLike
            The nodes.

        Returns
        -------
        Highlight
            The highlight.
        """
        return cls(cls._indices(nodes), cls._indices([]), cls._indices([]))

    @classmethod
    def from_path(cls, path: ArrayLike) -> Highlight:
        """
        Highlight a path and the nodes along it.

        Parameters
        ----------
        path : ArrayLike
            Consecutive nodes, such as the result of ``ShortestPaths.path``.

        Returns
        -------
        Highlight
            The highlight.
        """
        nodes = cls._indices(path)
        return cls(nodes, nodes[:-1], nodes[1:])

    @classmethod
    def from_edges(cls, edges: EdgeList, nodes: ArrayLike | None = None) -> Highlight:
        """
        Highlight edges, such as bridges or the edges of a spanning forest.

        Parameters
        ----------
        edges : EdgeList
            The edges.
        nodes : ArrayLike | None
            Nodes to highlight as well, such as articulation points.

        Returns
        -------
        Highlight
            The highlight.
        """
        return cls(cls._indices([] if nodes is None else nodes), edges.sources, edges.targets)

    @classmethod
    def from_cut(cls, adjacency: AdjacencyMatrix, is_source_side: BoolArray) -> Highlight:
        """
        Highlight the edges a cut severs.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            The graph that is cut.
        is_source_side : BoolArray
            Whether each node is on the source side, with shape ``(N,)``.

        Returns
        -------
        Highlight
            The edges from the source side to the other; in an undirected graph, all edges
            between the sides.

        Raises
        ------
        ValueError
            If there is not one entry per node.
        """
        if is_source_side.shape != (adjacency.node_count,):
            raise ValueError(
                f"is_source_side must have shape ({adjacency.node_count},), "
                f"got {is_source_side.shape}"
            )
        edges = adjacency.edges()
        starts, ends = is_source_side[edges.sources], is_source_side[edges.targets]
        is_cut = starts & ~ends if not adjacency.is_symmetric else starts != ends
        return cls(cls._indices([]), edges.sources[is_cut], edges.targets[is_cut])

    def node_mask(self, adjacency: AdjacencyMatrix) -> BoolArray:
        """
        Mark the highlighted nodes of a graph.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            The graph being drawn.

        Returns
        -------
        BoolArray
            Whether each node is highlighted, with shape ``(N,)``.

        Raises
        ------
        ValueError
            If a node is out of range.
        """
        if (
            self.nodes.size > 0
            and not 0 <= self.nodes.min() <= self.nodes.max() < adjacency.node_count
        ):
            raise ValueError(f"highlighted nodes must lie in [0, {adjacency.node_count})")
        mask = np.zeros(adjacency.node_count, dtype=np.bool_)
        mask[self.nodes] = True
        return mask

    def edge_mask(self, adjacency: AdjacencyMatrix) -> BoolArray:
        """
        Mark the highlighted edges of a graph.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            The graph being drawn.

        Returns
        -------
        BoolArray
            Whether each edge of ``adjacency.edges()`` is highlighted, with shape ``(M,)``.

        Raises
        ------
        ValueError
            If a node is out of range or a highlighted pair is not an edge.
        """
        # Raises for pairs that are not edges, which would otherwise vanish silently.
        _ = adjacency.entries(self.sources, self.targets)
        sources, targets = self.sources, self.targets
        if adjacency.is_symmetric:
            sources, targets = np.minimum(sources, targets), np.maximum(sources, targets)
        edges = adjacency.edges()
        count = adjacency.node_count
        # Each edge as one 64-bit key, since node indices may be 32-bit.
        keys = edges.sources.astype(np.int64) * count + edges.targets
        return np.isin(keys, sources.astype(np.int64) * count + targets)

    @staticmethod
    def _indices(nodes: ArrayLike) -> IndexArray:
        array = np.asarray(nodes)
        if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"nodes must be integer indices, got dtype {array.dtype}")
        return array.astype(np.intp)
