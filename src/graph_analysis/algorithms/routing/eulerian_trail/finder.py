from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from scipy.sparse import csgraph

from ....matrix.matrices.adjacency import AdjacencyMatrix
from ....node_selection import selected_nodes
from .hierholzer import edge_trail


@dataclass(frozen=True)
class EulerianTrailFinder:
    """
    Walks that use every edge of a graph exactly once, by Hierholzer's algorithm.

    :class:`RouteInspectionSolver` finds the shortest walk that uses every edge at least once,
    which exists more often.
    """

    def find(self, adjacency: AdjacencyMatrix, start: int | None = None) -> IndexArray:
        """
        Find a trail.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Graph to walk, whose weights do not matter.
        start : int | None
            Node to start at. ``None`` picks one that allows a trail.

        Returns
        -------
        IndexArray
            Nodes along the trail, one more than there are edges. It ends where it starts when
            every node allows that. Empty when the graph has no edge.

        Raises
        ------
        ValueError
            If ``start`` is out of range, or no trail exists or none starts there.
        """
        if start is not None:
            _ = selected_nodes([start], adjacency.node_count)
        edges = adjacency.edges()
        if edges.edge_count == 0:
            return np.empty(0, dtype=np.intp)
        node_count = adjacency.node_count
        leaving = np.bincount(edges.sources, minlength=node_count)
        entering = np.bincount(edges.targets, minlength=node_count)
        _, components = csgraph.connected_components(adjacency.sparse, directed=False)
        if np.unique(components[edges.sources]).size > 1:
            raise ValueError("no trail uses every edge: they are not connected")
        is_directed = not adjacency.is_symmetric
        if is_directed:
            surplus = leaving - entering
            unbalanced = np.flatnonzero(surplus)
            is_possible = unbalanced.size == 0 or (
                unbalanced.size == 2 and int(np.abs(surplus).max()) == 1
            )
            starts = np.flatnonzero(surplus > 0)
        else:
            unbalanced = starts = np.flatnonzero((leaving + entering) % 2)
            is_possible = unbalanced.size in (0, 2)
        if not is_possible:
            raise ValueError(f"no trail uses every edge once: {unbalanced.size} nodes prevent it")
        if starts.size == 0:
            starts = np.unique(edges.sources)
        if start is None:
            start = int(starts[0])
        elif start not in starts:
            raise ValueError(f"no trail that uses every edge once starts at node {start}")
        return edge_trail(node_count, edges.sources, edges.targets, is_directed, start)
