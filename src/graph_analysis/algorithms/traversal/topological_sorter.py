from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray

from ...graphs.graph import Graph
from ...matrices.degree_direction import DegreeDirection


@dataclass(frozen=True)
class TopologicalSorter:
    """
    Orders the nodes of a directed acyclic graph so that every edge points forward.

    Kahn's algorithm, processed one level at a time: all nodes whose predecessors are
    placed join the order together, so each level costs a few array operations over its
    out-edges instead of one step per node, ``O(N + M)`` in all.
    """

    def levels(self, graph: Graph) -> IndexArray:
        """
        Longest-path level of each node.

        Parameters
        ----------
        graph : Graph
            Directed acyclic graph.

        Returns
        -------
        IndexArray
            ``levels[v]`` is the number of edges on the longest path ending at ``v``, with
            shape ``(N,)``. Nodes of one level have no edge between them, so they can be
            processed in parallel.

        Raises
        ------
        ValueError
            If the graph is undirected or has a cycle.
        """
        if not graph.is_directed:
            raise ValueError("a topological order needs a directed graph")
        matrix = graph.weight_matrix.sparse
        remaining = graph.degrees(DegreeDirection.IN).astype(np.intp)
        levels = np.full(graph.node_count, -1, dtype=np.intp)
        frontier = np.flatnonzero(remaining == 0)
        level = 0
        while frontier.size > 0:
            levels[frontier] = level
            starts, ends = matrix.indptr[frontier], matrix.indptr[frontier + 1]
            counts = ends - starts
            # Gather the out-edges of the whole frontier at once.
            offsets = np.repeat(starts - np.cumsum(counts) + counts, counts)
            targets = matrix.indices[offsets + np.arange(counts.sum())]
            # Count per touched node only, so each level costs its own edges, not N.
            touched, decrements = np.unique(targets, return_counts=True)
            remaining[touched] -= decrements
            frontier = touched[remaining[touched] == 0]
            level += 1
        if np.any(levels < 0):
            raise ValueError("the graph has a cycle, so no topological order exists")
        return levels

    def sort(self, graph: Graph) -> IndexArray:
        """
        Order the nodes topologically.

        Parameters
        ----------
        graph : Graph
            Directed acyclic graph.

        Returns
        -------
        IndexArray
            Every node once, each after all nodes with an edge into it. Nodes are grouped by
            :meth:`levels`, ascending node index within a level.

        Raises
        ------
        ValueError
            If the graph is undirected or has a cycle.
        """
        return np.argsort(self.levels(graph), kind="stable")
