from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...graphs.edge_list import EdgeList
from ...graphs.graph import Graph
from .biconnectivity import Biconnectivity


@dataclass(frozen=True)
class BiconnectivityFinder:
    """
    Bridges and articulation points by Hopcroft and Tarjan's depth-first search.

    One iterative search over the whole graph, ``O(N + M)``, tracking for each node the
    earliest discovery time reachable from its subtree through one back edge. SciPy has no
    such search, so it runs in Python, about a second per million stored entries. Self-loops
    never disconnect anything and are skipped.
    """

    def find(self, graph: Graph) -> Biconnectivity:
        """
        Find the bridges and articulation points.

        Parameters
        ----------
        graph : Graph
            Undirected graph.

        Returns
        -------
        Biconnectivity
            The bridges and articulation points.

        Raises
        ------
        ValueError
            If the graph is directed.
        """
        if graph.is_directed:
            raise ValueError("bridges are defined here for undirected graphs; call to_undirected()")
        matrix = graph.weight_matrix.sparse
        pointers: list[int] = matrix.indptr.tolist()
        neighbors: list[int] = matrix.indices.tolist()
        node_count = graph.node_count
        discovery = [-1] * node_count
        lowest = [0] * node_count
        is_articulation = [False] * node_count
        bridge_sources: list[int] = []
        bridge_targets: list[int] = []
        time = 0
        for root in range(node_count):
            if discovery[root] >= 0:
                continue
            discovery[root] = lowest[root] = time
            time += 1
            root_children = 0
            # Each frame: node, its parent, and the position of its next neighbor.
            stack = [(root, -1, pointers[root])]
            while stack:
                node, parent, position = stack[-1]
                if position < pointers[node + 1]:
                    stack[-1] = (node, parent, position + 1)
                    neighbor = neighbors[position]
                    if neighbor in (node, parent):
                        continue
                    if discovery[neighbor] >= 0:
                        lowest[node] = min(lowest[node], discovery[neighbor])
                        continue
                    discovery[neighbor] = lowest[neighbor] = time
                    time += 1
                    if node == root:
                        root_children += 1
                    stack.append((neighbor, node, pointers[neighbor]))
                    continue
                stack.pop()
                if parent < 0:
                    continue
                lowest[parent] = min(lowest[parent], lowest[node])
                if lowest[node] > discovery[parent]:
                    bridge_sources.append(min(parent, node))
                    bridge_targets.append(max(parent, node))
                if parent != root and lowest[node] >= discovery[parent]:
                    is_articulation[parent] = True
            if root_children >= 2:
                is_articulation[root] = True
        sources = np.asarray(bridge_sources, dtype=np.intp)
        targets = np.asarray(bridge_targets, dtype=np.intp)
        order = np.lexsort((targets, sources))
        sources, targets = sources[order], targets[order]
        bridges = EdgeList(sources, targets, graph.edge_weights(sources, targets))
        return Biconnectivity(bridges, np.flatnonzero(np.asarray(is_articulation, dtype=np.bool_)))
