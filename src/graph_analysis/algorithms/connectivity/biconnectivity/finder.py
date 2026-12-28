from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from parameter_validator import ParameterValidator

from ....conversion import IgraphConverter
from ....matrix.edges.edge_list import EdgeList
from ....matrix.matrices.adjacency import AdjacencyMatrix
from .method import BiconnectivityMethod
from .result import Biconnectivity


@dataclass(frozen=True)
class BiconnectivityFinder:
    """
    Bridges and articulation points by Hopcroft and Tarjan's depth-first search.

    One iterative search over the whole graph, ``O(N + M)``, tracking for each node the
    earliest discovery time reachable from its subtree through one back edge. SciPy has no
    such search, so it runs in Python, or in C through python-igraph. Self-loops never
    disconnect anything and are skipped.

    Attributes
    ----------
    method : BiconnectivityMethod
        Implementation to use.
    converter : IgraphConverter
        How the graph is handed to python-igraph by ``BiconnectivityMethod.IGRAPH``.
    """

    method: BiconnectivityMethod = BiconnectivityMethod.HOPCROFT_TARJAN
    converter: IgraphConverter = field(default_factory=IgraphConverter)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(BiconnectivityMethod, method=self.method)
        ParameterValidator.require_instances(IgraphConverter, converter=self.converter)

    def find(self, adjacency: AdjacencyMatrix) -> Biconnectivity:
        """
        Find the bridges and articulation points.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph.

        Returns
        -------
        Biconnectivity
            The bridges and articulation points.

        Raises
        ------
        ValueError
            If the graph is directed.
        ModuleNotFoundError
            If ``BiconnectivityMethod.IGRAPH`` is chosen and python-igraph is not installed.
        """
        if not adjacency.is_symmetric:
            raise ValueError("bridges are defined here for undirected graphs; call symmetrized()")
        match self.method:
            case BiconnectivityMethod.HOPCROFT_TARJAN:
                return self._search(adjacency)
            case BiconnectivityMethod.IGRAPH:
                return self._igraph(adjacency)

    def _igraph(self, adjacency: AdjacencyMatrix) -> Biconnectivity:
        edges = adjacency.edges()
        converted = self.converter.to_igraph(adjacency)
        # The converted edges keep the order of adjacency.edges(), so edge ids index them.
        bridge_ids = np.asarray(converted.bridges(), dtype=np.intp)
        ends = np.stack([edges.sources[bridge_ids], edges.targets[bridge_ids]])
        sources, targets = ends.min(axis=0), ends.max(axis=0)
        order = np.lexsort((targets, sources))
        bridges = EdgeList(sources[order], targets[order], edges.weights[bridge_ids][order])
        points = np.sort(np.asarray(converted.articulation_points(), dtype=np.intp))
        return Biconnectivity(bridges, points)

    def _search(self, adjacency: AdjacencyMatrix) -> Biconnectivity:
        matrix = adjacency.sparse
        pointers: list[int] = matrix.indptr.tolist()
        neighbors: list[int] = matrix.indices.tolist()
        node_count = adjacency.node_count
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
        bridges = EdgeList(sources, targets, adjacency.entries(sources, targets))
        return Biconnectivity(bridges, np.flatnonzero(np.asarray(is_articulation, dtype=np.bool_)))
