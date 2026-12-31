from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ...matrix.edges.direction import EdgeDirection
from ...matrix.edges.merge_rule import EdgeMergeRule
from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.matrices.weight import WeightMatrix
from ..path.nearest_source import NearestSourceFinder
from ..spanning_tree import SpanningForestFinder
from .dreyfus_wagner import DreyfusWagnerSearch
from .method import SteinerTreeMethod


@dataclass(frozen=True)
class SteinerTreeSolver:
    """
    Light trees that connect chosen nodes, the terminals, through any others.

    Such as the shortest pipe or cable network between a few sites on a street map. With every
    node a terminal it is the minimum spanning tree, and with two the shortest path.

    Attributes
    ----------
    method : SteinerTreeMethod
        Algorithm to use, a fast approximation or an exact one.
    """

    method: SteinerTreeMethod = SteinerTreeMethod.MEHLHORN

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(SteinerTreeMethod, method=self.method)

    def solve(self, adjacency: AdjacencyMatrix, terminals: ArrayLike) -> WeightMatrix:
        """
        Find a tree.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph with non-negative weights.
        terminals : ArrayLike
            Nodes to connect, at least one. Repeated ones count once.

        Returns
        -------
        WeightMatrix
            Undirected tree on the same nodes, with their labels. Nodes it does not use have no
            edge.

        Raises
        ------
        ValueError
            If the graph is directed or has a negative weight, a terminal is out of range, there
            is none, or they are not connected.
        """
        if not adjacency.is_symmetric:
            raise ValueError("Steiner trees are defined here for undirected graphs")
        if not adjacency.is_nonnegative:
            raise ValueError("Steiner trees need non-negative weights")
        terminal_nodes = np.unique(adjacency.validate_nodes(terminals))
        if terminal_nodes.size == 0:
            raise ValueError("at least one terminal is needed")
        distances = NearestSourceFinder().find(adjacency, terminal_nodes[:1]).distances
        if not np.all(np.isfinite(distances[terminal_nodes])):
            raise ValueError("the terminals are not connected")
        match self.method:
            case SteinerTreeMethod.MEHLHORN:
                sources, targets = self._mehlhorn_edges(adjacency, terminal_nodes)
            case SteinerTreeMethod.DREYFUS_WAGNER:
                search = DreyfusWagnerSearch(adjacency, terminal_nodes)
                sources, targets = search.lightest_tree_edges()
        return self._pruned_tree(adjacency, terminal_nodes, sources, targets)

    @staticmethod
    def _mehlhorn_edges(
        adjacency: AdjacencyMatrix, terminals: IndexArray
    ) -> tuple[IndexArray, IndexArray]:
        # Every node belongs to its nearest terminal. An edge between two such regions gives a path
        # between their terminals, and the minimum spanning tree of these paths is close to the
        # lightest tree.
        regions = NearestSourceFinder().find(adjacency, terminals)
        edges = adjacency.edges()
        first, second = (
            regions.nearest_sources[edges.sources],
            regions.nearest_sources[edges.targets],
        )
        is_between = first != second
        sources, targets = edges.sources[is_between], edges.targets[is_between]
        lows = np.minimum(first, second)[is_between]
        highs = np.maximum(first, second)[is_between]
        lengths = (
            regions.distances[sources] + edges.weights[is_between] + regions.distances[targets]
        )
        bridges = (
            SpanningForestFinder()
            .find(
                WeightMatrix.from_edges(
                    adjacency.node_count,
                    lows,
                    highs,
                    lengths,
                    EdgeDirection.UNDIRECTED,
                    EdgeMergeRule.MINIMUM,
                )
            )
            .edges()
        )
        # The first edge that attains the length of each chosen pair.
        order = np.lexsort((lengths, highs, lows))
        keys = lows[order].astype(np.int64) * adjacency.node_count + highs[order]
        chosen = order[
            np.searchsorted(
                keys, bridges.sources.astype(np.int64) * adjacency.node_count + bridges.targets
            )
        ]
        ends = np.concatenate([sources[chosen], targets[chosen]])
        path_sources: list[int] = []
        path_targets: list[int] = []
        is_walked = np.zeros(adjacency.node_count, dtype=np.bool_)
        for end in ends.tolist():
            node = end
            while regions.predecessors[node] >= 0 and not is_walked[node]:
                is_walked[node] = True
                previous = int(regions.predecessors[node])
                path_sources.append(previous)
                path_targets.append(node)
                node = previous
        return (
            np.concatenate([sources[chosen], np.array(path_sources, dtype=np.intp)]),
            np.concatenate([targets[chosen], np.array(path_targets, dtype=np.intp)]),
        )

    @staticmethod
    def _pruned_tree(
        adjacency: AdjacencyMatrix, terminals: IndexArray, sources: IndexArray, targets: IndexArray
    ) -> WeightMatrix:
        # Paths may overlap, so a spanning tree of their edges is taken, and branches that end at a
        # node which is no terminal are cut off.
        union = WeightMatrix.from_edges(
            adjacency.node_count,
            sources,
            targets,
            adjacency.entries(sources, targets),
            EdgeDirection.UNDIRECTED,
            EdgeMergeRule.MINIMUM,
            labels=adjacency.labels,
        )
        edges = SpanningForestFinder().find(union).edges()
        is_terminal = np.zeros(adjacency.node_count, dtype=np.bool_)
        is_terminal[terminals] = True
        is_kept = np.ones(edges.edge_count, dtype=np.bool_)
        while True:
            ends = np.concatenate([edges.sources[is_kept], edges.targets[is_kept]])
            is_dead_end = (np.bincount(ends, minlength=adjacency.node_count) == 1) & ~is_terminal
            is_cut = is_kept & (is_dead_end[edges.sources] | is_dead_end[edges.targets])
            if not np.any(is_cut):
                break
            is_kept &= ~is_cut
        return WeightMatrix.from_edges(
            adjacency.node_count,
            edges.sources[is_kept],
            edges.targets[is_kept],
            edges.weights[is_kept],
            EdgeDirection.UNDIRECTED,
            labels=adjacency.labels,
        )
