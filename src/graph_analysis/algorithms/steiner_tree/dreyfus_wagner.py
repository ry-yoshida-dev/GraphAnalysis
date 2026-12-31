from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray
from scipy.sparse import csgraph

from ...matrix.coordinates import coordinate_matrix
from ...matrix.matrices.adjacency import AdjacencyMatrix


@dataclass(frozen=True, eq=False)
class DreyfusWagnerSearch:
    """
    Exact search for the lightest tree that connects some nodes, after Dreyfus and Wagner.

    For every set of terminals and every node, the lightest tree that connects them either
    joins two smaller trees at the node, or continues such a tree by a shortest path.

    Attributes
    ----------
    adjacency : AdjacencyMatrix
        Undirected graph with non-negative weights.
    terminals : IndexArray
        Distinct nodes to connect, at least one, all in one component.
    """

    adjacency: AdjacencyMatrix
    terminals: IndexArray

    def lightest_tree_edges(self) -> tuple[IndexArray, IndexArray]:
        """
        Find the edges of the lightest tree that connects the terminals.

        Returns
        -------
        tuple[IndexArray, IndexArray]
            Source and target of every edge. An edge may repeat.
        """
        node_count = self.adjacency.node_count
        goal, others = int(self.terminals[-1]), self.terminals[:-1]
        set_count = 1 << others.size
        weights = np.full((set_count, node_count), np.inf)
        # Where the tree of a set comes from at each node: the node before it, or, when that is
        # negative, one of the two sets joined there.
        previous = np.full((set_count, node_count), -1, dtype=np.intp)
        joined = np.zeros((set_count, node_count), dtype=np.intp)
        for terminals_in in range(1, set_count):
            joined_weights = np.full(node_count, np.inf)
            if terminals_in & (terminals_in - 1) == 0:
                joined_weights[others[terminals_in.bit_length() - 1]] = 0.0
            # Each split is looked at once: the part with the lowest terminal comes first.
            lowest = terminals_in & -terminals_in
            part = (terminals_in - 1) & terminals_in
            while part > 0:
                if part & lowest:
                    candidate = weights[part] + weights[terminals_in ^ part]
                    is_better = candidate < joined_weights
                    joined_weights[is_better] = candidate[is_better]
                    joined[terminals_in, is_better] = part
                part = (part - 1) & terminals_in
            weights[terminals_in], previous[terminals_in] = self._continued(joined_weights)
        sources: list[int] = []
        targets: list[int] = []
        pending = [(set_count - 1, goal)] if set_count > 1 else []
        while pending:
            terminals_in, node = pending.pop()
            while previous[terminals_in, node] >= 0:
                before = int(previous[terminals_in, node])
                sources.append(before)
                targets.append(node)
                node = before
            part = int(joined[terminals_in, node])
            if part > 0:
                pending += [(part, node), (terminals_in ^ part, node)]
        return np.array(sources, dtype=np.intp), np.array(targets, dtype=np.intp)

    def _continued(self, joined_weights: Float64Array) -> tuple[Float64Array, IndexArray]:
        # Shortest paths from an extra node joined to every node at the weight of its tree.
        node_count = self.adjacency.node_count
        rows, columns = self.adjacency.row_and_column_indices()
        starts = np.flatnonzero(np.isfinite(joined_weights))
        extended = coordinate_matrix(
            np.concatenate([self.adjacency.sparse.data, joined_weights[starts]]),
            np.concatenate([rows, np.full(starts.size, node_count)]),
            np.concatenate([columns, starts]),
            (node_count + 1, node_count + 1),
        )
        distances, predecessors = csgraph.dijkstra(
            extended, directed=True, indices=node_count, return_predecessors=True
        )
        before = np.asarray(predecessors[:node_count], dtype=np.intp)
        before[before == node_count] = -1
        return np.asarray(distances[:node_count], dtype=np.float64), before
