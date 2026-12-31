from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array

from ...matrix.matrices.adjacency import AdjacencyMatrix
from ...matrix.type_alias import SparseMatrix


@dataclass(frozen=True, eq=False)
class CliqueEdgeCover:
    """
    Cliques that together contain every edge of a graph.

    That at most one node of a clique is chosen says more to an integer program than the same
    about the two ends of each of its edges, and takes fewer constraints.

    Attributes
    ----------
    members : SparseMatrix
        One row per clique with a one at each of its nodes, with shape ``(K, N)``.
    """

    members: SparseMatrix

    @classmethod
    def from_adjacency(cls, adjacency: AdjacencyMatrix) -> CliqueEdgeCover:
        """
        Cover every edge by cliques, chosen greedily.

        Parameters
        ----------
        adjacency : AdjacencyMatrix
            Undirected graph without self-loops.

        Returns
        -------
        CliqueEdgeCover
            The cliques.
        """
        matrix = adjacency.sparse
        pointers: list[int] = matrix.indptr.tolist()
        indices: list[int] = matrix.indices.tolist()
        neighbors: list[set[int]] = [
            set(indices[pointers[node] : pointers[node + 1]])
            for node in range(adjacency.node_count)
        ]
        edges = adjacency.edges()
        covered: set[tuple[int, int]] = set()
        rows: list[int] = []
        columns: list[int] = []
        count = 0
        sources: list[int] = edges.sources.tolist()
        targets: list[int] = edges.targets.tolist()
        for source, target in zip(sources, targets, strict=True):
            if (source, target) in covered:
                continue
            clique = [source, target]
            common: set[int] = neighbors[source] & neighbors[target]
            while common:
                shared = [(len(common & neighbors[node]), -node) for node in common]
                node = -max(shared)[1]
                clique.append(node)
                common = common & neighbors[node]
            clique.sort()
            covered.update(
                (low, high) for place, low in enumerate(clique) for high in clique[place + 1 :]
            )
            rows += [count] * len(clique)
            columns += clique
            count += 1
        members: SparseMatrix = csr_array(
            (np.ones(len(rows)), (rows, columns)), shape=(count, adjacency.node_count)
        )
        return cls(members)
