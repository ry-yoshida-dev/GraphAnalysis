from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray


@dataclass(frozen=True, eq=False)
class Multigraph:
    """
    A graph whose edges may repeat, which an adjacency matrix cannot hold.

    Attributes
    ----------
    node_count : int
        Number of nodes.
    sources : IndexArray
        Node each edge starts from, with shape ``(M,)``.
    targets : IndexArray
        Node each edge ends at, with shape ``(M,)``.
    is_directed : bool
        Whether each edge is walked from its source to its target only.
    """

    node_count: int
    sources: IndexArray
    targets: IndexArray
    is_directed: bool

    def walk(self, start: int) -> IndexArray:
        """
        Walk the edges by Hierholzer's algorithm, ``O(N + M)``.

        Parameters
        ----------
        start : int
            Node to start at.

        Returns
        -------
        IndexArray
            Nodes along the walk. It uses every edge once when the degrees allow that from
            ``start`` and the edges are connected; otherwise it is shorter or makes no walk.
        """
        edges: list[list[tuple[int, int]]] = [[] for _ in range(self.node_count)]
        edge_sources: list[int] = self.sources.tolist()
        edge_targets: list[int] = self.targets.tolist()
        for edge, (source, target) in enumerate(zip(edge_sources, edge_targets, strict=True)):
            edges[source].append((target, edge))
            if not self.is_directed and source != target:
                edges[target].append((source, edge))
        is_walked = [False] * self.sources.size
        stack = [start]
        trail: list[int] = []
        while stack:
            unused = edges[stack[-1]]
            while unused and is_walked[unused[-1][1]]:
                _ = unused.pop()
            if not unused:
                trail.append(stack.pop())
                continue
            target, edge = unused.pop()
            is_walked[edge] = True
            stack.append(target)
        return np.array(trail[::-1], dtype=np.intp)
