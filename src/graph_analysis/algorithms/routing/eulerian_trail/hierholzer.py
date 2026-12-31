from __future__ import annotations

import numpy as np
from array_type import IndexArray


def edge_trail(
    node_count: int, sources: IndexArray, targets: IndexArray, is_directed: bool, start: int
) -> IndexArray:
    """
    Walk edges by Hierholzer's algorithm, ``O(N + M)``.

    Parameters
    ----------
    node_count : int
        Number of nodes.
    sources : IndexArray
        Node each edge starts from, with shape ``(M,)``. Edges may repeat.
    targets : IndexArray
        Node each edge ends at, with shape ``(M,)``.
    is_directed : bool
        Whether each edge is walked from its source to its target only.
    start : int
        Node to start at.

    Returns
    -------
    IndexArray
        Nodes along the walk. It uses every edge once when the degrees allow that from
        ``start`` and the edges are connected; otherwise it is shorter or makes no walk.
    """
    edges: list[list[tuple[int, int]]] = [[] for _ in range(node_count)]
    edge_sources: list[int] = sources.tolist()
    edge_targets: list[int] = targets.tolist()
    for edge, (source, target) in enumerate(zip(edge_sources, edge_targets, strict=True)):
        edges[source].append((target, edge))
        if not is_directed and source != target:
            edges[target].append((source, edge))
    is_walked = [False] * sources.size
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
