from __future__ import annotations

import heapq

import numpy as np
from array_type import IndexArray

from ...matrix.matrices.adjacency import AdjacencyMatrix


def largest_first_colors(adjacency: AdjacencyMatrix) -> IndexArray:
    """
    Give each node, by decreasing degree, the lowest color none of its neighbors has.

    Parameters
    ----------
    adjacency : AdjacencyMatrix
        Undirected graph without self-loops.

    Returns
    -------
    IndexArray
        Color of each node, from zero, with shape ``(N,)``.
    """
    neighbors = _neighbors(adjacency)
    colors = [-1] * len(neighbors)
    for node in sorted(range(len(neighbors)), key=lambda node: len(neighbors[node]), reverse=True):
        colors[node] = _lowest_free({colors[other] for other in neighbors[node]})
    return np.array(colors, dtype=np.intp)


def saturation_colors(adjacency: AdjacencyMatrix) -> IndexArray:
    """
    Give the node whose neighbors have the most colors the lowest one free, until all have one.

    Parameters
    ----------
    adjacency : AdjacencyMatrix
        Undirected graph without self-loops.

    Returns
    -------
    IndexArray
        Color of each node, from zero, with shape ``(N,)``.
    """
    neighbors = _neighbors(adjacency)
    colors = [-1] * len(neighbors)
    taken: list[set[int]] = [set() for _ in neighbors]
    # A node is entered again whenever it gains a color next to it; older entries are skipped.
    queue = [(0, -len(adjacent), node) for node, adjacent in enumerate(neighbors)]
    heapq.heapify(queue)
    while queue:
        _, _, node = heapq.heappop(queue)
        if colors[node] >= 0:
            continue
        color = _lowest_free(taken[node])
        colors[node] = color
        for other in neighbors[node]:
            if colors[other] < 0 and color not in taken[other]:
                taken[other].add(color)
                heapq.heappush(queue, (-len(taken[other]), -len(neighbors[other]), other))
    return np.array(colors, dtype=np.intp)


def _neighbors(adjacency: AdjacencyMatrix) -> list[list[int]]:
    pointers: list[int] = adjacency.sparse.indptr.tolist()
    indices: list[int] = adjacency.sparse.indices.tolist()
    return [indices[pointers[node] : pointers[node + 1]] for node in range(adjacency.node_count)]


def _lowest_free(taken: set[int]) -> int:
    color = 0
    while color in taken:
        color += 1
    return color
