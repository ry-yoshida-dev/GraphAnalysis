from __future__ import annotations

import heapq

import numpy as np
from array_type import Float64Array, IndexArray


def lightest_entering_edges(
    sources: IndexArray, targets: IndexArray, weights: Float64Array, node_count: int, root: int
) -> IndexArray:
    """
    Choose one edge into every node but the root, so that they form the lightest arborescence.

    Parameters
    ----------
    sources : IndexArray
        Node each edge starts from, with shape ``(M,)``.
    targets : IndexArray
        Node each edge ends at, with shape ``(M,)``.
    weights : Float64Array
        Weight of each edge, with shape ``(M,)``.
    node_count : int
        Number of nodes.
    root : int
        Node that reaches every other.

    Returns
    -------
    IndexArray
        Position of each chosen edge, ordered by the node it enters.
    """
    # Merging a cycle makes a new node, so there are fewer than twice as many in all.
    capacity = 2 * node_count
    edge_sources: list[int] = sources.tolist()
    edge_targets: list[int] = targets.tolist()
    # Edges into each node, lightest first. An edge weighs what its entry says plus the offset of
    # the node, so all edges of a node are reweighed at once.
    heaps = _sorted_entries(targets, weights, node_count)
    heaps += [[] for _ in range(node_count)]
    offsets = [0.0] * capacity
    merged_into = [-1] * capacity
    shortcuts = list(range(capacity))
    entering = [-1] * capacity
    seen_from = [-1] * capacity
    seen_from[root] = root
    count = node_count

    def outermost(node: int) -> int:
        while shortcuts[node] != node:
            shortcuts[node] = shortcuts[shortcuts[node]]
            node = shortcuts[node]
        return node

    for start in range(node_count):
        node = outermost(start)
        path: list[int] = []
        while seen_from[node] < 0:
            heap = heaps[node]
            while outermost(edge_sources[heap[0][1]]) == node:
                _ = heapq.heappop(heap)
            weight, edge = heap[0]
            entering[node] = edge
            # Another edge into this node, once it is in a cycle, replaces the chosen one.
            offsets[node] = -weight
            seen_from[node] = start
            path.append(node)
            node = outermost(edge_sources[edge])
            if seen_from[node] != start:
                continue
            cycle = [path.pop()]
            while cycle[-1] != node:
                cycle.append(path.pop())
            largest = max(cycle, key=lambda member: len(heaps[member]))
            merged, offset = heaps[largest], offsets[largest]
            for member in cycle:
                shortcuts[member] = merged_into[member] = count
                if member != largest:
                    shift = offsets[member] - offset
                    for weight, edge in heaps[member]:
                        heapq.heappush(merged, (weight + shift, edge))
                heaps[member] = []
            heaps[count], offsets[count] = merged, offset
            node = count
            count += 1
    # The edge into a merged node also enters the nodes inside it that hold its target, and
    # replaces the edges of the cycle there.
    is_settled = [False] * capacity
    for node in range(count - 1, node_count - 1, -1):
        if is_settled[node]:
            continue
        edge = entering[node]
        inner = edge_targets[edge]
        while inner != node:
            entering[inner] = edge
            is_settled[inner] = True
            inner = merged_into[inner]
    return np.array([entering[node] for node in range(node_count) if node != root], dtype=np.intp)


def _sorted_entries(
    targets: IndexArray, weights: Float64Array, node_count: int
) -> list[list[tuple[float, int]]]:
    # A sorted list is a heap already.
    order = np.lexsort((weights, targets))
    ordered_weights: list[float] = weights[order].tolist()
    ordered_edges: list[int] = order.tolist()
    entries = list(zip(ordered_weights, ordered_edges, strict=True))
    ends: list[int] = np.searchsorted(targets[order], np.arange(node_count), side="right").tolist()
    starts = [0, *ends[:-1]]
    return [entries[start:end] for start, end in zip(starts, ends, strict=True)]
