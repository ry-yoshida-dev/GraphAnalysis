from __future__ import annotations

import numpy as np
from array_type import Float64Array, IndexArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csgraph, csr_array


def nearest_neighbor_order(costs: Float64Array) -> list[int]:
    """
    Go from each stop to the nearest one not visited yet.

    Parameters
    ----------
    costs : Float64Array
        Finite cost between every two stops, with shape ``(S, S)``.

    Returns
    -------
    list[int]
        Every stop once.
    """
    remaining = costs.copy()
    order = [0]
    for _ in range(costs.shape[0] - 1):
        remaining[:, order[-1]] = np.inf
        order.append(int(np.argmin(remaining[order[-1]])))
    return order


def patched_order(costs: Float64Array) -> list[int]:
    """
    Join the cycles of the cheapest assignment of a next stop to every stop, after Karp.

    The assignment costs no more than the best tour. When the direction of travel matters it
    has few cycles, so the tour is close to the best; otherwise most cycles are pairs.

    Parameters
    ----------
    costs : Float64Array
        Finite cost between every two stops, with shape ``(S, S)``.

    Returns
    -------
    list[int]
        Every stop once.
    """
    size = costs.shape[0]
    prevented = costs.copy()
    # A stop may not follow itself; no assignment needs that when it costs more than a tour.
    np.fill_diagonal(prevented, float(np.ptp(costs) + 1.0) * size + float(costs.max()))
    stops, following = linear_sum_assignment(prevented)
    successors: IndexArray = np.asarray(following, dtype=np.intp)
    graph = csr_array((np.ones(size), (stops, successors)), shape=(size, size))
    count, labels = csgraph.connected_components(graph, directed=False)
    # The largest cycle takes in the others, each where it costs least.
    joined = int(np.argmax(np.bincount(labels)))
    for _ in range(count - 1):
        inside, outside = np.flatnonzero(labels == joined), np.flatnonzero(labels != joined)
        inside_next, outside_next = successors[inside], successors[outside]
        added = (
            costs[np.ix_(inside, outside_next)]
            + costs[np.ix_(outside, inside_next)].T
            - costs[inside, inside_next][:, np.newaxis]
            - costs[outside, outside_next][np.newaxis, :]
        )
        row, column = np.unravel_index(int(np.argmin(added)), added.shape)
        successors[inside[row]] = outside_next[column]
        successors[outside[column]] = inside_next[row]
        labels[labels == labels[outside[column]]] = joined
    order = [0]
    next_stops: list[int] = successors.tolist()
    while next_stops[order[-1]] != 0:
        order.append(next_stops[order[-1]])
    return order
